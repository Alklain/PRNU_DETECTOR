#!/usr/bin/env python3
"""
Честная оценка real/synthetic классификатора на папках real/ и synthetic_jpg/.

- Фичи извлекаются тем же analyze_image(), что в проде (image_analyzer.py)
- 80 real + 80 synthetic → train, остальное → test
- Считает accuracy / balanced_acc / precision / recall / F1 / ROC-AUC,
  confusion matrix, per-class report
- --repeats N: несколько случайных сплитов → mean ± std (устойчивее)
- Кэш фич: features_cache.csv (--rebuild-cache для пересборки)

Использование:
    python evaluate_80_80.py
    python evaluate_80_80.py --train-per-class 80 --repeats 10
    python evaluate_80_80.py --threshold-from-train-cv --dump-test-predictions test.csv
    python evaluate_80_80.py --save-artifact classifier_eval.pkl

Требует рядом: image_analyzer.py, classifier.py.
"""

import argparse
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from image_analyzer import analyze_image
from classifier import (
    LOG_POSITIVE_FEATURES, featurize_batch, resolve_features,
)


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


# ---------------------------- загрузка ----------------------------

def find_images(directory: Path) -> list:
    if not directory.is_dir():
        raise SystemExit(f"Нет папки: {directory}")
    files = sorted(p for p in directory.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    if not files:
        raise SystemExit(f"В папке {directory} нет картинок")
    return files


def build_cache(real_dir: str, synthetic_dir: str,
                cache_path: Path, force: bool = False) -> pd.DataFrame:
    if cache_path.exists() and not force:
        print(f"Использую кэш: {cache_path}")
        return pd.read_csv(cache_path)

    rows = []
    for label, d in [("real", real_dir), ("synthetic", synthetic_dir)]:
        files = find_images(Path(d))
        print(f"[{label}] {len(files)} файлов из {d}")
        for i, p in enumerate(files, 1):
            res = analyze_image(str(p), return_visuals=False)
            if "error" in res:
                print(f"  skip {p.name}: {res['error']}")
                continue
            res["file"] = p.name
            res["label"] = label
            rows.append(res)
            if i % 25 == 0 or i == len(files):
                print(f"  {i}/{len(files)}")

    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    print(f"Кэш фич: {cache_path}  ({len(df)} строк)")
    return df


# ---------------------------- модель ----------------------------

def make_model(name, seed):
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=5000,
                                  class_weight="balanced", random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=6,
            l2_regularization=1.0, random_state=seed)
    if name == "lgbm":
        try:
            import lightgbm as lgb
        except ImportError:
            print("lightgbm не установлен → hist_gb")
            return make_model("hist_gb", seed)
        return lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            num_leaves=31, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbose=-1)
    raise ValueError(name)


def maybe_calibrate(model, seed, calibrate):
    if not calibrate:
        return model
    return CalibratedClassifierCV(
        model, method="sigmoid",
        cv=StratifiedKFold(3, shuffle=True, random_state=seed))


def select_threshold(y, proba):
    best_t, best = 0.5, -np.inf
    for t in np.linspace(0.05, 0.95, 91):
        s = balanced_accuracy_score(y, (proba >= t).astype(int))
        if s > best or (s == best and abs(t - 0.5) < abs(best_t - 0.5)):
            best, best_t = s, float(t)
    return best_t


def get_feature_importances(model, feat_cols):
    est = model
    if isinstance(model, CalibratedClassifierCV):
        try:
            est = model.calibrated_classifiers_[0].estimator
        except AttributeError:
            try:
                est = model.calibrated_classifiers_[0].base_estimator
            except Exception:
                return None
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
        return sorted(zip(feat_cols, vals), key=lambda x: -abs(x[1]))
    if hasattr(est, "coef_"):
        vals = np.asarray(est.coef_[0], dtype=float)
        return sorted(zip(feat_cols, vals), key=lambda x: -abs(x[1]))
    return None


# ---------------------------- метрики ----------------------------

def compute_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_synth":   float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_synth":      float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_synth":          float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":           float(roc_auc_score(y_true, y_proba))
                             if len(np.unique(y_true)) > 1 else float("nan"),
    }


# ---------------------------- прогон ----------------------------

def run_once(df, feat_cols, y, idx_train, idx_test, args):
    X = featurize_batch(df, feat_cols, LOG_POSITIVE_FEATURES)
    Xtr_raw, Xte_raw = X[idx_train], X[idx_test]
    ytr, yte = y[idx_train], y[idx_test]

    nan_fill = np.nanmean(Xtr_raw, axis=0)
    nan_fill = np.where(np.isfinite(nan_fill), nan_fill, 0.0)
    Xtr = np.where(np.isfinite(Xtr_raw), Xtr_raw, nan_fill)
    Xte = np.where(np.isfinite(Xte_raw), Xte_raw, nan_fill)

    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    # порог — до финального фита
    if args.threshold_from_train_cv:
        probe = maybe_calibrate(
            make_model(args.model, args.seed), args.seed,
            not args.no_calibrate)
        oof = cross_val_predict(
            probe, Xtr_s, ytr, cv=3, method="predict_proba")[:, 1]
        thr = select_threshold(ytr, oof)
    else:
        thr = float(args.threshold)

    model = maybe_calibrate(
        make_model(args.model, args.seed), args.seed,
        not args.no_calibrate)
    model.fit(Xtr_s, ytr)

    proba = model.predict_proba(Xte_s)[:, 1]
    pred = (proba >= thr).astype(int)

    metrics = compute_metrics(yte, pred, proba)
    metrics["threshold"] = thr

    return metrics, yte, pred, proba, model, scaler, nan_fill


# ---------------------------- main ----------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--real-dir", default="real")
    ap.add_argument("--synthetic-dir", default="synthetic_jpg")
    ap.add_argument("--cache", default="features_cache.csv", type=Path)
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--train-per-class", type=int, default=80)
    ap.add_argument("--repeats", type=int, default=1,
                    help="Сколько случайных сплитов (Monte-Carlo)")
    ap.add_argument("--model", default="hist_gb",
                    choices=["logreg", "rf", "hist_gb", "lgbm"])
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--threshold-from-train-cv", action="store_true",
                    help="Выбрать порог по OOF внутри train (медленнее, честнее)")
    ap.add_argument("--no-calibrate", action="store_true")
    ap.add_argument("--use-valid-ratio", action="store_true",
                    help="Включить valid_ratio (может быть шорткатом)")
    ap.add_argument("--dump-test-predictions", default=None,
                    help="CSV с per-file предсказаниями на тесте (последний прогон)")
    ap.add_argument("--save-artifact", default=None,
                    help="pickle с обученным классификатором (последний прогон)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = build_cache(args.real_dir, args.synthetic_dir,
                     args.cache, force=args.rebuild_cache)
    df = df[df["label"].isin(["real", "synthetic"])].reset_index(drop=True)
    y = (df["label"] == "synthetic").astype(int).values
    n_real, n_syn = int((y == 0).sum()), int((y == 1).sum())
    print(f"\nДоступно: real={n_real}, synthetic={n_syn}")

    if n_real < args.train_per_class or n_syn < args.train_per_class:
        raise SystemExit(
            f"Нужно ≥{args.train_per_class} с каждого класса; "
            f"есть real={n_real}, synth={n_syn}. "
            f"Уменьшите --train-per-class или добавьте файлы.")
    if (n_real == args.train_per_class
            and n_syn == args.train_per_class):
        raise SystemExit("Нет тестовых примеров — уменьшите --train-per-class.")

    feat_cols = resolve_features(df, use_valid_ratio=args.use_valid_ratio)
    print(f"Признаков: {len(feat_cols)}")
    print(f"Модель={args.model}  repeats={args.repeats}  "
          f"calibrate={not args.no_calibrate}  "
          f"thr={'train_cv' if args.threshold_from_train_cv else args.threshold}\n")

    real_idx = np.where(y == 0)[0]
    syn_idx = np.where(y == 1)[0]
    rng = np.random.default_rng(args.seed)

    all_metrics = []
    last = None

    for run in range(args.repeats):
        real_perm = rng.permutation(real_idx)
        syn_perm = rng.permutation(syn_idx)
        train_idx = np.concatenate([
            real_perm[:args.train_per_class],
            syn_perm[:args.train_per_class],
        ])
        test_idx = np.concatenate([
            real_perm[args.train_per_class:],
            syn_perm[args.train_per_class:],
        ])

        m, yte, pred, proba, model, scaler, nan_fill = run_once(
            df, feat_cols, y, train_idx, test_idx, args)
        all_metrics.append(m)
        last = (train_idx, test_idx, yte, pred, proba,
                model, scaler, nan_fill)

        print(f"[run {run+1}/{args.repeats}]  "
              f"n_train={len(train_idx)} n_test={len(test_idx)}  "
              f"acc={m['accuracy']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
              f"F1={m['f1_synth']:.4f} AUC={m['roc_auc']:.4f} "
              f"thr={m['threshold']:.2f}")

    # ---------- сводка ----------
    print("\n=== Сводка ===")
    for k in ["accuracy", "balanced_accuracy", "precision_synth",
              "recall_synth", "f1_synth", "roc_auc"]:
        vals = [m[k] for m in all_metrics if np.isfinite(m[k])]
        if vals:
            print(f"  {k:20s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}  "
                  f"(min {np.min(vals):.4f} / max {np.max(vals):.4f})")

    # ---------- confusion matrix ----------
    train_idx, test_idx, yte, pred, proba, model, scaler, nan_fill = last
    print("\n=== Confusion matrix (последний прогон) ===")
    cm = confusion_matrix(yte, pred)
    print("           pred_real  pred_synth")
    print(f"true_real  {cm[0,0]:9d}  {cm[0,1]:10d}")
    print(f"true_syn   {cm[1,0]:9d}  {cm[1,1]:10d}")
    majority = max(yte.mean(), 1 - yte.mean())
    print(f"\nMajority-class baseline accuracy: {majority:.4f}")
    print()
    print(classification_report(yte, pred,
                                target_names=["real", "synthetic"],
                                digits=4, zero_division=0))

    # ---------- feature importances ----------
    imp = get_feature_importances(model, feat_cols)
    if imp is not None:
        print("Top-15 признаков:")
        for name, val in imp[:15]:
            print(f"  {name:22s} {val:+.4f}")

    # ---------- per-file predictions ----------
    if args.dump_test_predictions:
        out_df = pd.DataFrame({
            "file":        df.iloc[test_idx]["file"].values,
            "true_label":  df.iloc[test_idx]["label"].values,
            "prob_synth":  proba,
            "pred_label":  np.where(pred == 1, "synthetic", "real"),
            "correct":     pred == yte,
        }).sort_values("prob_synth", ascending=False)
        out_df.to_csv(args.dump_test_predictions, index=False)
        print(f"\nPer-file predictions: {args.dump_test_predictions}")
        n_fp = int(((yte == 0) & (pred == 1)).sum())
        n_fn = int(((yte == 1) & (pred == 0)).sum())
        print(f"  False positive (real→synth): {n_fp}")
        print(f"  False negative (synth→real): {n_fn}")

    # ---------- save artifact ----------
    if args.save_artifact:
        artifact = {
            "version":         "eval80",
            "feature_order":   feat_cols,
            "log_features":    LOG_POSITIVE_FEATURES,
            "scaler_mean":     scaler.mean_.tolist(),
            "scaler_scale":    scaler.scale_.tolist(),
            "nan_fill":        nan_fill.tolist(),
            "model":           model,
            "threshold":       float(all_metrics[-1]["threshold"]),
            "date":            datetime.now(timezone.utc).isoformat(),
            "metrics":         all_metrics[-1],
            "n_real":          n_real,
            "n_synthetic":     n_syn,
            "model_name":      args.model,
            "uses_valid_ratio": bool(args.use_valid_ratio),
            "calibrated":      not args.no_calibrate,
        }
        with open(args.save_artifact, "wb") as f:
            pickle.dump(artifact, f)
        print(f"Артефакт сохранён: {args.save_artifact}")


if __name__ == "__main__":
    main()