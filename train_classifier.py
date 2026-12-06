#!/usr/bin/env python3
"""
Обучение real/synthetic классификатора по CSV от analyze_dataset.py.

    python train_classifier.py --features features_50_v2.csv --out classifier_v1.pkl
    python train_classifier.py --features features_v3.csv --model lgbm --cv-folds 5
    python train_classifier.py --features features_v3.csv --use-valid-ratio

Требует в CSV:
    label                  — "real" | "synthetic"
    <фичи>                 — колонки из image_analyzer.analyze_image
    generator_id           — опц., ID генератора для synthetic (группировка)
    camera_model           — опц., модель камеры для real (группировка)

Выход — pickle-артефакт:
    {
      feature_order, log_features, scaler_mean, scaler_scale, nan_fill,
      model, threshold, version, trained_on, date, metrics,
      n_real, n_synthetic, model_name, uses_valid_ratio
    }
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
    balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold, StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler

from classifier import (
    LOG_POSITIVE_FEATURES, featurize_batch, resolve_features,
)


# ======================= CLI =======================

def parse_args():
    ap = argparse.ArgumentParser(
        description="Train real/synthetic classifier")
    ap.add_argument("--features", default="features_50_v2.csv")
    ap.add_argument("--out", default="classifier_v1.pkl")
    ap.add_argument("--model", default="hist_gb",
                    choices=["logreg", "rf", "hist_gb", "lgbm"])
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--group-col", default=None,
                    help="Колонка для GroupKFold (auto-detect: "
                         "generator_id+camera_model)")
    ap.add_argument("--use-valid-ratio", action="store_true",
                    help="Включить valid_ratio (может быть шорткатом!)")
    ap.add_argument("--threshold-metric", default="balanced_acc",
                    choices=["balanced_acc", "youden"])
    ap.add_argument("--no-calibrate", action="store_true",
                    help="Не калибровать вероятности (быстрее)")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


# ======================= Модели =======================

def make_base_model(name, seed):
    if name == "logreg":
        return LogisticRegression(
            C=1.0, max_iter=5000,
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
            print("lightgbm не установлен → fallback на hist_gb")
            return make_base_model("hist_gb", seed)
        return lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05, max_depth=6,
            num_leaves=31, class_weight="balanced",
            random_state=seed, n_jobs=-1, verbose=-1)
    raise ValueError(name)


def make_calibrated(base, seed, calibrate):
    if not calibrate:
        return base
    return CalibratedClassifierCV(
        base, method="sigmoid",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed))


# ======================= Группировка для CV =======================

def prepare_groups(df, group_col):
    """Строковый group_id per row: 'real::<camera_model>' / 'syn::<generator_id>'."""
    if group_col and group_col in df.columns:
        return df[group_col].astype(str).values

    has_cam = "camera_model" in df.columns
    has_gen = "generator_id" in df.columns
    if not has_cam and not has_gen:
        return None

    groups = []
    for _, row in df.iterrows():
        lbl = str(row.get("label", ""))
        if lbl == "real" and has_cam:
            cam = str(row.get("camera_model", "")).strip()
            groups.append(f"real::{cam}" if cam else "real::unknown")
        elif lbl == "synthetic" and has_gen:
            gen = str(row.get("generator_id", "")).strip()
            groups.append(f"syn::{gen}" if gen else "syn::unknown")
        else:
            groups.append(f"{lbl}::all")
    return np.array(groups)


# ======================= Порог =======================

def select_threshold(y_true, proba, metric):
    best_t, best_score = 0.5, -np.inf
    for t in np.linspace(0.05, 0.95, 91):
        pred = (proba >= t).astype(int)
        if metric == "balanced_acc":
            score = balanced_accuracy_score(y_true, pred)
        else:  # youden
            tp = np.sum((pred == 1) & (y_true == 1))
            fn = np.sum((pred == 0) & (y_true == 1))
            fp = np.sum((pred == 1) & (y_true == 0))
            tn = np.sum((pred == 0) & (y_true == 0))
            score = tp / max(tp + fn, 1) - fp / max(fp + tn, 1)
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t, float(best_score)


# ======================= Основной сценарий =======================

def main():
    args = parse_args()

    df = pd.read_csv(args.features)
    if "error" in df.columns:
        df = df[df["error"].isna()].copy()
    if "label" not in df.columns:
        raise SystemExit("CSV должен содержать колонку 'label'")
    df = df[df["label"].isin(["real", "synthetic"])].reset_index(drop=True)

    y = (df["label"] == "synthetic").astype(int).values
    print(f"Загружено: {len(df)} строк "
          f"(real={(y == 0).sum()}, synth={(y == 1).sum()})")
    if (y == 0).sum() < 10 or (y == 1).sum() < 10:
        print("WARNING: очень мало примеров хотя бы одного класса")

    # ---- признаки ----
    feat_cols = resolve_features(df, use_valid_ratio=args.use_valid_ratio)
    print(f"Признаков: {len(feat_cols)}")
    X = featurize_batch(df, feat_cols, LOG_POSITIVE_FEATURES)

    # выкидываем полностью пустые колонки
    all_nan = np.all(~np.isfinite(X), axis=0)
    if all_nan.any():
        bad = [feat_cols[i] for i in np.where(all_nan)[0]]
        print(f"WARNING: все NaN, выкидываю: {bad}")
        keep = ~all_nan
        feat_cols = [c for c, k in zip(feat_cols, keep) if k]
        X = X[:, keep]

    # ---- группы ----
    groups = prepare_groups(df, args.group_col)
    if groups is not None:
        n_real_g = len({g for g in groups if g.startswith("real::")})
        n_syn_g  = len({g for g in groups if g.startswith("syn::")})
        print(f"Групп: real={n_real_g}, synth={n_syn_g}")
        if n_real_g < 3 or n_syn_g < 3:
            print("WARNING: мало разных камер/генераторов — "
                  "метрики будут оптимистичными")
        cv = StratifiedGroupKFold(
            n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
        splits = list(cv.split(X, y, groups))
    else:
        print("WARNING: групп нет (нет camera_model/generator_id). "
              "Использую StratifiedKFold — риск утечки.")
        cv = StratifiedKFold(
            n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
        splits = list(cv.split(X, y))

    # ---- CV ----
    calibrate = not args.no_calibrate
    oof = np.zeros(len(y), dtype=float)
    fold_aucs = []
    for fold, (tr, te) in enumerate(splits, 1):
        Xtr, Xte = X[tr], X[te]
        tr_means = np.nanmean(Xtr, axis=0)
        tr_means = np.where(np.isfinite(tr_means), tr_means, 0.0)
        Xtr = np.where(np.isfinite(Xtr), Xtr, tr_means)
        Xte = np.where(np.isfinite(Xte), Xte, tr_means)

        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

        model = make_calibrated(
            make_base_model(args.model, args.seed), args.seed, calibrate)
        model.fit(Xtr_s, y[tr])
        proba = model.predict_proba(Xte_s)[:, 1]
        oof[te] = proba

        if len(np.unique(y[te])) > 1:
            auc = roc_auc_score(y[te], proba)
            fold_aucs.append(auc)
            print(f"  fold {fold}: n_tr={len(tr)} n_te={len(te)} AUC={auc:.4f}")
        else:
            print(f"  fold {fold}: n_tr={len(tr)} n_te={len(te)} (single-class)")

    # ---- метрики OOF ----
    auc_oof = roc_auc_score(y, oof)
    print(f"\nOOF ROC-AUC: {auc_oof:.4f}"
          + (f"  (folds {np.mean(fold_aucs):.4f}±{np.std(fold_aucs):.4f})"
             if fold_aucs else ""))

    threshold, score = select_threshold(y, oof, args.threshold_metric)
    pred = (oof >= threshold).astype(int)
    bal_acc = balanced_accuracy_score(y, pred)
    f1 = f1_score(y, pred)
    print(f"Порог ({args.threshold_metric}={score:.4f}): {threshold:.2f}")
    print(f"OOF balanced acc={bal_acc:.4f}  F1={f1:.4f}")
    print("Confusion matrix ([[TN FP],[FN TP]]):")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, target_names=["real", "synth"]))

    # ---- per-group диагностика ----
    if groups is not None:
        print("Per-group (AUC там, где есть оба класса):")
        diag = pd.DataFrame({"y": y, "p": oof, "g": groups})
        for g, sub in diag.groupby("g"):
            if len(sub) < 3 or sub["y"].nunique() < 2:
                continue
            print(f"  {g}: n={len(sub)} AUC={roc_auc_score(sub['y'], sub['p']):.3f}")

    # ---- финальный фит на всех данных ----
    print("\nФинальный фит на всех данных...")
    nan_fill = np.nanmean(X, axis=0)
    nan_fill = np.where(np.isfinite(nan_fill), nan_fill, 0.0)
    X_clean = np.where(np.isfinite(X), X, nan_fill)
    scaler = StandardScaler().fit(X_clean)
    X_s = scaler.transform(X_clean)

    final = make_calibrated(
        make_base_model(args.model, args.seed), args.seed, calibrate)
    final.fit(X_s, y)

    # ---- артефакт ----
    artifact = {
        "version":        args.version,
        "feature_order":  feat_cols,
        "log_features":   LOG_POSITIVE_FEATURES,
        "scaler_mean":    scaler.mean_.tolist(),
        "scaler_scale":   scaler.scale_.tolist(),
        "nan_fill":       nan_fill.tolist(),
        "model":          final,
        "threshold":      threshold,
        "trained_on":     str(Path(args.features).resolve()),
        "date":           datetime.now(timezone.utc).isoformat(),
        "metrics": {
            "oof_auc":           float(auc_oof),
            "oof_balanced_acc":  float(bal_acc),
            "oof_f1":            float(f1),
            "fold_auc_mean":     float(np.mean(fold_aucs)) if fold_aucs else None,
            "fold_auc_std":      float(np.std(fold_aucs)) if fold_aucs else None,
        },
        "n_real":         int((y == 0).sum()),
        "n_synthetic":    int((y == 1).sum()),
        "model_name":     args.model,
        "uses_valid_ratio": bool(args.use_valid_ratio),
        "calibrated":     calibrate,
    }
    with open(args.out, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()