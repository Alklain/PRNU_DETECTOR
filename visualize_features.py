#!/usr/bin/env python3
"""
Визуализация: почему модель решает real vs synthetic.

    python visualize_features.py
    python visualize_features.py --top 12 --out-dir plots
    python visualize_features.py --image real\\DSCF0325.JPG

Выход в plots/:
    01_feature_importance.png   — какие фичи модель использует
    02_distributions.png        — гистограммы real vs synthetic топ-фич
    03_separation.png           — «разделяющая способность» каждой фичи
    04_errors.png               — где модель ошибается
    05_per_image.png            — диагностика одного фото (если --image)

Важно: если у модели нет feature_importances_/coef_
(например, HistGradientBoostingClassifier), используется
sklearn.inspection.permutation_importance.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from classifier import (
    LOG_POSITIVE_FEATURES, featurize_batch, load_classifier,
)


def _builtin_importance(model, feat_cols):
    """feature_importances_ / coef_ у модели (разворачивает CalibratedClassifierCV)."""
    est = model
    # CalibratedClassifierCV — достаём базовую модель
    if hasattr(model, "calibrated_classifiers_"):
        try:
            est = model.calibrated_classifiers_[0].estimator
        except AttributeError:
            try:
                est = model.calibrated_classifiers_[0].base_estimator
            except Exception:
                return None
    if hasattr(est, "feature_importances_"):
        vals = np.asarray(est.feature_importances_, dtype=float)
        return sorted(zip(feat_cols, vals), key=lambda x: -abs(x[1])), "builtin"
    if hasattr(est, "coef_"):
        vals = np.asarray(est.coef_[0], dtype=float)
        return sorted(zip(feat_cols, vals), key=lambda x: -abs(x[1])), "coef"
    return None, "none"


def _permutation_importance(df, art, seed=42, n_repeats=5):
    """Fallback: permutation_importance по roc_auc."""
    try:
        from sklearn.inspection import permutation_importance
    except ImportError:
        return None, "sklearn.too_old"

    feats = art["feature_order"]
    y = (df["label"] == "synthetic").astype(int).values
    X = featurize_batch(df, feats, LOG_POSITIVE_FEATURES)

    nan_fill = np.asarray(art["nan_fill"], dtype=float)
    mean = np.asarray(art["scaler_mean"], dtype=float)
    scale = np.asarray(art["scaler_scale"], dtype=float)
    X = np.where(np.isfinite(X), X, nan_fill)
    X = (X - mean) / scale

    try:
        r = permutation_importance(
            art["model"], X, y,
            n_repeats=n_repeats, scoring="roc_auc",
            random_state=seed, n_jobs=-1,
        )
    except Exception as e:
        print(f"  [perm_imp] failed: {e}")
        return None, "failed"

    vals = r.importances_mean
    return sorted(zip(feats, vals), key=lambda x: -abs(x[1])), "permutation"


def compute_importance(df, art, prefer_permutation=False):
    """(feats_x_vals_sorted, method)"""
    feats = art["feature_order"]
    if not prefer_permutation:
        imp, method = _builtin_importance(art["model"], feats)
        if imp is not None:
            return imp, method
    return _permutation_importance(df, art)


def fallback_top_by_separation(df, feats, k=8):
    """Топ-k по Cohen's d, если importance недоступна вообще."""
    scored = []
    for name in feats:
        if name not in df.columns:
            continue
        r = df.loc[df.label == "real", name].dropna()
        s = df.loc[df.label == "synthetic", name].dropna()
        if len(r) < 3 or len(s) < 3:
            continue
        pooled = np.sqrt((r.var() + s.var()) / 2)
        if pooled < 1e-9:
            continue
        scored.append((name, abs(r.mean() - s.mean()) / pooled))
    scored.sort(key=lambda x: -x[1])
    return [n for n, _ in scored[:k]]


# ---------- 01 importance ----------
def plot_importance(imp, method, out):
    if not imp:
        print("  [skip] importance недоступна")
        return
    names = [n for n, _ in imp[:20]][::-1]
    vals  = [v for _, v in imp[:20]][::-1]
    plt.figure(figsize=(8, max(4, len(names) * 0.3)))
    plt.barh(names, vals, color="#4C72B0")
    plt.xlabel(f"importance ({method})")
    plt.title("Top-20 признаков, разделяющих real vs synthetic")
    plt.tight_layout()
    plt.savefig(out / "01_feature_importance.png", dpi=120)
    plt.close()
    print(f"  → {out/'01_feature_importance.png'}")


# ---------- 02 distributions ----------
def plot_distributions(df, feats, out, top_n=8):
    present = [f for f in feats if f in df.columns][:top_n]
    n = len(present)
    if n == 0:
        print("  [skip] нет фич для distributions")
        return
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, present):
        r = df.loc[df.label == "real", name].dropna()
        s = df.loc[df.label == "synthetic", name].dropna()
        lo = min(r.min() if len(r) else 0, s.min() if len(s) else 0)
        hi = max(r.max() if len(r) else 0, s.max() if len(s) else 0)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            ax.axis("off"); continue
        bins = np.linspace(lo, hi, 40)
        ax.hist(r, bins=bins, alpha=0.55, label="real",
                color="#4C72B0", density=True)
        ax.hist(s, bins=bins, alpha=0.55, label="synthetic",
                color="#C44E52", density=True)
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Распределения топ-фич: real (синий) vs synthetic (красный)",
                 fontsize=11)
    plt.tight_layout()
    plt.savefig(out / "02_distributions.png", dpi=120)
    plt.close()
    print(f"  → {out/'02_distributions.png'}")


# ---------- 03 separation ----------
def plot_separation(df, feats, out):
    rows = []
    for name in feats:
        if name not in df.columns:
            continue
        r = df.loc[df.label == "real", name].dropna()
        s = df.loc[df.label == "synthetic", name].dropna()
        if len(r) < 3 or len(s) < 3:
            continue
        pooled = np.sqrt((r.var() + s.var()) / 2)
        if pooled < 1e-9:
            continue
        rows.append((name, abs(r.mean() - s.mean()) / pooled))
    rows.sort(key=lambda x: -x[1])
    if not rows:
        print("  [skip] нет валидных фич для separation")
        return
    names = [n for n, _ in rows[:25]][::-1]
    vals  = [v for _, v in rows[:25]][::-1]
    plt.figure(figsize=(8, 8))
    colors = ["#C44E52" if v > 2 else "#4C72B0" for v in vals]
    plt.barh(names, vals, color=colors)
    plt.axvline(2.0, color="gray", ls="--", lw=1,
                label="|d| = 2 (сильное разделение)")
    plt.xlabel("|mean_real − mean_synthetic| / pooled_std")
    plt.title("Разделяющая способность (Cohen's d)\n"
              "красные (>2) — почти наверняка шорткат; синие — ближе к физике")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "03_separation.png", dpi=120)
    plt.close()
    print(f"  → {out/'03_separation.png'}")


# ---------- 04 errors ----------
def plot_errors(preds_path, out):
    if not Path(preds_path).exists():
        print(f"  [skip] {preds_path} нет "
              f"(запустите evaluate_80_80.py с --dump-test-predictions)")
        return
    p = pd.read_csv(preds_path)
    plt.figure(figsize=(8, 4))
    for lbl, color in [("real", "#4C72B0"), ("synthetic", "#C44E52")]:
        sub = p[p.true_label == lbl]
        if sub.empty:
            continue
        plt.hist(sub.prob_synth, bins=30, alpha=0.55,
                 label=f"true {lbl}", color=color, density=True)
    plt.axvline(0.5, color="gray", ls="--", lw=1)
    plt.xlabel("P(synthetic)")
    plt.ylabel("плотность")
    plt.title("Распределение P(synthetic) на тесте (последний прогон)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "04_errors.png", dpi=120)
    plt.close()
    print(f"  → {out/'04_errors.png'}")


# ---------- 05 one image ----------
def plot_one_image(image_path, cache, out):
    clf = load_classifier("classifier_v1.pkl")
    res = clf.predict_image(image_path)
    print(f"\n{image_path} → {res['label']} "
          f"(p_syn={res['prob_synthetic']:.3f}, conf={res['confidence']:.2f})")
    print("  top features (z-оценка к train-распределению):")
    for t in res["top_features"]:
        print(f"    {t['name']:22s} z={t['z']:+.2f}")

    names = [t["name"] for t in res["top_features"]]
    zvals = [t["z"] for t in res["top_features"]]
    df = pd.read_csv(cache)

    fig, axes = plt.subplots(1, len(names),
                             figsize=(max(8, len(names) * 1.4), 3.5))
    axes = np.atleast_1d(axes).ravel()
    for ax, name, z in zip(axes, names, zvals):
        r = df.loc[df.label == "real", name].dropna()
        s = df.loc[df.label == "synthetic", name].dropna()
        raw = featurize_batch(
            pd.DataFrame([{name: res["metrics"].get(name, np.nan)}]),
            [name], [name] if name in LOG_POSITIVE_FEATURES else []
        )[0, 0]
        ax.hist(r, bins=30, alpha=0.5, color="#4C72B0",
                label="real", density=True)
        ax.hist(s, bins=30, alpha=0.5, color="#C44E52",
                label="synth", density=True)
        ax.axvline(raw, color="black", lw=2, label="этот файл")
        ax.set_title(f"{name}\nz={z:+.2f}", fontsize=8)
        ax.tick_params(labelsize=6)
    axes[0].legend(fontsize=6)
    fig.suptitle(f"{Path(image_path).name} → {res['label']}", fontsize=11)
    plt.tight_layout()
    p = out / "05_per_image.png"
    plt.savefig(p, dpi=120)
    plt.close()
    print(f"  → {p}")


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="features_cache.csv")
    ap.add_argument("--artifact", default="classifier_v1.pkl")
    ap.add_argument("--predictions", default="test_preds.csv")
    ap.add_argument("--out-dir", default="plots")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--image", default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    df = pd.read_csv(args.cache)
    with open(args.artifact, "rb") as f:
        art = pickle.load(f)
    feats = art["feature_order"]

    print("01 importance...")
    imp, method = compute_importance(df, art)
    print(f"  method: {method}")
    plot_importance(imp, method, out)

    top_feats = [n for n, _ in (imp or [])[:args.top]]
    if not top_feats:
        print("  fallback на топ по разделению")
        top_feats = fallback_top_by_separation(df, feats, k=args.top)

    print("02 distributions...")
    plot_distributions(df, top_feats, out)

    print("03 separation...")
    plot_separation(df, feats, out)

    print("04 errors...")
    plot_errors(args.predictions, out)

    if args.image:
        print("05 per image...")
        plot_one_image(args.image, args.cache, out)


if __name__ == "__main__":
    main()