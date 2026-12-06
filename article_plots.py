#!/usr/bin/env python3
"""
Графики для статьи (matplotlib, русский, publication-quality).

    python article_plots.py --features features_50_v2.csv --out figs

Генерирует:
    figs/fig01_distributions.png    — распределения ключевых фич
    figs/fig02_cohens_d.png          — топ фич по Cohen's d
    figs/fig03_autocorr.png          — автокорреляция real vs synth
    figs/fig04_scatter.png           — scatter: skew vs ac_h_lag16
    figs/fig05_std_vs_cv.png         — std vs patch_std_cv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "font.size":     11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi":    150,
    "savefig.dpi":   200,
    "savefig.bbox":  "tight",
    "axes.grid":     True,
    "grid.alpha":    0.3,
})

C_REAL  = "#1e9d4a"
C_SYNTH = "#d93025"


def load(path):
    df = pd.read_csv(path)
    df = df[df["label"].isin(["real", "synthetic"])]
    if "error" in df.columns:
        df = df[df["error"].isna()]
    return df


def cohens_d(df, feat, label_col="label"):
    r = df[df[label_col] == "real"][feat].dropna().values
    s = df[df[label_col] == "synthetic"][feat].dropna().values
    if len(r) < 2 or len(s) < 2:
        return 0.0
    pooled = np.sqrt((r.var(ddof=1) + s.var(ddof=1)) / 2)
    if pooled < 1e-12:
        return float("inf") if abs(r.mean() - s.mean()) > 1e-9 else 0.0
    return abs(r.mean() - s.mean()) / pooled


def fig_distributions(df, feats, out):
    n = len(feats)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, feat in enumerate(feats):
        ax = axes[i]
        r = df[df["label"] == "real"][feat].dropna()
        s = df[df["label"] == "synthetic"][feat].dropna()
        ax.hist(r, bins=14, alpha=0.6, color=C_REAL,  label="Реальные",  density=True)
        ax.hist(s, bins=14, alpha=0.6, color=C_SYNTH, label="Синтетика", density=True)
        ax.set_title(f"{feat}  (d={cohens_d(df, feat):.2f})")
        ax.set_xlabel(feat); ax.set_ylabel("Плотность")
        ax.legend(loc="best")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Распределения ключевых признаков: реальные vs синтетические",
                 fontsize=13, y=1.005)
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def fig_cohens_d(df, feats, out):
    order = sorted(feats, key=lambda f: cohens_d(df, f), reverse=True)
    ds = [cohens_d(df, f) for f in order]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(order) + 1.2))
    y = np.arange(len(order))
    colors = ["#4a7cff" if f.startswith("ac_") else
              "#7a4aff" if f.startswith("fft_") else
              "#ff8844" if f.startswith("patch_") else
              "#ffaa33" if f.startswith("w") else
              "#444444" for f in order]
    ax.barh(y, ds, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.axvline(0.2, color="gray", ls="--", lw=1, label="d=0.2 (малый)")
    ax.axvline(0.5, color="gray", ls="--", lw=1, label="d=0.5 (средний)")
    ax.axvline(0.8, color="gray", ls="--", lw=1, label="d=0.8 (большой)")
    ax.set_xlabel("Cohen's d  (|μ_real − μ_synth| / σ_pooled)")
    ax.set_title("Разделительная способность признаков")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def fig_autocorr(df, out):
    lags = [1, 2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for label, color in [("real", C_REAL), ("synthetic", C_SYNTH)]:
        sub = df[df["label"] == label]
        means = [sub[f"ac_h_lag{l}"].mean() for l in lags]
        stds  = [sub[f"ac_h_lag{l}"].std()  for l in lags]
        name = "Реальные" if label == "real" else "Синтетика"
        ax.errorbar(lags, means, yerr=stds, marker="o", capsize=4,
                    color=color, label=name, linewidth=2, markersize=7)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(lags); ax.set_xticklabels(lags)
    ax.set_xlabel("Лаг (пиксели)")
    ax.set_ylabel("Нормированная автокорреляция (H)")
    ax.set_title("Автокорреляция остатка: реальные фото гаснут быстрее")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def fig_scatter(df, out):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label, color, marker in [("real", C_REAL, "o"), ("synthetic", C_SYNTH, "s")]:
        sub = df[df["label"] == label]
        name = "Реальные" if label == "real" else "Синтетика"
        ax.scatter(sub["skew"], sub["ac_h_lag16"], c=color, marker=marker,
                   alpha=0.7, s=60, edgecolors="black", linewidths=0.5,
                   label=name)
    ax.axvline(0, color="gray", lw=0.7, ls=":")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("skew (асимметрия остатка)")
    ax.set_ylabel("ac_h_lag16 (автокорреляция, лаг 16)")
    ax.set_title("Плоскость двух наиболее информативных признаков")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def fig_std_vs_cv(df, out):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label, color, marker in [("real", C_REAL, "o"), ("synthetic", C_SYNTH, "s")]:
        sub = df[df["label"] == label]
        name = "Реальные" if label == "real" else "Синтетика"
        ax.scatter(sub["patch_std_mean"], sub["patch_std_cv"], c=color,
                   marker=marker, alpha=0.7, s=60,
                   edgecolors="black", linewidths=0.5, label=name)
    ax.set_xlabel("Средний std по патчам (уровень шума)")
    ax.set_ylabel("CV = std/mean по патчам (неоднородность)")
    ax.set_title("Шум камеры однороден по кадру; у AI — пятнистый")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)
    print(f"  {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features_50_v2.csv")
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()

    Path(args.out).mkdir(exist_ok=True)
    df = load(args.features)
    print(f"Данные: {len(df)} файлов "
          f"(real={sum(df.label=='real')}, synth={sum(df.label=='synthetic')})")

    fig_distributions(df,
        ["skew", "kurt", "m5", "std_ratio",
         "patch_std_cv", "patch_kurt_mean",
         "ac_h_lag4", "ac_h_lag16", "fft_ring_high_frac"],
        Path(args.out) / "fig01_distributions.png")

    fig_cohens_d(df,
        ["skew", "kurt", "m5", "m6", "std", "std_ratio",
         "tail_q999_q50", "patch_std_cv", "patch_kurt_mean",
         "ac_h_lag1", "ac_h_lag4", "ac_h_lag8", "ac_h_lag16", "ac_h_lag32",
         "fft_ring_high_frac", "fft_peak_05_ratio", "fft_flatness"],
        Path(args.out) / "fig02_cohens_d.png")

    fig_autocorr(df, Path(args.out) / "fig03_autocorr.png")
    fig_scatter(df,  Path(args.out) / "fig04_scatter.png")
    fig_std_vs_cv(df, Path(args.out) / "fig05_std_vs_cv.png")

    print(f"\nВсе графики: {args.out}/")


if __name__ == "__main__":
    main()