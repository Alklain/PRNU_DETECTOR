"""
Батч-анализ: real/ + synthetic/ → CSV со всеми признаками + summary.

    python analyze_dataset.py --real-dir real --synthetic-dir synthetic --out features.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from image_analyzer import analyze_image

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
# 1) SHOW — обновлённый набор для summary
SHOW = ["std", "skew", "kurt", "m5", "m6",
        "std_ratio", "tail_q99_q50", "tail_q999_q50",
        "entropy", "sym_err", "peak",
        "fft_ring_high_frac", "fft_peak_025_ratio",
        "fft_peak_05_ratio", "fft_flatness",
        "patch_std_mean", "patch_std_cv", "patch_kurt_mean",
        "valid_ratio"]


def collect(path):
    return sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in EXTS)


def run(files, label):
    rows = []
    for p in tqdm(files, desc=f"{label:9s}", ncols=100):
        try:
            feats = analyze_image(str(p))
        except Exception as e:
            feats = {"error": f"exception: {e}"}
        row = {"file": p.name, "label": label}
        row.update(feats)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-dir",      default="real")
    ap.add_argument("--synthetic-dir", default="synthetic_jpg")
    ap.add_argument("--out",           default="features.csv")
    ap.add_argument("--max-side",      type=int, default=None,
                    help="центр-кроп до N×N; None = без кропа")
    args = ap.parse_args()

    from image_analyzer import analyze_image
    params = {"max_side": args.max_side}

    all_rows = []
    for label, path in [("real", args.real_dir), ("synthetic", args.synthetic_dir)]:
        if not Path(path).exists():
            print(f"[skip] {path} не существует"); continue
        files = collect(path)
        print(f"{label}: {len(files)} файлов")
        for p in tqdm(files, desc=f"{label:9s}", ncols=100):
            try:
                feats = analyze_image(str(p), params)
            except Exception as e:
                feats = {"error": f"exception: {e}"}
            row = {"file": p.name, "label": label}
            row.update(feats)
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out, index=False)
    print(f"\nCSV: {args.out} ({len(df)} строк)")

    ok = df[df["error"].isna()] if "error" in df.columns else df
    if ok.empty:
        print("Все строки с ошибками — нечего сравнивать.")
        return

    cols = [c for c in SHOW if c in ok.columns]
    if not cols:
        return
    summary = ok.groupby("label")[cols].agg(["mean", "std"])
    print("\n=== Summary (mean ± std по классам) ===")
    print(summary.T.to_string(float_format=lambda x: f"{x:10.4f}"))


if __name__ == "__main__":
    main()