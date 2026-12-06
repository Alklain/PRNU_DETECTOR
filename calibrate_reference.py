#!/usr/bin/env python3
"""
Строит reference_stats.json из CSV, собранного analyze_dataset.py.

    python calibrate_reference.py --features features_50_v2.csv --out reference_stats.json

Содержит mean/std по всем числовым фичам для real и synthetic.
Это эталон, с которым дашборд сравнивает каждое новое фото.
При пересборке датасета — перегенерировать (дашборд не меняется).
"""
import argparse
import json
import numpy as np
import pandas as pd

# служебные колонки, которые не являются фичами
SKIP = {"image_h", "image_w", "orig_h", "orig_w", "crop_y0", "crop_x0",
        "n_valid", "n_pixels", "iso", "below_1024"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features_50_v2.csv")
    ap.add_argument("--out",      default="reference_stats.json")
    ap.add_argument("--version",  default="v2")
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--jpg-quality", type=int, default=95)
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    if "error" in df.columns:
        df = df[df["error"].isna()]
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns
               if c not in SKIP]

    ref = {
        "version":     args.version,
        "max_side":    args.max_side,
        "jpg_quality": args.jpg_quality,
        "real":        {},
        "synthetic":   {},
    }
    for label, key in [("real", "real"), ("synthetic", "synthetic")]:
        sub = df[df["label"] == label]
        for feat in numeric:
            vals = sub[feat].dropna()
            if len(vals) < 3:
                continue
            ref[key][feat] = {
                "mean": float(vals.mean()),
                "std":  float(vals.std()),
                "n":    int(len(vals)),
            }
        ref[key]["_n"] = int(len(sub))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False, indent=2)

    n_real = ref["real"].get("_n", 0)
    n_synth = ref["synthetic"].get("_n", 0)
    print(f"Готово: {args.out}  (real={n_real}, synthetic={n_synth}, "
          f"фич={len(numeric)})")


if __name__ == "__main__":
    main()