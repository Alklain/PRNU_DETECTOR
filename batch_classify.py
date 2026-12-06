#!/usr/bin/env python3
"""
Батч-проверка: прогоняет все файлы из real/ и synthetic_jpg/ через
классификатор (тот же, что в app.py), сравнивает с ground truth.

    # вариант A: пересчитать признаки заново
    python batch_classify.py --real-dir real --synthetic-dir synthetic_jpg

    # вариант B: взять готовый features.csv (быстро, без пересчёта)
    python batch_classify.py --features features_v3.csv

    # с сохранением подробного CSV
    python batch_classify.py --features features_v3.csv --out predictions.csv
"""
import argparse
import json
from pathlib import Path
from collections import Counter

import pandas as pd
from tqdm import tqdm

from dashboard import DISPLAY_ORDER


# ---- классификатор: точно тот же, что в app.py ----
def classify_with_confidence(metrics, ref_stats):
    zr = zs = 0.0
    n = 0
    for feat in DISPLAY_ORDER:
        v = metrics.get(feat)
        if v is None:
            continue
        r = ref_stats["real"].get(feat)
        s = ref_stats["synthetic"].get(feat)
        if r:
            zr += abs((v - r["mean"]) / (r["std"] or 1e-9))
        if s:
            zs += abs((v - s["mean"]) / (s["std"] or 1e-9))
        n += 1
    if n == 0:
        return "synthetic", 0.5, 0.0, 0.0
    zr /= n
    zs /= n
    if zr < zs:
        return "real", zs / (zr + zs) if (zr + zs) > 0 else 0.5, zr, zs
    return "synthetic", zr / (zr + zs) if (zr + zs) > 0 else 0.5, zr, zs


# ---- сбор признаков ----
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def compute_features(real_dir, synth_dir, max_side=1024):
    from image_analyzer import analyze_image
    rows = []
    for label, path in [("real", real_dir), ("synthetic", synth_dir)]:
        files = sorted(p for p in Path(path).rglob("*")
                       if p.suffix.lower() in EXTS)
        print(f"{label}: {len(files)} файлов из {path}")
        for p in tqdm(files, desc=label, ncols=100):
            try:
                feats = analyze_image(str(p), {"max_side": max_side})
            except Exception as e:
                feats = {"error": str(e)}
            row = {"file": p.name, "label": label}
            row.update(feats)
            rows.append(row)
    return pd.DataFrame(rows)


# ---- метрики ----
def confusion_matrix(df):
    """Строки — истина, столбцы — предсказание."""
    cm = pd.crosstab(df["true"], df["pred"], dropna=False)
    for lbl in ("real", "synthetic"):
        if lbl not in cm.columns: cm[lbl] = 0
        if lbl not in cm.index:   cm.loc[lbl] = 0
    return cm[["real", "synthetic"]].loc[["real", "synthetic"]]


def metrics_from_cm(cm):
    tp = cm.loc["synthetic", "synthetic"]
    tn = cm.loc["real", "real"]
    fp = cm.loc["real", "synthetic"]   # real, но названо synthetic
    fn = cm.loc["synthetic", "real"]   # synth, но названо real
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec_s = tp / max(tp + fp, 1)
    rec_s  = tp / max(tp + fn, 1)
    f1_s   = 2 * prec_s * rec_s / max(prec_s + rec_s, 1e-9)
    prec_r = tn / max(tn + fn, 1)
    rec_r  = tn / max(tn + fp, 1)
    f1_r   = 2 * prec_r * rec_r / max(prec_r + rec_r, 1e-9)
    return {
        "accuracy": acc,
        "precision_real": prec_r, "recall_real": rec_r, "f1_real": f1_r,
        "precision_synth": prec_s, "recall_synth": rec_s, "f1_synth": f1_s,
        "macro_f1": (f1_r + f1_s) / 2,
    }


# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None,
                    help="готовый features.csv; если не задан — пересчитать")
    ap.add_argument("--real-dir",      default="real")
    ap.add_argument("--synthetic-dir", default="synthetic_jpg")
    ap.add_argument("--ref",           default="reference_stats.json")
    ap.add_argument("--max-side",      type=int, default=1024)
    ap.add_argument("--out",           default=None,
                    help="сохранить подробный CSV с предсказаниями")
    ap.add_argument("--errors-limit",  type=int, default=20,
                    help="сколько ошибок показать (0 = все)")
    args = ap.parse_args()

    ref_stats = json.load(open(args.ref, encoding="utf-8"))

    # 1) признаки
    if args.features:
        print(f"Читаю признаки из {args.features}")
        df = pd.read_csv(args.features)
    else:
        df = compute_features(args.real_dir, args.synthetic_dir, args.max_side)

    # 2) фильтр ошибок
    n_total = len(df)
    if "error" in df.columns:
        err_mask = df["error"].notna() & (df["error"].astype(str) != "nan")
        n_err = int(err_mask.sum())
        if n_err:
            print(f"⚠️  {n_err} файлов с ошибками анализа — исключены")
        df = df[~err_mask].copy()

    # 3) классификация
    preds, confs, zrs, zss = [], [], [], []
    for _, row in df.iterrows():
        verdict, conf, zr, zs = classify_with_confidence(row.to_dict(), ref_stats)
        preds.append(verdict); confs.append(conf); zrs.append(zr); zss.append(zs)
    df["pred"]       = preds
    df["confidence"] = confs
    df["z_real"]     = zrs
    df["z_synth"]    = zss
    df["true"]       = df["label"]
    df["correct"]    = df["true"] == df["pred"]

    # 4) вывод
    print()
    print("=" * 72)
    print(f"  Всего файлов:            {n_total}")
    print(f"  Успешно проанализировано:{len(df)}")
    print(f"  Real (истина):           {(df['true']=='real').sum()}")
    print(f"  Synthetic (истина):      {(df['true']=='synthetic').sum()}")
    print("=" * 72)

    cm = confusion_matrix(df)
    m = metrics_from_cm(cm)

    print("\nConfusion matrix  (строки = истина, столбцы = предсказание):")
    print(f"  {'':<12}{'pred real':>12}{'pred synth':>14}{'всего':>10}")
    for lbl in ("real", "synthetic"):
        row_sum = int(cm.loc[lbl].sum())
        print(f"  {lbl:<12}{int(cm.loc[lbl,'real']):>12}"
              f"{int(cm.loc[lbl,'synthetic']):>14}{row_sum:>10}")

    print("\nМетрики:")
    print(f"  Accuracy:      {m['accuracy']:.3f}")
    print(f"  Macro F1:      {m['macro_f1']:.3f}")
    print(f"  Real:          P={m['precision_real']:.3f}  "
          f"R={m['recall_real']:.3f}  F1={m['f1_real']:.3f}")
    print(f"  Synthetic:     P={m['precision_synth']:.3f}  "
          f"R={m['recall_synth']:.3f}  F1={m['f1_synth']:.3f}")

    # 5) уверенность по правильным / ошибочным
    correct_df = df[df["correct"]]
    wrong_df   = df[~df["correct"]]
    print("\nУверенность:")
    print(f"  Правильные  n={len(correct_df):3d}  "
          f"conf mean={correct_df['confidence'].mean():.3f}  "
          f"median={correct_df['confidence'].median():.3f}")
    if len(wrong_df):
        print(f"  Ошибочные   n={len(wrong_df):3d}  "
              f"conf mean={wrong_df['confidence'].mean():.3f}  "
              f"median={wrong_df['confidence'].median():.3f}")

    # 6) ошибки
    if len(wrong_df):
        print(f"\nОшибки (до {args.errors_limit or '∞'}):")
        shown = wrong_df if not args.errors_limit else wrong_df.head(args.errors_limit)
        for _, r in shown.iterrows():
            print(f"  ✗ {r['file']:<40s}  "
                  f"true={r['true']:<10s} pred={r['pred']:<10s}  "
                  f"conf={r['confidence']:.2f}  "
                  f"zR={r['z_real']:.2f} zS={r['z_synth']:.2f}")
    else:
        print("\n✅ Ошибок нет.")

    # 7) распределение по файлам (для быстрой проверки)
    print("\nРаспределение предсказаний по классам:")
    for lbl in ("real", "synthetic"):
        sub = df[df["true"] == lbl]
        n_r = int((sub["pred"] == "real").sum())
        n_s = int((sub["pred"] == "synthetic").sum())
        print(f"  {lbl:<12} -> real={n_r:<4} synthetic={n_s:<4}")

    # 8) сохранение
    if args.out:
        cols = ["file", "true", "pred", "correct", "confidence",
                "z_real", "z_synth", "label"]
        cols = [c for c in cols if c in df.columns]
        df[cols].to_csv(args.out, index=False)
        print(f"\nПодробный CSV: {args.out}  ({len(df)} строк)")


if __name__ == "__main__":
    main()