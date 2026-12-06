#!/usr/bin/env python3
"""
Текстовый отчёт: фото → все ключевые фичи + вердикт + z-скоры.
Полезно, когда картинки переслать нельзя (email/чат/лог CI).

    python report_text.py --image real/DSCF0325.JPG
    python report_text.py --dir synthetic_jpg > report.txt
"""
import argparse
import json
from pathlib import Path

from image_analyzer import analyze_image
from dashboard import DISPLAY_ORDER, LABELS

VERDICT_RU = {"real": "Реальное фото", "synthetic": "Синтез ИИ"}
LINE = "=" * 78
SUB  = "-" * 78


def classify(metrics, ref_stats):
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
        return "synthetic", 0.5, 0.0, 0.0, 0
    zr /= n
    zs /= n
    if zr < zs:
        return "real", zs / (zr + zs), zr, zs, n
    return "synthetic", zr / (zr + zs), zr, zs, n


def _flag(z):
    if z is None:
        return "  "
    az = abs(z)
    if az >= 3:
        return "!!"
    if az >= 2:
        return " ?"
    return "  "


def report(path, metrics, ref_stats):
    verdict, conf, zr, zs, n = classify(metrics, ref_stats)
    lines = [LINE, f"  Файл: {Path(path).name}"]
    for k in ("camera_make", "camera_model", "iso", "datetime",
              "orig_w", "orig_h", "format", "below_1024"):
        if k in metrics and metrics[k] not in (None, "", 0):
            lines.append(f"  {k}: {metrics[k]}")
    lines.append(LINE)
    lines.append(f"  Вердикт:    {VERDICT_RU[verdict]}  ({int(conf*100)}%)")
    lines.append(f"  z к real:   {zr:.2f}")
    lines.append(f"  z к synth:  {zs:.2f}   ({n} фич)")
    lines.append(LINE)
    lines.append(f"  {'Фича':<34s} {'Значение':>10s} {'z_real':>8s} "
                 f"{'z_synth':>8s}  флаг")
    lines.append(SUB)
    for feat in DISPLAY_ORDER:
        v = metrics.get(feat)
        if v is None:
            continue
        r = ref_stats["real"].get(feat)
        s = ref_stats["synthetic"].get(feat)
        zr_f = (v - r["mean"]) / (r["std"] or 1e-9) if r else None
        zs_f = (v - s["mean"]) / (s["std"] or 1e-9) if s else None
        zr_s = f"{zr_f:+8.2f}" if zr_f is not None else "       —"
        zs_s = f"{zs_f:+8.2f}" if zs_f is not None else "       —"
        f1 = _flag(zr_f); f2 = _flag(zs_f)
        fl = f1 if abs(zr_f or 0) >= abs(zs_f or 0) else f2
        name = LABELS.get(feat, feat)
        lines.append(f"  {name:<34s} {v:>10.4g} {zr_s} {zs_s}  {fl}")
    lines.append(LINE)
    lines.append("  Флаги:  ' ' — в норме (|z|<2),  '?' — 2σ..3σ,  '!!' — >3σ")
    return "\n".join(lines)


def run_one(path, ref_stats):
    result = analyze_image(str(path), {"max_side": 1024})
    if "error" in result:
        return f"[ERROR] {path}: {result['error']}"
    return report(path, result, ref_stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--dir")
    ap.add_argument("--ref", default="reference_stats.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ref = json.load(open(args.ref, encoding="utf-8"))
    out_lines = []
    if args.image:
        out_lines.append(run_one(args.image, ref))
    elif args.dir:
        for p in sorted(Path(args.dir).iterdir()):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                out_lines.append(run_one(p, ref))
                out_lines.append("")
    else:
        ap.print_help()
        return
    text = "\n".join(out_lines)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Сохранено в {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()