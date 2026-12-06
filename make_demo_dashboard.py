#!/usr/bin/env python3
"""
Превью дашборда для одного изображения или папки.

    python make_demo_dashboard.py --image real/DSCF0325.JPG --open
    python make_demo_dashboard.py --dir synthetic_jpg --open
    python make_demo_dashboard.py --dir real --open

Результаты — dashboards/*_dashboard.html (самодостаточные файлы).
"""
import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageOps

from image_analyzer import analyze_image
from dashboard import build_dashboard_html, DISPLAY_ORDER

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def classify(metrics, ref_stats):
    """Rule-based классификация по сумме |z| к real и synth."""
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
    verdict = "real" if n and zr < zs else "synthetic"
    return verdict, (zr / max(n, 1), zs / max(n, 1))


def crop_for_preview(path, max_side=1024):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        cw, ch = min(w, max_side), min(h, max_side)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def render_one(path, ref_stats, out_dir):
    path = Path(path)
    result = analyze_image(str(path), {"max_side": 1024}, return_visuals=True)
    if "error" in result:
        print(f"[skip] {path.name}: {result['error']}")
        return None
    verdict, (zr, zs) = classify(result["metrics"], ref_stats)
    img_b64 = crop_for_preview(str(path), 1024)
    html = build_dashboard_html(
        metrics=result["metrics"],
        visuals=result["visuals"],
        ref_stats=ref_stats,
        verdict=verdict,
        image_b64=img_b64,
    )
    out = Path(out_dir) / (path.stem + "_dashboard.html")
    out.write_text(html, encoding="utf-8")
    print(f"{path.name:42s} {verdict:9s}  z_real={zr:5.2f}  z_synth={zs:5.2f}  -> {out.name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--dir")
    ap.add_argument("--ref", default="reference_stats.json")
    ap.add_argument("--out", default="dashboards")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    ref_stats = json.load(open(args.ref, encoding="utf-8"))
    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.image:
        out = render_one(args.image, ref_stats, args.out)
        if args.open and out:
            import webbrowser
            webbrowser.open(out.resolve().as_uri())
        return

    if args.dir:
        files = sorted(p for p in Path(args.dir).iterdir() if p.suffix.lower() in EXTS)
        print(f"Обрабатываю {len(files)} файлов из {args.dir}")
        first = None
        for p in files:
            out = render_one(p, ref_stats, args.out)
            if out and first is None:
                first = out
        if args.open and first:
            import webbrowser
            webbrowser.open(first.resolve().as_uri())
        return

    ap.print_help()


if __name__ == "__main__":
    main()