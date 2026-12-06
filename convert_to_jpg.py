#!/usr/bin/env python3
"""
Конвертация синтетических изображений в JPEG с заданным качеством.

Сохраняет:
  * структуру файлов (все имена → .jpg);
  * manifest.json с обновлёнными полями (jpg_quality, source_file).

Пиксели НЕ ресайзятся. Кодирование JPEG — единственное преобразование.

    python convert_to_jpg.py --src synthetic --dst synthetic_jpg --quality 95
"""
import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def convert(src, dst, quality, subsampling, manifest_name="manifest.json"):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.iterdir()
                   if p.is_file() and p.suffix.lower() in EXTS)
    n = 0
    for p in tqdm(files, desc="JPEG", ncols=100):
        out = dst / (p.stem + ".jpg")
        with Image.open(p) as im:
            im.convert("RGB").save(
                out, "JPEG", quality=quality, subsampling=subsampling,
                optimize=True,
            )
        n += 1

    src_m = src / manifest_name
    if src_m.exists():
        with open(src_m, encoding="utf-8") as f:
            m = json.load(f)
        m["jpg_quality"] = quality
        m["jpg_subsampling"] = subsampling
        m["converted_from"] = str(src)
        for item in m.get("items", []):
            old = item.get("file", "")
            if old:
                item["source_file"] = old
                item["file"] = Path(old).stem + ".jpg"
        with open(dst / manifest_name, "w", encoding="utf-8") as f:
            json.dump(m, f, ensure_ascii=False, indent=2)

    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Конвертация синтетики в JPEG.")
    ap.add_argument("--src", default="synthetic")
    ap.add_argument("--dst", default="synthetic_jpg")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--subsampling", type=int, default=2,
                    help="0=4:4:4, 1=4:2:2, 2=4:2:0 (как у камер)")
    args = ap.parse_args()
    n = convert(args.src, args.dst, args.quality, args.subsampling)
    print(f"Готово: {n} файлов → {args.dst} (q={args.quality}, subsampling={args.subsampling})")