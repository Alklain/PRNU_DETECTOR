#!/usr/bin/env python3
"""
Bingo-генератор фотореалистичных изображений (датасет для PRNU-детекции).

Оси "бинго":
    category  — portrait | landscape | tech | architecture  (по n/4 на каждую)
    scene     — конкретная сцена внутри категории (задаёт субъект промпта)
    hero      — man | woman | child | dog | cat  (только для portrait)
    attrs     — lighting (всегда) + weather (улица) + clothing/age_build (люди)
    camera    — 5 разных камер

Ключевые отличия от предыдущей версии:
  * НЕ декартово произведение — сэмплирование с балансом по категориям;
  * сцена определяет допустимых героев (собаке не достаётся "formal attire");
  * промпт — короткое естественное предложение без "RAW / not CGI / ..." супа;
  * стабильный seed → тот же набор карт → идемпотентно.

Модель и endpoint:
    --provider {plusvibe,openai,custom}   или --base-url + --model
API-ключ: env IMG_KEY.
"""
import os
import sys
import io
import json
import time
import base64
import random
import argparse
import datetime
from pathlib import Path

import requests
from PIL import Image
from tqdm import tqdm
from openai import OpenAI, APIStatusError, APITimeoutError

# ------------------------------ пресеты ------------------------------
PROVIDERS = {
    "plusvibe": {"base_url": "https://plusvibeapi.ru/v1", "model": "gpt-image-2"},
    "openai":   {"base_url": "https://api.openai.com/v1", "model": "gpt-image-1"},
    "custom":   {"base_url": None, "model": None},
}
REQUEST_TIMEOUT = 320.0

# ------------------------------ сцены ------------------------------
# hero "none" означает "без человека". Поле "heroes" есть только у portrait.
SCENES = {
    "portrait": [
        {"id": "headshot",      "base": "a close-up headshot",
         "heroes": ["man", "woman", "child"]},
        {"id": "half_body",     "base": "a half-body portrait",
         "heroes": ["man", "woman", "child"]},
        {"id": "environmental", "base": "an environmental portrait",
         "heroes": ["man", "woman"]},
        {"id": "candid_street", "base": "a candid street portrait",
         "heroes": ["man", "woman"]},
        {"id": "pet",           "base": "a pet portrait",
         "heroes": ["dog", "cat"]},
    ],
    "landscape": [
        {"id": "mountain_lake", "base": "a mountain lake reflecting snowy peaks"},
        {"id": "forest_path",   "base": "a narrow trail through a dense pine forest"},
        {"id": "coastal_cliff", "base": "a rocky coastal cliff above the sea"},
        {"id": "desert_dune",   "base": "rolling desert sand dunes under an open sky"},
        {"id": "field_golden",  "base": "an open wheat field under a wide sky"},
        {"id": "river_valley",  "base": "a winding river through a green valley"},
        {"id": "alpine_meadow", "base": "an alpine meadow with wildflowers and distant peaks"},
        {"id": "winter_forest", "base": "a snow-covered forest clearing"},
    ],
    "tech": [
        {"id": "workstation",  "base": "a tidy workstation with a laptop and peripherals"},
        {"id": "camera_gear",  "base": "professional camera gear on a wooden table"},
        {"id": "mech_parts",   "base": "precision-machined metal parts on a workbench"},
        {"id": "server_rack",  "base": "an illuminated server rack in a data center"},
        {"id": "workshop",     "base": "hand tools laid out on a workshop bench"},
        {"id": "electronics",  "base": "an exposed circuit board with components"},
        {"id": "drone",        "base": "a quadcopter drone on a concrete surface"},
        {"id": "robot_arm",    "base": "an industrial robotic arm in a factory"},
    ],
    "architecture": [
        {"id": "modern_facade",      "base": "a modern glass-and-steel building facade"},
        {"id": "historic_cathedral", "base": "the ornate stone facade of a historic cathedral"},
        {"id": "skyscraper",         "base": "a glass skyscraper seen from below"},
        {"id": "residential_street", "base": "a row of townhouses on a quiet street"},
        {"id": "bridge",             "base": "a long suspension bridge over water"},
        {"id": "atrium",             "base": "an interior atrium with a large skylight"},
        {"id": "industrial",         "base": "an industrial warehouse exterior"},
        {"id": "old_town",           "base": "a cobblestone street in a historic old town"},
    ],
}

# ------------------------------ атрибуты ------------------------------
AGE_BUILD = {"young": "young", "middle": "middle-aged", "older": "older"}

CLOTHING = {
    "casual":  "in casual everyday clothes",
    "formal":  "in formal attire",
    "uniform": "in a work uniform",
    "winter":  "in a winter coat",
}

LIGHTING = {
    "golden_hour":     "warm golden-hour light",
    "overcast":        "soft overcast light",
    "midday":          "harsh midday sunlight",
    "blue_hour":       "cool blue-hour twilight",
    "indoor_tungsten": "warm indoor tungsten light",
    "studio":          "even studio lighting",
    "moody":           "low-key moody lighting",
}

WEATHER = {
    "clear":    "clear sky",
    "overcast": "overcast sky",
    "fog":      "light fog",
    "rain":     "light rain",
    "snow":     "light snow",
}

CAMERAS = [
    "Canon EOS R5, 50mm f/1.8",
    "Sony A7 III, 35mm f/2",
    "Nikon Z6 II, 85mm f/1.8",
    "Fujifilm X-T5, 23mm f/2",
    "iPhone 14 Pro",
]

# ------------------------------ сэмплирование ------------------------------
def sample_card(rng, category):
    """Одна карточка бинго с учётом семантической совместимости."""
    scene = rng.choice(SCENES[category])
    hero = rng.choice(scene["heroes"]) if "heroes" in scene else "none"
    camera = rng.choice(CAMERAS)

    attrs = {"lighting": rng.choice(list(LIGHTING))}

    # погода — только для улицы
    if category in ("landscape", "architecture"):
        attrs["weather"] = rng.choice(list(WEATHER))

    # одежда/возраст — только для людей в портрете
    if category == "portrait" and hero in ("man", "woman", "child"):
        attrs["clothing"] = rng.choice(list(CLOTHING))
        if hero in ("man", "woman"):         # ребёнку «возраст» не нужен
            attrs["age_build"] = rng.choice(list(AGE_BUILD))

    return {
        "category":   category,
        "scene_id":   scene["id"],
        "scene_base": scene["base"],
        "hero":       hero,
        "camera":     camera,
        "attrs":      attrs,
    }


def generate_cards(n, seed, categories=None):
    """Стратифицированный сэмплинг: равное число карт на категорию."""
    rng = random.Random(seed)
    cats = categories or list(SCENES.keys())
    per_cat, rem = divmod(n, len(cats))
    cards = []
    for i, cat in enumerate(cats):
        for _ in range(per_cat + (1 if i < rem else 0)):
            cards.append(sample_card(rng, cat))
    rng.shuffle(cards)   # перемешиваем, чтобы батч не был отсортирован по категориям
    return cards


# ------------------------------ промпт ------------------------------
def build_prompt(card):
    attrs = card["attrs"]
    hero  = card["hero"]

    if hero == "none":
        subject = card["scene_base"]
    else:
        if "age_build" in attrs:
            hp = f"a {AGE_BUILD[attrs['age_build']]} {hero}"
        else:
            hp = f"a {hero}"
        subject = f"{card['scene_base']} of {hp}"

    desc = []
    if "clothing" in attrs:
        desc.append(CLOTHING[attrs["clothing"]])
    if "weather" in attrs:
        desc.append(WEATHER[attrs["weather"]])
    if "lighting" in attrs:
        desc.append(LIGHTING[attrs["lighting"]])
    if desc:
        subject += ", " + ", ".join(desc)

    return (
        f"{subject}. Shot on {card['camera']}. "
        f"Photorealistic, natural colors, sharp focus, "
        f"no text, no watermark, no logo."
    )


def filename_for(index, card):
    return f"{index:04d}__{card['category']}__{card['scene_id']}__{card['hero']}.png"


# ------------------------------ api ------------------------------
def fetch_image_bytes(resp):
    d = resp.data[0]
    url = getattr(d, "url", None)
    b64 = getattr(d, "b64_json", None)
    if url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        return r.content
    if b64:
        return base64.b64decode(b64)
    raise RuntimeError("в ответе нет ни url, ни b64_json")


def generate_with_retry(client, model, size, prompt, retries=2):
    last = None
    for attempt in range(retries + 1):
        try:
            return client.images.generate(model=model, prompt=prompt, size=size, n=1)
        except APIStatusError as e:
            last = e
            if e.status_code in (502, 503) and attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise
        except APITimeoutError:
            raise
    raise last


def save_raw(content, out_dir, stem):
    """Сохраняет RAW-байты без resize/перекодирования (PRNU не убиваем)."""
    img = Image.open(io.BytesIO(content))
    img.load()
    fmt = (img.format or "PNG").lower()
    ext = "jpg" if fmt in ("jpeg", "jpg") else "png" if fmt == "png" else fmt
    path = out_dir / (stem + "." + ext)
    path.write_bytes(content)
    return path, img.width, img.height, fmt


# ------------------------------ main ------------------------------
def main():
    ap = argparse.ArgumentParser(description="Bingo-генератор синтетического фото-датасета.")
    ap.add_argument("--provider", default="plusvibe", choices=list(PROVIDERS))
    ap.add_argument("--model",    default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--size",     default="1024x1024")
    ap.add_argument("--n",        type=int, default=20)
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--categories", default=None,
                    help="через запятую: portrait,landscape,tech,architecture")
    ap.add_argument("--out",      default="synthetic")
    ap.add_argument("--delay",    type=float, default=1.5)
    ap.add_argument("--force",    action="store_true")
    ap.add_argument("--dry-run",  action="store_true")
    args = ap.parse_args()

    preset   = PROVIDERS[args.provider]
    model    = args.model    or preset["model"]
    base_url = args.base_url or preset["base_url"]

    cats = None
    if args.categories:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
        unknown = [c for c in cats if c not in SCENES]
        if unknown:
            sys.exit(f"Неизвестные категории: {unknown}. Доступно: {list(SCENES)}")

    cards = generate_cards(args.n, args.seed, cats)

    if args.dry_run:
        for i, c in enumerate(cards, 1):
            print(f"\n--- {i:02d} {filename_for(i, c)}")
            print(build_prompt(c))
        print(f"\nВсего карт: {len(cards)}  (seed={args.seed})")
        return

    api_key = os.environ.get("IMG_KEY")
    if not api_key:
        sys.exit("Ошибка: env IMG_KEY не задан")
    if not base_url or not model:
        sys.exit("Ошибка: нужны --base-url и --model (или --provider)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    client = OpenAI(base_url=base_url, api_key=api_key,
                    timeout=REQUEST_TIMEOUT, max_retries=0)

    manifest = {
        "provider": args.provider,
        "base_url": base_url,
        "model": model,
        "size_requested": args.size,
        "seed": args.seed,
        "categories": cats or list(SCENES.keys()),
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
        "items": [],
    }
    ok = skipped = failed = 0
    stop = False

    pbar = tqdm(cards, desc="Генерация", unit="карта", ncols=100)
    for i, card in enumerate(pbar, 1):
        stem = filename_for(i, card).rsplit(".", 1)[0]
        pbar.set_description(f"Генерация: {stem}")

        existing = list(out_dir.glob(stem + ".*"))
        if existing and not args.force:
            skipped += 1
            continue

        prompt = build_prompt(card)
        try:
            resp = generate_with_retry(client, model, args.size, prompt)
            content = fetch_image_bytes(resp)
            path, w, h, fmt = save_raw(content, out_dir, stem)
            manifest["items"].append({
                "file": path.name,
                "prompt": prompt,
                "bingo": {
                    "category": card["category"],
                    "scene_id": card["scene_id"],
                    "hero": card["hero"],
                    "attributes": card["attrs"],
                    "camera": card["camera"],
                },
                "size": [w, h],
                "format": fmt,
                "is_synthetic": True,
                "generator_model": model,
            })
            ok += 1
        except APIStatusError as e:
            if e.status_code == 402:
                tqdm.write(f"[STOP] Недостаточно баланса: {e}")
                stop = True
                break
            failed += 1
            tqdm.write(f"[FAIL] {stem}: HTTP {e.status_code}")
        except Exception as e:
            failed += 1
            tqdm.write(f"[FAIL] {stem}: {e}")

        pbar.set_postfix(ok=ok, skip=skipped, fail=failed)
        if args.delay > 0 and i < len(cards):
            time.sleep(args.delay)

    # досыпаем в manifest уже имеющиеся на диске файлы
    for i, card in enumerate(cards, 1):
        stem = filename_for(i, card).rsplit(".", 1)[0]
        matching = list(out_dir.glob(stem + ".*"))
        if not matching:
            continue
        path = matching[0]
        if any(it["file"] == path.name for it in manifest["items"]):
            continue
        try:
            with Image.open(path) as im:
                w, h = im.size
                fmt = (im.format or "").lower()
        except Exception:
            w, h, fmt = None, None, None
        manifest["items"].append({
            "file": path.name,
            "prompt": build_prompt(card),
            "bingo": {
                "category": card["category"],
                "scene_id": card["scene_id"],
                "hero": card["hero"],
                "attributes": card["attrs"],
                "camera": card["camera"],
            },
            "size": [w, h],
            "format": fmt,
            "is_synthetic": True,
            "generator_model": model,
        })

    manifest["ok"] = ok
    manifest["skipped"] = skipped
    manifest["failed"] = failed
    manifest["total"] = len(manifest["items"])
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    pbar.close()
    print()
    if stop:
        print("Остановлено: закончился баланс.")
    print(f"Готово. ok={ok}, skipped={skipped}, failed={failed}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()