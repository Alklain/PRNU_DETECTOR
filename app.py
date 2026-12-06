"""
PRNU Detector — демо-сервис.

Флоу:
    GET  /         — форма загрузки
    POST /upload   — принять файл, показать превью + активировать «Проверить»
    POST /analyze  — анализ, рамка, вердикт с уверенностью, дашборд,
                     кнопка «Сохранить» + галочка «Оценка верна» (checked)
    POST /save     — сохранить кроп PNG + запись в JSONL; пометить file_id

Классификация:
    - Если classifier_v1.pkl загружен (_CLF != None) — primary = ML.
      z-score к reference_stats считается параллельно для диагностики.
    - Иначе — поведение как раньше: primary = z-score.
    Оба результата пишутся в JSONL.

Данные:
    data/logs/YYYY-MM-DD.jsonl     — все фичи + вердикт + user_correct/user_label
    data/crops/YYYY-MM-DD/<fid>.png — центр-кроп 1024×1024
    data/tmp/<session>/<fid>.*      — временный файл до сохранения (TTL 1 ч)

Развёртывание:
    python app.py                                          # локально
    gunicorn -w 2 -b 0.0.0.0:5000 --timeout 120 app:app    # Linux
"""
import os
import io
import json
import uuid
import time
import base64
import subprocess
from pathlib import Path
from datetime import datetime
from html import escape

from flask import Flask, request, jsonify
from PIL import Image, ImageOps

from image_analyzer import analyze_image
from dashboard import (build_dashboard_fragment, DISPLAY_ORDER, DASHBOARD_CSS)

from classifier import load_classifier

try:
    _CLF = load_classifier("classifier_v1.pkl")
    print(f"[OK] classifier loaded: {_CLF.version}, "
          f"threshold={_CLF.threshold:.2f}")
except FileNotFoundError:
    _CLF = None
    print("[WARN] classifier_v1.pkl не найден — работаем только на эталоне")
except Exception as e:
    _CLF = None
    print(f"[WARN] classifier not loaded: {e}")

# ------------------------------ конфиг ------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-me")

DATA_DIR  = Path(os.environ.get("PRNU_DATA", "data"))
LOGS_DIR  = DATA_DIR / "logs"
CROPS_DIR = DATA_DIR / "crops"
TMP_DIR   = DATA_DIR / "tmp"
SAVED_DIR = DATA_DIR / "saved"
for d in (LOGS_DIR, CROPS_DIR, TMP_DIR, SAVED_DIR):
    d.mkdir(parents=True, exist_ok=True)

REF_STATS = json.load(open(os.environ.get("PRNU_REF", "reference_stats.json"),
                           encoding="utf-8"))

MAX_SIDE    = 1024
TMP_TTL     = 3600
ALLOWED_EXT = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "heic", "heif"}
VERDICT_RU  = {"real": "Реальное фото", "synthetic": "Синтез ИИ"}


# ------------------------------ классификация ------------------------------
def classify_with_confidence(metrics, ref_stats):
    """Старый метод: средний |z| к эталонам real/synthetic."""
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
        verdict = "real"
        conf = zs / (zr + zs) if (zr + zs) > 0 else 0.5
    else:
        verdict = "synthetic"
        conf = zr / (zr + zs) if (zr + zs) > 0 else 0.5
    return verdict, conf, zr, zs


def combined_verdict(metrics, ref_stats, clf):
    z_verdict, z_conf, zr, zs = classify_with_confidence(metrics, ref_stats)
    
    out = {
        "z": {"verdict": z_verdict, "confidence": z_conf,
              "z_real": float(zr), "z_synth": float(zs)},
        "ml": None,
        "primary": "z",
        "verdict": z_verdict,
        "confidence": float(z_conf),
    }
    
    if clf is not None:
        try:
            r = clf.predict_metrics(metrics)
            if r.get("label"):
                out["ml"] = {
                    "verdict":         r["label"],
                    "prob_synthetic":  float(r["prob_synthetic"]),
                    "prob_real":       float(r["prob_real"]),
                    "confidence":      float(r["confidence"]),
                    "threshold":       float(r["threshold"]),
                    "version":         r["version"],
                    "top_features": [
                        {"name": t["name"], "z": float(t["z"])}
                        for t in r["top_features"]
                    ],
                }
                
                # --- ЛОГИКА ГИБРИДНОГО ВЕРДИКТА (ИСПРАВЛЕННАЯ) ---
                if r["label"] == z_verdict:
                    # Оба согласны — всё отлично
                    out["primary"] = "ml"
                    out["verdict"] = r["label"]
                    out["confidence"] = float(r["confidence"])
                else:
                    # Конфликт. Смотрим, кто насколько уверен.
                    # ML уверен, если его вероятность > 0.8 (или < 0.2)
                    ml_is_confident = (r["prob_synthetic"] > 0.8) or (r["prob_real"] > 0.8)
                    
                    if not ml_is_confident:
                        # Если ML не уверен в себе (болтается около 0.5), 
                        # доверяем физике (Z-score), так как картинка, 
                        # скорее всего, из другого домена (OOD).
                        out["primary"] = "z (conflict override)"
                        out["verdict"] = z_verdict
                        out["confidence"] = float(z_conf)
                    else:
                        # Если ML уверен в себе на 100%, доверяем ему
                        out["primary"] = "ml"
                        out["verdict"] = r["label"]
                        out["confidence"] = float(r["confidence"])
        except Exception as e:
            out["ml_error"] = str(e)
    return out


# ------------------------------ сессия ------------------------------
def get_session_id():
    return request.cookies.get("session_id") or uuid.uuid4().hex


def session_dir(sid):
    d = TMP_DIR / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


@app.after_request
def ensure_cookie(resp):
    if "session_id" not in request.cookies:
        resp.set_cookie("session_id", get_session_id(),
                        max_age=10 * 365 * 24 * 3600, samesite="Lax")
    return resp


# ------------------------------ утилиты ------------------------------
def cleanup_tmp():
    now = time.time()
    for p in TMP_DIR.rglob("*"):
        try:
            if p.is_file() and now - p.stat().st_mtime > TMP_TTL:
                p.unlink()
        except OSError:
            pass
    for d in TMP_DIR.iterdir():
        try:
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def pil_opens(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def ffmpeg_to_png(src, dst):
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), str(dst)],
            check=True, timeout=30,
        )
        return dst.exists()
    except Exception:
        return False


def save_meta(sid, file_id, meta):
    p = session_dir(sid) / f"{file_id}.meta.json"
    p.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_meta(sid, file_id):
    p = session_dir(sid) / f"{file_id}.meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def find_file(sid, file_id):
    matches = [p for p in session_dir(sid).glob(file_id + ".*")
               if not p.name.endswith(".meta.json")]
    return matches[0] if matches else None


def crop_rgb(path, max_side=MAX_SIDE):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        cw, ch = min(w, max_side), min(h, max_side)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        im = im.crop((x0, y0, x0 + cw, y0 + ch))
    return im


def preview_b64(path, max_side=MAX_SIDE):
    im = crop_rgb(path, max_side)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode(), im.size


def save_crop(path, out_path):
    im = crop_rgb(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, "PNG", optimize=True)
    return im.size


def append_log(record):
    day = datetime.utcnow().strftime("%Y-%m-%d")
    p = LOGS_DIR / f"{day}.jsonl"
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ------------------------------ HTML ------------------------------
BASE_CSS = """
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif;
         max-width: 1100px; margin: 20px auto; padding: 0 20px;
         background: #f5f6fa; color: #222; }
  h1 { margin-bottom: 4px; }
  .sub { color: #666; margin-top: 0; }
  .upload-box { border: 2px dashed #b6bcc8; background: #fff;
                border-radius: 10px; padding: 30px; text-align: center; }
  .upload-box:hover { border-color: #4a7cff; }
  button { padding: 12px 28px; font-size: 16px; border: none;
           border-radius: 6px; cursor: pointer; font-weight: 600; }
  button.primary { background: #4a7cff; color: #fff; }
  button.primary:hover { background: #3a6ae8; }
  button.success { background: #1e9d4a; color: #fff; }
  button.success:hover { background: #178a3e; }
  button:disabled { background: #ccc; cursor: not-allowed; color: #666; }
  .preview-wrap { display: inline-block; }
  .preview { max-width: 100%; max-height: 480px; border-radius: 6px;
             display: block; }
  .frame-real      { border: 8px solid #1e9d4a; border-radius: 12px; }
  .frame-synthetic { border: 8px solid #d93025; border-radius: 12px; }
  .verdict { font-size: 22px; font-weight: 700; margin: 12px 0; }
  .verdict.real      { color: #146b32; }
  .verdict.synthetic { color: #9c1c14; }
  .meta { color: #666; font-size: 13px; margin-top: 6px; }
  .err { background: #fde8ea; border: 2px solid #d93025;
         padding: 16px; border-radius: 8px; margin: 16px 0; }
  .actions { margin-top: 16px; display: flex; gap: 20px;
             align-items: center; flex-wrap: wrap; }
  .checkbox { font-size: 14px; }
  a.back { display: inline-block; margin-top: 12px; color: #4a7cff;
           text-decoration: none; font-weight: 600; }
  a.back:hover { text-decoration: underline; }

  /* ML-блок */
  .ml-panel { margin: 14px 0; background: #fff; border: 1px solid #dde2ea;
              border-radius: 8px; padding: 12px 16px; }
  .ml-title { font-weight: 600; font-size: 14px; margin-bottom: 6px;
              color: #333; }
  .ml-bar { position: relative; height: 20px; background: #eef1f6;
            border-radius: 4px; overflow: hidden; margin: 6px 0; }
  .ml-bar-real  { position: absolute; left: 0; top: 0; height: 100%;
                  background: #7fb287; }
  .ml-bar-synth { position: absolute; right: 0; top: 0; height: 100%;
                  background: #d97773; }
  .ml-bar-label { position: absolute; width: 100%; height: 100%;
                  display: flex; align-items: center;
                  justify-content: center; font-size: 11px;
                  color: #1a1a1a; font-weight: 600; }
  .ml-top { font-family: ui-monospace, Consolas, monospace; font-size: 12px;
            color: #444; word-break: break-word; line-height: 1.6; }
  .ml-secondary { color: #888; font-size: 12px; margin-top: 4px; }
"""


def render(content):
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>PRNU Detector</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js" charset="utf-8"></script>
<style>{BASE_CSS}{DASHBOARD_CSS}</style>
</head><body>
<h1>🔍 PRNU Image Detector</h1>
<p class="sub">Проверка изображения: реальное фото или синтез ИИ</p>
{content}
</body></html>"""


# ------------------------------ страницы ------------------------------
def page_index():
    return render(f"""
    <form method="post" action="/upload" enctype="multipart/form-data">
      <div class="upload-box">
        <input type="file" name="image" accept="image/*" required>
        <br><br>
        <button type="submit" class="primary">Загрузить</button>
      </div>
    </form>
    """)


def page_error(msg):
    return render(f"""
    <div class="err"><b>Ошибка:</b> {escape(str(msg))}</div>
    <a href="/" class="back">← Загрузить другое</a>
    """)


def page_upload_preview(file_id, filename, orig_w, orig_h, img_b64):
    return render(f"""
    <div class="panel">
      <div class="preview-wrap">
        <img class="preview" src="data:image/png;base64,{img_b64}">
      </div>
      <div class="meta">{escape(filename)} · {orig_w}×{orig_h}px</div>
    </div>
    <form method="post" action="/analyze">
      <input type="hidden" name="file_id" value="{file_id}">
      <div class="actions">
        <button type="submit" class="primary">Проверить</button>
        <a href="/" class="back">← Загрузить другое</a>
      </div>
    </form>
    """)


def _ml_block_html(ml):
    """HTML-фрагмент: ML-решение + вероятность + топ-5 фич."""
    p_syn = ml["prob_synthetic"]
    p_real = ml["prob_real"]
    pct_syn = int(round(p_syn * 100))
    pct_real = 100 - pct_syn
    top = ", ".join(
        f"{escape(t['name'])} (z={t['z']:+.2f})"
        for t in ml["top_features"][:5]
    )
    return f"""
    <div class="ml-panel">
      <div class="ml-title">
        ML-модель <span style="color:#888;font-weight:400">({escape(ml['version'])})</span>:
        P(synthetic) = <b>{p_syn:.3f}</b>,
        порог = {ml['threshold']:.2f}
      </div>
      <div class="ml-bar">
        <div class="ml-bar-real"  style="width:{pct_real}%"></div>
        <div class="ml-bar-synth" style="width:{pct_syn}%"></div>
        <div class="ml-bar-label">
          real {pct_real}%  ·  synthetic {pct_syn}%
        </div>
      </div>
      <div class="ml-secondary">
        Топ-5 фич, «смутивших» модель (z-оценка к train-распределению):
      </div>
      <div class="ml-top">{top}</div>
    </div>
    """


def page_analyze(file_id, combined, img_b64, dashboard_html):
    verdict = combined["verdict"]
    confidence = combined["confidence"]
    z = combined["z"]
    zr, zs = z["z_real"], z["z_synth"]
    ml = combined.get("ml")
    conf_pct = int(round(confidence * 100))

    # основной блок
    primary_name = "ML-модель" if combined["primary"] == "ml" else "z-эталон"
    primary_html = f"""
    <div class="verdict {verdict}">
      {VERDICT_RU[verdict]} (уверенность {conf_pct}%)
    </div>
    <div class="meta">
      Источник решения: <b>{primary_name}</b> ·
      z-score к real = {zr:.2f} · к synth = {zs:.2f}
      (меньше — ближе)
    </div>
    """

    ml_html = _ml_block_html(ml) if ml else f"""
    <div class="ml-panel">
      <div class="ml-secondary">
        ML-модель не загружена — используется только z-эталон.
      </div>
    </div>
    """

    return render(f"""
    <div class="panel">
      <div class="preview-wrap frame-{verdict}">
        <img class="preview" src="data:image/png;base64,{img_b64}">
      </div>
      {primary_html}
      {ml_html}
    </div>

    <form method="post" action="/save" id="save-form">
      <input type="hidden" name="file_id" value="{file_id}">
      <div class="actions">
        <label class="checkbox">
          <input type="checkbox" name="user_correct" value="1" checked>
          Оценка верна
        </label>
        <button type="submit" class="success">Сохранить в датасет</button>
        <a href="/" class="back">← Не сохранять</a>
      </div>
    </form>

    {dashboard_html}
    """)


def page_saved():
    return render(f"""
    <div class="panel">
      <div class="verdict real">✅ Сохранено</div>
      <div class="meta">Запись добавлена в лог. Спасибо!</div>
      <a href="/" class="back">← Загрузить следующее</a>
    </div>
    """)


# ------------------------------ роуты ------------------------------
@app.route("/", methods=["GET"])
def index():
    return page_index()


@app.route("/upload", methods=["POST"])
def upload():
    cleanup_tmp()
    sid = get_session_id()

    if "image" not in request.files or not request.files["image"].filename:
        return page_error("Файл не загружен")
    f = request.files["image"]
    fname = f.filename
    ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
    if ext not in ALLOWED_EXT:
        return page_error(f"Недопустимый формат: .{ext}")

    file_id = uuid.uuid4().hex
    dst = session_dir(sid) / f"{file_id}.{ext}"
    f.save(str(dst))

    if not pil_opens(dst):
        png = dst.with_suffix(".png")
        if ffmpeg_to_png(dst, png):
            dst.unlink(missing_ok=True)
            dst = png
        else:
            return page_error(
                "Формат не поддерживается (PIL/ffmpeg не смогли открыть)")

    try:
        with Image.open(dst) as im:
            orig_w, orig_h = im.size
    except Exception as e:
        return page_error(f"Не удалось прочитать изображение: {e}")

    save_meta(sid, file_id, {"filename": fname, "orig_w": orig_w,
                             "orig_h": orig_h, "ext": dst.suffix.lstrip(".")})

    img_b64, _ = preview_b64(dst)
    return page_upload_preview(file_id, fname, orig_w, orig_h, img_b64)


@app.route("/analyze", methods=["POST"])
def analyze():
    sid = get_session_id()
    file_id = request.form.get("file_id", "")
    if not file_id:
        return page_error("Некорректный запрос")

    path = find_file(sid, file_id)
    if not path:
        return page_error("Файл не найден (сессия истекла?)")

    try:
        result = analyze_image(str(path), {"max_side": MAX_SIDE},
                               return_visuals=True)
    except Exception as e:
        return page_error(f"Ошибка анализа: {e}")

    if "error" in result:
        return page_error(f"Анализ не удался: {result['error']}")

    metrics = result["metrics"]
    visuals = result["visuals"]

    combined = combined_verdict(metrics, REF_STATS, _CLF)

    # кэшируем результат (ML + z) в meta, чтобы /save не пересчитывал
    meta = load_meta(sid, file_id)
    meta["analysis"] = combined
    save_meta(sid, file_id, meta)

    img_b64, _ = preview_b64(path)
    dashboard_html = build_dashboard_fragment(
        metrics, visuals, REF_STATS, combined["verdict"])

    return page_analyze(file_id, combined, img_b64, dashboard_html)


@app.route("/save", methods=["POST"])
def save():
    sid = get_session_id()
    file_id = request.form.get("file_id", "")
    if not file_id:
        return page_error("Некорректные параметры")

    marker = SAVED_DIR / file_id
    if marker.exists():
        return page_saved()

    path = find_file(sid, file_id)
    if not path:
        return page_error("Файл не найден (сессия истекла?)")

    meta = load_meta(sid, file_id)
    analysis = meta.get("analysis") or {}

    user_correct = request.form.get("user_correct") == "1"

    # features пересчитываем для лога (гарантия свежести и
    # независимость от meta)
    try:
        metrics = analyze_image(str(path), {"max_side": MAX_SIDE})
    except Exception as e:
        return page_error(f"Ошибка при пересчёте: {e}")

    if not analysis:
        analysis = combined_verdict(metrics, REF_STATS, _CLF)
    if "error" in metrics:
        return page_error(f"Анализ не удался: {metrics['error']}")

    verdict = analysis["verdict"]
    confidence = analysis["confidence"]
    primary = analysis.get("primary", "z")
    z = analysis.get("z") or {"z_real": 0.0, "z_synth": 0.0}
    ml = analysis.get("ml") or {}

    day = datetime.utcnow().strftime("%Y-%m-%d")
    crop_rel = f"crops/{day}/{file_id}.png"
    try:
        cw, ch = save_crop(path, DATA_DIR / crop_rel)
    except Exception as e:
        return page_error(f"Не удалось сохранить кроп: {e}")

    user_label = verdict if user_correct else (
        "synthetic" if verdict == "real" else "real"
    )

    record = {
        "ts":                datetime.utcnow().isoformat() + "Z",
        "session":           sid,
        "file_id":           file_id,
        "original_filename": meta.get("filename", ""),
        "orig_size":         [meta.get("orig_w"), meta.get("orig_h")],
        # итоговый вердикт
        "verdict":           verdict,
        "confidence":        round(float(confidence), 4),
        "primary":           primary,         # "ml" | "z"
        # z-эталон
        "z_real":            round(float(z.get("z_real", 0.0)), 4),
        "z_synth":           round(float(z.get("z_synth", 0.0)), 4),
        "z_verdict":         z.get("verdict"),
        "z_confidence":      round(float(z.get("confidence", 0.5)), 4),
        # ML
        "ml_verdict":        ml.get("verdict"),
        "ml_prob_synthetic": (round(float(ml["prob_synthetic"]), 4)
                              if "prob_synthetic" in ml else None),
        "ml_threshold":      (round(float(ml["threshold"]), 4)
                              if "threshold" in ml else None),
        "ml_version":        ml.get("version"),
        "ml_top_features":   ml.get("top_features") or [],
        # обратная связь
        "user_correct":      user_correct,
        "user_label":        user_label,
        # фичи и кроп
        "features":          metrics,
        "crop":              crop_rel,
        "crop_size":         [cw, ch],
    }
    append_log(record)
    marker.touch()

    try:
        path.unlink()
    except OSError:
        pass
    (session_dir(sid) / f"{file_id}.meta.json").unlink(missing_ok=True)

    return page_saved()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)