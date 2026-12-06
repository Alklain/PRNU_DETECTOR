"""
Сборка HTML-дашборда для одного изображения.

Вход:
    metrics      — dict из analyze_image(return_visuals=False)
    visuals      — dict из analyze_image(return_visuals=True)["visuals"]
    ref_stats    — dict из reference_stats.json
    verdict      — "real" | "synthetic"
    image_b64    — base64-превью (опционально)

Выход: HTML-строка (Plotly через CDN, самодостаточная страница).
"""
import base64
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

# Человеческие подписи
LABELS = {
    "std":                 "Стандартное отклонение шума",
    "skew":                "Асимметрия (skewness)",
    "kurt":                "Эксцесс (kurtosis)",
    "m5":                  "5-й момент",
    "m6":                  "6-й момент",
    "std_ratio":           "std / MAD (тяжесть хвостов)",
    "tail_q99_q50":        "Хвост q99 / q50",
    "tail_q999_q50":       "Хвост q99.9 / q50",
    "entropy":             "Энтропия гистограммы",
    "sym_err":             "Ошибка симметрии",
    "peak":                "Пик гистограммы",
    "fft_ring_high_frac":  "Доля высокочастотной энергии FFT",
    "fft_peak_025_ratio":  "Пик FFT @0.25 (апскейлер)",
    "fft_peak_05_ratio":   "Пик FFT @0.5 (JPEG-блочность)",
    "fft_flatness":        "Спектральная плоскость FFT",
    "patch_std_mean":      "Среднее std по патчам",
    "patch_std_cv":        "Неоднородность шума (CV по патчам)",
    "patch_kurt_mean":     "Средний kurt по патчам",
    "valid_ratio":         "Доля валидных пикселей",
}


# ============== ЗАМЕНИТЬ DISPLAY_ORDER ==============
DISPLAY_ORDER = [
    "ac_h_lag16",          # d=2.35
    "ac_h_lag8",           # d=2.23
    "ac_h_lag32",          # d=2.12
    "skew",                # d=2.04
    "fft_peak_05_ratio",   # d=1.96
    "fft_ring_high_frac",  # d=1.76
    "ac_h_lag4",           # d=1.61
    "m5",                  # d=1.38
    "std_ratio",           # d=1.23
    "tail_q999_q50",       # d=1.22
    "patch_std_cv",        # d=1.22
    "entropy",             # d=1.17
    "kurt",                # d=1.13
    "patch_kurt_mean",     # d=1.10
    "std",                 # d=0.50
    "patch_std_mean",      # d=0.50
    "fft_peak_025_ratio",  # ~0 (не разделяет)
]

# ============== ДОПОЛНИТЬ LABELS ==============
LABELS.update({
    "ac_h_lag4":  "Автокорр. H, лаг 4",
    "ac_h_lag8":  "Автокорр. H, лаг 8",
    "ac_h_lag16": "Автокорр. H, лаг 16",
    "ac_h_lag32": "Автокорр. H, лаг 32",
})

def _z(v, ref):
    if not ref or "mean" not in ref:
        return None
    s = ref.get("std") or 1e-9
    return (v - ref["mean"]) / s


def _feature_table(metrics, ref_stats):
    rows_html = []
    sum_abs_z_real = 0.0
    sum_abs_z_synth = 0.0
    used = 0
    for feat in DISPLAY_ORDER:
        if feat not in metrics:
            continue
        v = metrics[feat]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        ref_r = ref_stats.get("real", {}).get(feat)
        ref_s = ref_stats.get("synthetic", {}).get(feat)
        zr = _z(v, ref_r)
        zs = _z(v, ref_s)
        if zr is not None:
            sum_abs_z_real += abs(zr)
        if zs is not None:
            sum_abs_z_synth += abs(zs)
        used += 1

        def fmt(x):
            return "—" if x is None else f"{x:+.2f}"

        def cls(z):
            if z is None: return ""
            az = abs(z)
            if az >= 3: return "z-bad"
            if az >= 2: return "z-warn"
            return "z-ok"

        closer = ""
        if zr is not None and zs is not None:
            closer = "real" if abs(zr) < abs(zs) else "synth"

        label = LABELS.get(feat, feat)
        rows_html.append(
            f"<tr class='row-{closer}'>"
            f"<td class='feat'>{label}</td>"
            f"<td class='val'>{v:.4g}</td>"
            f"<td class='zr {cls(zr)}'>{fmt(zr)}</td>"
            f"<td class='zs {cls(zs)}'>{fmt(zs)}</td>"
            f"<td class='closer'>{closer or '—'}</td>"
            f"</tr>"
        )

    avg_real = sum_abs_z_real / used if used else None
    avg_synth = sum_abs_z_synth / used if used else None
    if avg_real is not None and avg_synth is not None:
        agg_verdict = "real" if avg_real < avg_synth else "synthetic"
        agg_html = (
            f"<div class='agg'>"
            f"Совокупный z-score: <b>real</b> = {avg_real:.2f}, "
            f"<b>synthetic</b> = {avg_synth:.2f} → "
            f"по статистикам фото ближе к <b class='{agg_verdict}'>{agg_verdict}</b>"
            f"</div>"
        )
    else:
        agg_html = ""

    return f"""
    <table class='feat-table'>
      <thead><tr>
        <th>Фича</th><th>Фото</th>
        <th>z к real</th><th>z к synth</th><th>Ближе к</th>
      </tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    {agg_html}
    """


def _fig_hist(visuals, ref_stats=None):
    h = visuals.get("hist")
    if not h:
        return ""
    x, y = h["centers"], h["values"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Это фото",
                             line=dict(color="#4a7cff", width=2.5)))
    # ориентир: нормальное распределение с той же шкалой
    sigma = 1.0
    gauss = (1.0 / np.sqrt(2 * np.pi * sigma**2)) * np.exp(-np.array(x)**2 / (2 * sigma**2))
    gauss = gauss / gauss.sum() * 1.0  # не нормируем, просто для формы
    fig.add_trace(go.Scatter(x=x, y=gauss / gauss.max() * max(y),
                             mode="lines", name="Гаусс N(0,1)",
                             line=dict(color="#999", dash="dash", width=1.5)))
    fig.update_layout(
        title="Гистограмма остатка PRNU (нормированный)",
        xaxis_title="(residual − μ) / σ",
        yaxis_title="Плотность",
        height=340, margin=dict(l=40, r=20, t=40, b=40),
        template="plotly_white", showlegend=True,
    )
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _fig_fft(visuals):
    F = visuals.get("fft_log")
    if not F:
        return ""
    F = np.array(F)
    fig = go.Figure(go.Heatmap(z=F, colorscale="Viridis", showscale=True,
                               colorbar=dict(title="log|F|")))
    fig.update_layout(
        title="FFT-спектр остатка (лог-шкала)",
        height=380, margin=dict(l=40, r=20, t=40, b=20),
        xaxis=dict(showticklabels=False, title=""),
        yaxis=dict(showticklabels=False, title="", autorange="reversed"),
        template="plotly_white",
    )
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _fig_autocorr(visuals):
    ac_h = visuals.get("autocorr_h")
    ac_v = visuals.get("autocorr_v")
    if not ac_h or not ac_v:
        return ""
    lags = list(range(1, len(ac_h) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lags, y=ac_h, mode="lines+markers",
                             name="Горизонт.", line=dict(color="#4a7cff")))
    fig.add_trace(go.Scatter(x=lags, y=ac_v, mode="lines+markers",
                             name="Вертикаль", line=dict(color="#d93025")))
    fig.add_hline(y=0, line=dict(color="#999", width=1, dash="dot"))
    fig.update_layout(
        title="Автокорреляция остатка по лагам",
        xaxis_title="Лаг (пиксели)", yaxis_title="Корреляция",
        height=340, margin=dict(l=40, r=20, t=40, b=40),
        template="plotly_white",
    )
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _fig_patchmap(visuals):
    M = visuals.get("patch_std_map")
    if not M or not M[0]:
        return ""
    fig = go.Figure(go.Heatmap(z=M, colorscale="Hot", showscale=True,
                               colorbar=dict(title="std")))
    fig.update_layout(
        title="Карта шума по патчам 256×256 (std)",
        height=380, margin=dict(l=40, r=20, t=40, b=20),
        xaxis=dict(showticklabels=False),
        yaxis=dict(showticklabels=False, autorange="reversed"),
        template="plotly_white",
    )
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)

# ============== ФРАГМЕНТ ДЛЯ ВСТАВКИ В app.py ==============
def build_dashboard_fragment(metrics, visuals, ref_stats, verdict):
    """Только <div>-ы с таблицей и графиками (без <html>/<head>).
    Для вставки внутрь страницы Flask."""
    table   = _feature_table(metrics, ref_stats)
    fig_h   = _fig_hist(visuals)
    fig_fft = _fig_fft(visuals)
    fig_ac  = _fig_autocorr(visuals)
    fig_pm  = _fig_patchmap(visuals)
    return f"""
    <div class="panel" style="margin-top:16px">
      <h3 style="margin-top:0">Сравнение с эталоном</h3>
      {table}
    </div>
    <div class="grid">
      <div class="panel">{fig_h}</div>
      <div class="panel">{fig_fft}</div>
      <div class="panel">{fig_ac}</div>
      <div class="panel">{fig_pm}</div>
    </div>
    """


def build_dashboard_html(metrics, visuals, ref_stats, verdict, image_b64=None):
    table = _feature_table(metrics, ref_stats)
    fig_hist = _fig_hist(visuals, ref_stats)
    fig_fft  = _fig_fft(visuals)
    fig_ac   = _fig_autocorr(visuals)
    fig_pm   = _fig_patchmap(visuals)

    verdict_ru = "Реальное фото" if verdict == "real" else "Синтез ИИ"
    img_html = (
        f"<img class='photo' src='data:image/png;base64,{image_b64}'>"
        if image_b64 else ""
    )
    ref_version = ref_stats.get("version", "?")
    n_real  = ref_stats.get("real", {}).get("_n", "?")
    n_synth = ref_stats.get("synthetic", {}).get("_n", "?")
    max_side = ref_stats.get("max_side", "?")

    return f"""
<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>PRNU Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js" charset="utf-8"></script>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif;
          max-width: 1100px; margin: 20px auto; padding: 0 20px;
          background: #f5f6fa; color: #222; }}
  h1 {{ margin-bottom: 4px; }}
  .meta {{ color: #666; font-size: 13px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .panel {{ background: #fff; border-radius: 10px; padding: 16px;
            box-shadow: 0 1px 4px rgba(0,0,0,.06); }}
  .photo {{ max-width: 100%; border-radius: 6px; }}
  .verdict-real      {{ border: 8px solid #1e9d4a; border-radius: 12px; }}
  .verdict-synthetic {{ border: 8px solid #d93025; border-radius: 12px; }}
  .vlabel {{ font-size: 20px; font-weight: 700; margin: 8px 0; }}
  .vlabel.real      {{ color: #146b32; }}
  .vlabel.synthetic {{ color: #9c1c14; }}
  .feat-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .feat-table th {{ text-align: left; padding: 6px 8px; background: #eef;
                    font-weight: 600; }}
  .feat-table td {{ padding: 5px 8px; border-bottom: 1px solid #eee; }}
  .feat-table td.val {{ font-family: monospace; text-align: right; }}
  .feat-table td.zr, .feat-table td.zs {{ font-family: monospace;
                                          text-align: right; }}
  .z-ok   {{ color: #444; }}
  .z-warn {{ color: #b87300; background: #fff3cd; }}
  .z-bad  {{ color: #fff;    background: #d93025; }}
  .closer {{ text-transform: uppercase; font-size: 11px; color: #666; }}
  .row-real  td.closer {{ color: #146b32; font-weight: 700; }}
  .row-synth td.closer {{ color: #9c1c14; font-weight: 700; }}
  .agg {{ margin-top: 10px; padding: 10px; background: #f7f9ff;
          border-radius: 6px; font-size: 14px; }}
  .agg b.real      {{ color: #146b32; }}
  .agg b.synthetic {{ color: #9c1c14; }}
  .full {{ grid-column: 1 / -1; }}
</style>
</head><body>
  <h1>🔍 PRNU Dashboard</h1>
  <div class="meta">
    Reference {ref_version} · max_side={max_side} · real n={n_real} · synth n={n_synth}
  </div>

  <div class="grid">
    <div class="panel">
      {img_html}
      <div class="vlabel {verdict}">Вердикт: {verdict_ru}</div>
    </div>
    <div class="panel">
      <h3 style="margin-top:0">Сравнение с эталоном</h3>
      {table}
    </div>

    <div class="panel">{fig_hist}</div>
    <div class="panel">{fig_fft}</div>
    <div class="panel">{fig_ac}</div>
    <div class="panel">{fig_pm}</div>
  </div>
</body></html>
    """

# ============== CSS ДАШБОРДА (для переиспользования в app.py) ==============
DASHBOARD_CSS = """
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
.panel { background: #fff; border-radius: 10px; padding: 16px;
         box-shadow: 0 1px 4px rgba(0,0,0,.06); }
.feat-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.feat-table th { text-align: left; padding: 6px 8px; background: #eef;
                 font-weight: 600; }
.feat-table td { padding: 5px 8px; border-bottom: 1px solid #eee; }
.feat-table td.val { font-family: monospace; text-align: right; }
.feat-table td.zr, .feat-table td.zs { font-family: monospace;
                                        text-align: right; }
.z-ok   { color: #444; }
.z-warn { color: #b87300; background: #fff3cd; }
.z-bad  { color: #fff;    background: #d93025; }
.closer { text-transform: uppercase; font-size: 11px; color: #666; }
.row-real  td.closer { color: #146b32; font-weight: 700; }
.row-synth td.closer { color: #9c1c14; font-weight: 700; }
.agg { margin-top: 10px; padding: 10px; background: #f7f9ff;
       border-radius: 6px; font-size: 14px; }
.agg b.real      { color: #146b32; }
.agg b.synthetic { color: #9c1c14; }
"""
