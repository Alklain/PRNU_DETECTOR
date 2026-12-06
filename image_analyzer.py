"""
PRNU-style feature extraction для real/synthetic и анализа сенсоров.

Пайплайн:
    load_image        → RGB float, EXIF-rotated, БЕЗ ресайза
    center_crop       → (опционально) центр-кроп до max_side
    get_prnu_channel  → зелёный канал
    make_mask         → исключаем пиксели <5 и >250
    extract_residual  → channel − Mihcak-wavelet-denoised
    features:
        distribution  — std, skew, kurt, m5, m6, entropy, sym_err, peak,
                        std_robust, std_ratio, tail ratios
        fft           — ring FRACTIONS (size-invariant), peak ratios @0.25/0.5,
                        flatness
        autocorr      — лаги 1..32 H и V
        patches       — mean/std/skew/kurt + CV (однородность шума)
        wavelet       — std и kurt по суббендам
        metadata      — EXIF: make/model/iso/datetime (если есть)

Все фичи size-invariant: моменты, нормализованные доли, mean/std по патчам.
"""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.stats import skew, kurtosis
import pywt

PRNU_CHANNEL = 1            # G
SAT_LO, SAT_HI = 5.0, 250.0

DEFAULT_ANALYZE_PARAMS = {
    "max_side":       None,      # None = без кропа; int = центр-кроп до N×N
    "patch_size":     256,
    "patch_stride":   128,
    "wavelet":        "db8",     # для Mihcak
    "wavelet_feat":   "db4",     # для wavelet features
}


# ------------------------------ загрузка ------------------------------
def load_image(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, dtype=np.float64)
        if arr.max() > 255:
            arr = arr / 256.0
        return np.stack([arr, arr, arr], axis=-1)
    return np.asarray(im.convert("RGB"), dtype=np.float64)


def center_crop(rgb, max_side):
    h, w = rgb.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return rgb, (0, 0, h, w)
    ch, cw = min(h, max_side), min(w, max_side)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return rgb[y0:y0 + ch, x0:x0 + cw], (y0, x0, ch, cw)


def get_prnu_channel(rgb):
    return rgb[:, :, PRNU_CHANNEL]


def make_mask(channel):
    return (channel > SAT_LO) & (channel < SAT_HI)


# ------------------------------ денозер ------------------------------
def mihcak_denoise(channel, wavelet="db8", window=7):
    h, w = channel.shape
    levels = max(1, min(4, int(np.log2(min(h, w))) - 2))
    coeffs = pywt.wavedec2(channel, wavelet=wavelet, level=levels)
    sigma_n = np.median(np.abs(coeffs[-1][0])) / 0.6745
    sigma_n = max(sigma_n, 1e-6)
    new_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        new_detail = []
        for band in detail:
            mean    = ndimage.uniform_filter(band, size=window)
            mean_sq = ndimage.uniform_filter(band * band, size=window)
            var_loc = np.maximum(mean_sq - mean * mean, 0.0)
            sig_cln = np.sqrt(np.maximum(var_loc - sigma_n * sigma_n, 0.0))
            thresh  = (sigma_n * sigma_n) / np.maximum(sig_cln, 1e-8)
            new_detail.append(np.sign(band) * np.maximum(np.abs(band) - thresh, 0.0))
        new_coeffs.append(tuple(new_detail))
    return pywt.waverec2(new_coeffs, wavelet=wavelet)


def extract_residual(channel, mask, wavelet="db8"):
    denoised = mihcak_denoise(channel, wavelet=wavelet)
    h = min(channel.shape[0], denoised.shape[0])
    w = min(channel.shape[1], denoised.shape[1])
    return channel[:h, :w] - denoised[:h, :w], mask[:h, :w]


# ------------------------------ признаки ------------------------------
def distribution_features(residual, mask):
    flat = residual[mask]
    n = flat.size
    if n < 1000:
        return {"err_dist": "few_pixels", "n_pixels": int(n)}

    mu  = float(flat.mean())
    std = float(flat.std())
    out = {"n_pixels": int(n), "mean": mu, "std": std}
    if std < 1e-4:
        out["no_noise"] = 1
        return out

    norm = (flat - mu) / std
    out["skew"] = float(skew(norm))
    out["kurt"] = float(kurtosis(norm))
    out["m5"]   = float(np.mean(norm ** 5))
    out["m6"]   = float(np.mean(norm ** 6))

    mad = np.median(np.abs(flat - np.median(flat)))
    out["std_robust"] = float(mad * 1.4826)
    out["std_ratio"]  = float(std / (out["std_robust"] + 1e-10))

    absn = np.abs(norm)
    q50  = np.percentile(absn, 50)
    q99  = np.percentile(absn, 99)
    q999 = np.percentile(absn, 99.9)
    out["tail_q99_q50"]  = float(q99  / (q50 + 1e-10))
    out["tail_q999_q50"] = float(q999 / (q50 + 1e-10))

    hist, _ = np.histogram(norm, bins=128, range=(-6, 6))
    p = hist.astype(np.float64)
    s = p.sum()
    if s > 0:
        p /= s
        pnz = p[p > 0]
        out["entropy"] = float(-np.sum(pnz * np.log2(pnz)))
        out["sym_err"] = float(np.mean(np.abs(p - p[::-1])))
        out["peak"]    = float(p.max())
    return out


def fft_features(residual, mask):
    r = residual * mask
    F = np.abs(np.fft.fftshift(np.fft.fft2(r)))
    h, w = F.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    rad = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = max(min(cy, cx), 1)
    total = F.sum() + 1e-10
    out = {}

    # доли энергии по кольцам — size-invariant
    for name, lo, hi in [("low", 0.0, 0.1), ("mid", 0.1, 0.4),
                         ("high", 0.4, 0.9), ("vhigh", 0.9, 1.01)]:
        sel = (rad >= lo * rmax) & (rad < hi * rmax)
        out[f"fft_ring_{name}_frac"] = float(F[sel].sum() / total) if sel.any() else 0.0

    # пики 0.25 / 0.5 — артефакты апскейлеров и JPEG-блочность
    for tag, freq in [("025", 0.25), ("05", 0.5)]:
        d = freq * rmax
        sel_p = np.abs(rad - d) <= 1.5
        sel_b = (rad >= d * 0.8) & (rad <= d * 1.2) & ~sel_p
        pv = float(F[sel_p].mean()) if sel_p.any() else 0.0
        bv = float(F[sel_b].mean()) if sel_b.any() else 1e-10
        out[f"fft_peak_{tag}_ratio"] = pv / (bv + 1e-10)

    # спектральная плоскость (Wiener entropy)
    Fpos = F[F > 0]
    if Fpos.size > 0:
        out["fft_flatness"] = float(np.exp(np.mean(np.log(Fpos))) / (np.mean(Fpos) + 1e-10))
    return out


def autocorr_features(residual, mask):
    r = (residual * mask).astype(np.float64)
    sd = r.std()
    if sd < 1e-8:
        return {}
    r = (r - r.mean()) / sd
    out = {}
    for lag in (1, 2, 4, 8, 16, 32):
        if r.shape[0] > lag:
            out[f"ac_h_lag{lag}"] = float((r[:-lag, :] * r[lag:, :]).mean())
        if r.shape[1] > lag:
            out[f"ac_v_lag{lag}"] = float((r[:, :-lag] * r[:, lag:]).mean())
    return out


def patch_features(residual, mask, size=256, stride=128):
    h, w = residual.shape
    if h < size or w < size:
        return {"n_patches": 0, "log_n_patches": 0.0}
    stds, sks, kus = [], [], []
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            pm = mask[y:y + size, x:x + size]
            pr = residual[y:y + size, x:x + size][pm]
            if pr.size < 1000:
                continue
            s = float(pr.std())
            if s < 1e-4:
                continue
            nrm = (pr - pr.mean()) / s
            stds.append(s)
            sks.append(float(skew(nrm)))
            kus.append(float(kurtosis(nrm)))
    if not stds:
        return {"n_patches": 0, "log_n_patches": 0.0}
    mean_std = float(np.mean(stds))
    return {
        "n_patches":       len(stds),
        "log_n_patches":   float(np.log1p(len(stds))),
        "patch_std_mean":  mean_std,
        "patch_std_std":   float(np.std(stds)),
        "patch_std_cv":    float(np.std(stds) / (mean_std + 1e-10)),  # <- ключ
        "patch_skew_mean": float(np.mean(sks)),
        "patch_skew_std":  float(np.std(sks)),
        "patch_kurt_mean": float(np.mean(kus)),
        "patch_kurt_std":  float(np.std(kus)),
    }


def wavelet_features(residual, mask, wavelet="db4"):
    r = residual * mask
    h, w = r.shape
    levels = max(1, min(3, int(np.log2(min(h, w))) - 2))
    coeffs = pywt.wavedec2(r, wavelet=wavelet, level=levels)
    out = {}
    for i, detail in enumerate(coeffs[1:], start=1):
        for name, band in zip(("H", "V", "D"), detail):
            b = band.flatten()
            sd = float(b.std())
            out[f"w{i}_{name}_std"] = sd
            if sd > 1e-8:
                out[f"w{i}_{name}_kurt"] = float(kurtosis(b / sd))
    return out


# ------------------------------ метаданные ------------------------------
def extract_metadata(path):
    meta = {"camera_make": "", "camera_model": "", "iso": None, "datetime": ""}
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return meta
            meta["camera_make"]  = str(exif.get(0x010F) or "").strip()
            meta["camera_model"] = str(exif.get(0x0110) or "").strip()
            iso = exif.get(0x8827)
            if iso:
                meta["iso"] = int(iso)
            meta["datetime"] = str(exif.get(0x9003) or exif.get(0x0132) or "").strip()
    except Exception:
        pass
    return meta

# ============== ВИЗУАЛЫ ДЛЯ ДАШБОРДА ==============
def compute_visuals(residual, mask, patch_size=256, patch_stride=128, target_side=256):
    """Готовит данные для дашборда: гистограмма, FFT-спектр, автокорреляция,
    patch-карта. Всё даунсэмплится до ~256×256 для веба."""
    h, w = residual.shape
    flat = residual[mask]
    if flat.size < 100:
        return {"error": "few_pixels"}

    mu, sd = float(flat.mean()), float(flat.std())
    norm = (flat - mu) / max(sd, 1e-8)
    hist, edges = np.histogram(norm, bins=128, range=(-6, 6))
    hist = hist.astype(np.float64) / hist.sum()
    centers = ((edges[:-1] + edges[1:]) / 2).tolist()

    # FFT-спектр (лог, даунсэмпл stride-ом)
    F = np.abs(np.fft.fftshift(np.fft.fft2(residual * mask)))
    Flog = np.log1p(F)
    step = max(1, h // target_side, w // target_side)
    Fs = Flog[::step, ::step][:target_side, :target_side]

    # Автокорреляция по лагам 1..32
    r = (residual * mask).astype(np.float64)
    sd_r = r.std()
    if sd_r > 1e-8:
        r = (r - r.mean()) / sd_r
        ac_h, ac_v = [], []
        for lag in range(1, 33):
            ac_h.append(float((r[:-lag, :] * r[lag:, :]).mean()) if r.shape[0] > lag else 0.0)
            ac_v.append(float((r[:, :-lag] * r[:, lag:]).mean()) if r.shape[1] > lag else 0.0)
    else:
        ac_h = ac_v = [0.0] * 32

    # Карта std по патчам (spatial noise map)
    patch_std_map = []
    if h >= patch_size and w >= patch_size:
        for y in range(0, h - patch_size + 1, patch_stride):
            row = []
            for x in range(0, w - patch_size + 1, patch_stride):
                pm = mask[y:y + patch_size, x:x + patch_size]
                pr = residual[y:y + patch_size, x:x + patch_size][pm]
                row.append(float(pr.std()) if pr.size > 100 else 0.0)
            patch_std_map.append(row)

    # Residual preview (для «карта шума»)
    res_prev = residual[::step, ::step].tolist()
    mask_prev = mask[::step, ::step].astype(int).tolist()

    return {
        "hist":          {"centers": centers, "values": hist.tolist()},
        "fft_log":       Fs.tolist(),
        "autocorr_h":    ac_h,
        "autocorr_v":    ac_v,
        "patch_std_map": patch_std_map,
        "residual_preview": res_prev,
        "mask_preview":     mask_prev,
        "preview_step":     int(step),
    }


# ============== ОРКЕСТРАТОР (замена) ==============
def analyze_image(path, params=None, return_visuals=False):
    p = {**DEFAULT_ANALYZE_PARAMS, **(params or {})}
    try:
        with Image.open(path) as im:
            fmt = (im.format or "").upper()
            orig_w, orig_h = im.size
        rgb = load_image(path)
    except Exception as e:
        return {"error": f"load: {e}"}

    rgb, (y0, x0, ch, cw) = center_crop(rgb, p["max_side"])
    channel = get_prnu_channel(rgb)
    mask = make_mask(channel)
    n_valid = int(mask.sum())
    if n_valid < 5000:
        err = {
            "error": f"few_valid_pixels ({n_valid})",
            "n_valid": n_valid,
            "image_h": int(rgb.shape[0]),
            "image_w": int(rgb.shape[1]),
            "below_1024": bool(rgb.shape[0] < 1024 or rgb.shape[1] < 1024),
        }
        return err

    residual, mask = extract_residual(channel, mask, p["wavelet"])

    feats = {
        "image_h":    int(rgb.shape[0]),
        "image_w":    int(rgb.shape[1]),
        "orig_h":     int(orig_h),
        "orig_w":     int(orig_w),
        "crop_y0":    int(y0),
        "crop_x0":    int(x0),
        "format":     fmt,
        "n_valid":    n_valid,
        "valid_ratio": float(n_valid / (rgb.shape[0] * rgb.shape[1])),
        "below_1024": bool(rgb.shape[0] < 1024 or rgb.shape[1] < 1024),
    }
    feats.update(distribution_features(residual, mask))
    feats.update(fft_features(residual, mask))
    feats.update(autocorr_features(residual, mask))
    feats.update(patch_features(residual, mask, p["patch_size"], p["patch_stride"]))
    feats.update(wavelet_features(residual, mask, p["wavelet_feat"]))
    feats.update(extract_metadata(path))

    if not return_visuals:
        return feats

    visuals = compute_visuals(residual, mask,
                              patch_size=p["patch_size"],
                              patch_stride=p["patch_stride"])
    return {"metrics": feats, "visuals": visuals}