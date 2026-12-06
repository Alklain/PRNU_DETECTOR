"""
Обёртка над image_analyzer для real/synthetic классификации.

Код выделения признаков (image_analyzer.analyze_image) НЕ МЕНЯЛСЯ.
Здесь только: featurize → scaler → обученная модель → порог.

Использование в веб-приложении:
    from classifier import load_classifier
    clf = load_classifier("classifier_v1.pkl")           # один раз при старте
    res = clf.predict_image("photo.jpg")                 # N вызовов
    res = clf.predict_image("photo.jpg", return_visuals=True)

Структура res:
    {
      "label":         "real" | "synthetic",
      "prob_synthetic": 0.87,
      "prob_real":      0.13,
      "confidence":     0.74,     # 2*|p-0.5|
      "threshold":      0.50,
      "version":        "v1",
      "top_features":   [{"name": ..., "z": ...}, ...],  # диагностика
      "metrics":        {...},    # сырые фичи (как раньше)
      "visuals":        {...},    # только при return_visuals=True
    }
"""

import pickle
import numpy as np

from image_analyzer import analyze_image


# ============ Спецификация признаков ============
# Эти колонки вычисляются analyze_image(), но в модель не идут.
DROP_FEATURES = {
    # метаданные / bookkeeping
    "file", "label", "format", "iso", "datetime",
    "camera_make", "camera_model",
    "orig_h", "orig_w", "image_h", "image_w",
    "crop_y0", "crop_x0", "below_1024",
    "n_valid", "n_pixels", "n_patches", "log_n_patches",
    # константы / near-constants остатка
    "mean",
    # тренировочные / группировка
    "generator_id", "group_id",
    # служебные из error-веток
    "err_dist", "no_noise", "error",
}

# Тяжёлые правые хвосты — log1p перед моделью.
# ВАЖНО: этот список должен совпадать в train и inference
# (поэтому он здесь, а не в train_classifier.py).
LOG_POSITIVE_FEATURES = [
    "std", "std_robust", "m6",
    "patch_std_mean", "patch_std_std", "patch_std_cv",
    "w1_H_std", "w1_V_std", "w1_D_std",
    "w2_H_std", "w2_V_std", "w2_D_std",
    "w3_H_std", "w3_V_std", "w3_D_std",
    "w1_H_kurt", "w1_V_kurt", "w1_D_kurt",
    "w2_H_kurt", "w2_V_kurt", "w2_D_kurt",
    "w3_H_kurt", "w3_V_kurt", "w3_D_kurt",
]


# ============ Преобразования (общие для train/inference) ============

def _log1p_safe(arr):
    """log1p только для finite & >=0, остальное — как есть."""
    arr = np.asarray(arr, dtype=float)
    mask = np.isfinite(arr) & (arr >= 0)
    out = arr.copy()
    out[mask] = np.log1p(arr[mask])
    return out


def featurize_one(metrics, feature_order, log_features):
    """1D np.array признаков из dict (вывод analyze_image)."""
    log_set = log_features if isinstance(log_features, (set, frozenset)) \
              else set(log_features)
    vec = np.empty(len(feature_order), dtype=float)
    for i, name in enumerate(feature_order):
        v = metrics.get(name, np.nan)
        try:
            vec[i] = float(v)
        except (TypeError, ValueError):
            vec[i] = np.nan
        if name in log_set:
            vec[i] = _log1p_safe(np.array([vec[i]]))[0]
    return vec


def featurize_batch(df, feature_order, log_features):
    """(N, F) np.array из DataFrame (для тренировки)."""
    X = np.empty((len(df), len(feature_order)), dtype=float)
    for j, name in enumerate(feature_order):
        if name in df.columns:
            X[:, j] = pd_to_numeric(df[name])
        else:
            X[:, j] = np.nan
    log_set = set(log_features)
    for j, name in enumerate(feature_order):
        if name in log_set:
            X[:, j] = _log1p_safe(X[:, j])
    return X


def pd_to_numeric(series):
    """Мягкая конвертация Series в float без падений."""
    import pandas as pd
    return pd.to_numeric(series, errors="coerce").values


def resolve_features(df, use_valid_ratio=True):
    """Колонки-признаки, вычисляемые из df (CSV)."""
    import pandas as pd
    cols = [c for c in df.columns
            if c not in DROP_FEATURES
            and pd.api.types.is_numeric_dtype(df[c])]
    if not use_valid_ratio and "valid_ratio" in cols:
        cols.remove("valid_ratio")
    return cols


# ============ Классификатор ============

class Classifier:
    def __init__(self, artifact):
        self.artifact = artifact
        self.feature_order = list(artifact["feature_order"])
        self.log_features = set(artifact["log_features"])
        self.scaler_mean = np.asarray(artifact["scaler_mean"], dtype=float)
        self.scaler_scale = np.asarray(artifact["scaler_scale"], dtype=float)
        self.nan_fill = np.asarray(artifact["nan_fill"], dtype=float)
        self.model = artifact["model"]
        self.threshold = float(artifact["threshold"])
        self.version = artifact.get("version", "unknown")

    def _prep(self, X):
        X = np.where(np.isfinite(X), X, self.nan_fill)
        return (X - self.scaler_mean) / self.scaler_scale

    def predict_metrics(self, metrics):
        if "error" in metrics:
            return {"error": metrics["error"], "label": None,
                    "prob_synthetic": None, "version": self.version}

        x = featurize_one(metrics, self.feature_order, self.log_features)
        x_std = self._prep(x.reshape(1, -1))[0]
        proba = float(self.model.predict_proba(x_std.reshape(1, -1))[0, 1])

        label = "synthetic" if proba >= self.threshold else "real"
        top_idx = np.argsort(-np.abs(x_std))[:10]
        top_features = [
            {"name": self.feature_order[i], "z": float(x_std[i])}
            for i in top_idx
        ]
        return {
            "label":          label,
            "prob_synthetic": proba,
            "prob_real":      1.0 - proba,
            "confidence":     abs(proba - 0.5) * 2.0,
            "threshold":      self.threshold,
            "version":        self.version,
            "top_features":   top_features,
            "metrics":        metrics,
        }

    def predict_image(self, path, params=None, return_visuals=False):
        out = analyze_image(path, params=params, return_visuals=return_visuals)
        if return_visuals:
            res = self.predict_metrics(out["metrics"])
            res["visuals"] = out.get("visuals")
            return res
        return self.predict_metrics(out)


def load_classifier(path="classifier_v1.pkl"):
    with open(path, "rb") as f:
        artifact = pickle.load(f)
    return Classifier(artifact)


def predict_image(path, artifact_path="classifier_v1.pkl",
                  params=None, return_visuals=False):
    """Удобная обёртка. В веб-приложении — КЭШИРУЙТЕ Classifier."""
    return load_classifier(artifact_path).predict_image(
        path, params=params, return_visuals=return_visuals
    )