#!/usr/bin/env python3
"""
Генерирует графики для статьи (в папку images/).
Запускать из корня проекта, где лежат features_cache.csv и JSON-логи.
"""
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np

Path("images").mkdir(exist_ok=True)

# 1. Загружаем данные Fuji (из кэша)
df_fuji = pd.read_csv("features_cache.csv")
df_fuji = df_fuji[df_fuji["label"].isin(["real", "synthetic"])]

# 2. Загружаем данные Samsung (из логов сервиса)
samsung_rows = []
logs_dir = Path("data/logs")
if logs_dir.exists():
    for jf in logs_dir.glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            # берем только те, где юзер сказал "real", но ML ошибся (Samsung)
            if rec.get("user_label") == "real" and rec.get("ml_verdict") == "synthetic":
                f = rec["features"]
                f["label"] = "real_samsung"
                samsung_rows.append(f)

df_samsung = pd.DataFrame(samsung_rows)
if df_samsung.empty:
    print("Нет данных Samsung в логах! Сначала загрузите фото через сервис.")
    exit(1)

# Объединяем для графика
cols = ["ac_h_lag1", "ac_h_lag16", "fft_ring_high_frac", "std", "kurt"]
df_plot = pd.concat([
    df_fuji[df_fuji["label"] == "real"][cols].assign(Class="Real (Fuji)"),
    df_samsung[cols].assign(Class="Real (Samsung)"),
    df_fuji[df_fuji["label"] == "synthetic"][cols].assign(Class="Synthetic (SDXL)")
])

# 3. Строим график (Boxplot)
fig, axes = plt.subplots(1, len(cols), figsize=(18, 5))
for ax, col in zip(axes, cols):
    sns.boxplot(data=df_plot, x="Class", y=col, ax=ax, palette=["#4C72B0", "#C44E52", "#E69F00"])
    ax.set_title(col)
    ax.set_xlabel("")
    ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig("images/domain_shift.png", dpi=150)
print("Сохранено: images/domain_shift.png")

# 4. Строим Permutation Importance (упрощенно, если есть модель)
# Если у вас сохранен classifier_v1.pkl, можно раскомментировать:

import pickle
from sklearn.inspection import permutation_importance
from classifier import featurize_batch
with open("classifier_v1.pkl", "rb") as f: art = pickle.load(f)
X = featurize_batch(df_fuji, art["feature_order"], art["log_features"])
X = (X - np.array(art["scaler_mean"])) / np.array(art["scaler_scale"])
y = (df_fuji["label"] == "synthetic").astype(int).values
r = permutation_importance(art["model"], X, y, n_repeats=10, random_state=42)
imp = pd.DataFrame({"Feature": art["feature_order"], "Importance": r.importances_mean})
imp = imp.sort_values("Importance", ascending=False).head(15)
plt.figure(figsize=(8, 6))
sns.barplot(data=imp, x="Importance", y="Feature", color="#4C72B0")
plt.title("Permutation Importance (Fuji vs SDXL)")
plt.tight_layout()
plt.savefig("images/perm_importance.png", dpi=150)
print("Сохранено: images/perm_importance.png")
