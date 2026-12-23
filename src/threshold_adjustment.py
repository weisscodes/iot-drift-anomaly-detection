import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import f1_score, precision_score, recall_score

sns.set_theme(style="whitegrid")

NEW, DRIFTED = "Нові датчики", "Датчики з дрейфом"
THRESHOLDS = np.round(np.arange(1.00, 1.51, 0.01), 2)

audit_data = pd.read_csv("results/audit.csv")
is_drifted = audit_data["Sensor_Type"] == DRIFTED

def best_threshold(history):
    scores = [f1_score(history["True_Label"], history["Score"] > t) for t in THRESHOLDS]
    return THRESHOLDS[np.argmax(scores)]

# для кожного розбиття поріг підбирається лише за попередніми розбиттями
audit_data["Threshold"] = 1.0
for fold in audit_data.loc[is_drifted, "Fold"].unique():
    history = audit_data[is_drifted & (audit_data["Fold"] < fold)]
    if len(history) > 0:
        current = is_drifted & (audit_data["Fold"] == fold)
        audit_data.loc[current, "Threshold"] = best_threshold(history)

is_anomaly = audit_data["Score"] > audit_data["Threshold"]
audit_data["Adjusted_Label"] = is_anomaly.astype(int)

print("=== 1.1 ПОРОГИ ДЛЯ ДАТЧИКІВ ІЗ ДРЕЙФОМ ===")
for threshold, group in audit_data[is_drifted].groupby("Threshold"):
    print(f"{threshold:.2f}: розбиття", *group["Fold"].unique())

MODELS = {"Isolation Forest": "Predicted_IF",
          "LSTM-Autoencoder": "Predicted_Label",
          "LSTM-Autoencoder + поріг": "Adjusted_Label"}

summary, errors = {}, []
for model, column in MODELS.items():
    f1 = [f1_score(g["True_Label"], g[column]) for _, g in audit_data.groupby("Fold")]
    ci_low, ci_high = stats.t.interval(0.95, len(f1) - 1, loc=np.mean(f1),
                                       scale=stats.sem(f1))
    recall, rate = {}, {}
    for sensor_type, g in audit_data.groupby("Sensor_Type"):
        true, pred = g["True_Label"], g[column]
        recall[sensor_type], rate[sensor_type] = recall_score(true, pred), pred.mean()
        errors.append({"Модель": model, "Тип сенсора": sensor_type,
                       "Precision": precision_score(true, pred),
                       "Recall": recall[sensor_type],
                       "Хибні спрацювання": ((true == 0) & (pred == 1)).sum(),
                       "Пропущені аномалії": ((true == 1) & (pred == 0)).sum()})
    summary[model] = {"Середній F1": np.mean(f1), "ДІ (нижня)": ci_low,
                      "ДІ (верхня)": ci_high,
                      "Disparate Impact": rate[DRIFTED] / rate[NEW],
                      "|ΔRecall|": abs(recall[NEW] - recall[DRIFTED])}

errors = pd.DataFrame(errors)
print("=== 1.2 ПОРІВНЯННЯ МОДЕЛЕЙ (30 РОЗБИТТІВ) ===")
print(pd.DataFrame(summary).T.round(4).to_string())
print("\n=== 1.3 ПОМИЛКИ ЗА ПІДГРУПАМИ СЕНСОРІВ ===")
print(errors.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plot_data = errors[(errors["Тип сенсора"] == DRIFTED)
                   & (errors["Модель"] != "Isolation Forest")]
drifted = audit_data[is_drifted].replace({"True_Label": {0: "норма", 1: "аномалія"}})

sns.histplot(data=drifted, x="Score", hue="True_Label", log_scale=True, bins=40,
             palette="Set2", ax=axes[0])
axes[0].axvline(1.00, color="gray", linestyle="--")
axes[0].axvline(1.11, color="red", linestyle="--")
axes[0].get_legend().set_title("Цикл")
axes[0].set_title("Помилка реконструкції на датчиках із дрейфом")
axes[0].set_xlabel("Помилка відносно базового порога (сірий – 1,00, червоний – 1,11)")
axes[0].set_ylabel("Кількість циклів")

plot_data = plot_data.melt(id_vars="Модель", var_name="Помилка", value_name="Кількість",
                           value_vars=["Хибні спрацювання", "Пропущені аномалії"])
sns.barplot(data=plot_data, x="Помилка", y="Кількість", hue="Модель",
            palette=["gray", "red"], alpha=0.6, ax=axes[1])
for bars in axes[1].containers:
    axes[1].bar_label(bars)
axes[1].set_title("Помилки на датчиках із дрейфом до і після коригування")
axes[1].set_xlabel("")
axes[1].set_ylim(0, 65)

plt.tight_layout()
plt.savefig("results/fig_threshold.png", dpi=200)
