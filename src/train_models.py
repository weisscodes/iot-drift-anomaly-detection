import urllib.request
import zipfile

import keras
import numpy as np
import pandas as pd
from keras import layers
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

keras.utils.set_random_seed(42)

URL = ("https://archive.ics.uci.edu/static/public/447/"
       "condition+monitoring+of+hydraulic+systems.zip")
urllib.request.urlretrieve(URL, "data/hydraulic.zip")
zipfile.ZipFile("data/hydraulic.zip").extractall("data/hydraulic")

SENSORS = ["PS1", "PS2", "PS3", "FS1", "EPS1"]

def load_sensor(name):
    data = pd.read_csv(f"data/hydraulic/{name}.txt", sep="\t", header=None).values
    # усереднення до одного значення за секунду
    return data.reshape(len(data), 60, -1).mean(axis=2)

profile = pd.read_csv("data/hydraulic/profile.txt", sep="\t", header=None,
                      names=["cooler", "valve", "pump", "accumulator", "stable_flag"])
stable = profile["stable_flag"] == 0

# перші 20 секунд циклу, коли перемикається клапан
X = np.stack([load_sensor(s)[stable, :20] for s in SENSORS], axis=2)
y = (profile.loc[stable, "valve"] <= 80).astype(int).values
temperature = load_sensor("TS1")[stable].mean(axis=1)

print("=== 1.1 ДАТАСЕТ UCI HYDRAULIC SYSTEMS ===")
print(f"Усього циклів: {len(profile)}")
print(f"Циклів у стабільному режимі: {len(y)}")
print(f"Розмірність X (цикли, секунди, сенсори): {X.shape}")
print(f"Нормальні цикли: {(y == 0).sum()}")
print(f"Аномальні цикли: {(y == 1).sum()}")

def scale(data, scaler):
    return scaler.transform(data.reshape(-1, len(SENSORS))).reshape(data.shape)

def isolation_forest(train, test):
    train, test = train.reshape(len(train), -1), test.reshape(len(test), -1)
    model = IsolationForest(random_state=42).fit(train)
    return -model.score_samples(train), -model.score_samples(test)

def lstm_autoencoder(train, test):
    steps, features = train.shape[1:]
    keras.backend.clear_session()
    model = keras.Sequential([
        layers.Input((steps, features)),
        layers.LSTM(32),
        layers.RepeatVector(steps),
        layers.LSTM(32, return_sequences=True),
        layers.TimeDistributed(layers.Dense(features))
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.005), loss="mse")
    early_stop = keras.callbacks.EarlyStopping(monitor="loss", patience=20,
                                               restore_best_weights=True)
    model.fit(train, train, epochs=100, batch_size=32, verbose=0,
              callbacks=[early_stop])
    train_error = ((model(train).numpy() - train) ** 2).mean(axis=(1, 2))
    test_error = ((model(test).numpy() - test) ** 2).mean(axis=(1, 2))
    return train_error, test_error

def predict_anomalies(train_score, test_score):
    # поріг: 95-й процентиль оцінок на нормальних навчальних циклах
    return (test_score > np.quantile(train_score, 0.95)).astype(int)

f1_baseline, f1_proposed, audit = [], [], []

print("=== 1.2 F1-SCORE НА 30 ХРОНОЛОГІЧНИХ РОЗБИТТЯХ ===")
splitter = TimeSeriesSplit(n_splits=30, test_size=40)
for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
    normal_idx = train_idx[y[train_idx] == 0]
    scaler = StandardScaler().fit(X[normal_idx].reshape(-1, len(SENSORS)))
    X_train, X_test = scale(X[normal_idx], scaler), scale(X[test_idx], scaler)
    y_test = y[test_idx]

    pred_if = predict_anomalies(*isolation_forest(X_train, X_test))
    train_error, test_error = lstm_autoencoder(X_train, X_test)
    pred_lstm = predict_anomalies(train_error, test_error)
    f1_baseline.append(f1_score(y_test, pred_if))
    f1_proposed.append(f1_score(y_test, pred_lstm))
    print(f"{fold:2d}: Isolation Forest = {f1_baseline[-1]:.4f}, "
          f"LSTM-Autoencoder = {f1_proposed[-1]:.4f}")

    # дрейф: відхилення температури масла від навчальних даних
    train_temp = temperature[normal_idx]
    drift = abs(temperature[test_idx] - train_temp.mean()) / train_temp.std()
    audit.append(pd.DataFrame({"Fold": fold, "True_Label": y_test,
                               "Predicted_Label": pred_lstm, "Predicted_IF": pred_if,
                               "Score": test_error / np.quantile(train_error, 0.95),
                               "Drift": drift}))

f1_baseline, f1_proposed = np.array(f1_baseline), np.array(f1_proposed)
audit_data = pd.concat(audit, ignore_index=True)

def describe_sample(sample):
    ci_low, ci_high = stats.t.interval(0.95, len(sample) - 1, loc=np.mean(sample),
                                       scale=stats.sem(sample))
    return {
        "Середнє": np.mean(sample),
        "Ст. відхилення": np.std(sample, ddof=1),
        "Медіана": np.median(sample),
        "IQR": stats.iqr(sample),
        "95% ДІ (нижня)": ci_low,
        "95% ДІ (верхня)": ci_high
    }

ALPHA = 0.05
df_metrics = pd.DataFrame({"Isolation Forest": f1_baseline,
                           "LSTM-Autoencoder": f1_proposed})

print("=== 1.3 ОПИСОВІ СТАТИСТИКИ F1-SCORE (N = 30) ===")
print(pd.DataFrame({name: describe_sample(df_metrics[name])
                    for name in df_metrics}).round(4).to_string())

print("\n=== 1.4 ПЕРЕВІРКА НА НОРМАЛЬНІСТЬ (Shapiro-Wilk Test) ===")
for name in df_metrics:
    w_stat, p_value = stats.shapiro(df_metrics[name])
    verdict = "нормальний" if p_value > ALPHA else "не нормальний"
    print(f"{name}: W = {w_stat:.4f}, p-value = {p_value:.4e}, розподіл {verdict}")

w_stat, p_value = stats.wilcoxon(f1_proposed, f1_baseline, alternative="greater")

diff = f1_proposed - f1_baseline
cohen_d = np.mean(diff) / np.std(diff, ddof=1)

print("=== 2.1 РЕЗУЛЬТАТИ ОЦІНКИ СТАТИСТИЧНОЇ ЗНАЧУЩОСТІ ===")
print(f"W-статистика:           {w_stat:.1f}")
print(f"p-значення (p-value):   {p_value:.4e}")
print(f"Середня різниця F1:     {np.mean(diff):.4f}")
print(f"Розмір ефекту Cohen's d: {cohen_d:.4f}")

if p_value < ALPHA:
    print(f"\n[ВИСНОВОК]: p-value < {ALPHA}, нульову гіпотезу H0 відхиляємо.")
    print("Перевага LSTM-Autoencoder є статистично значущою.")
else:
    print(f"\n[ВИСНОВОК]: p-value >= {ALPHA}, підстав для відхилення H0 немає.")

NEW, DRIFTED = "Нові датчики", "Датчики з дрейфом"
audit_data["Sensor_Type"] = np.where(
    audit_data["Drift"] <= audit_data["Drift"].median(), NEW, DRIFTED)

audit_data.to_csv("results/audit.csv", index=False)
print("\nРезультати збережено: results/audit.csv")
