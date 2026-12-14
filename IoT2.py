from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "Cleaned_Labeled_IoT.csv"

NAMES = {"P01": "Ayesha", "P02": "Bilal", "P03": "Hiba", "P04": "Yvone", "P05": "Sidrah", "P06": "Zyle"}
SENSORS = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z",
           "LinearAccel_X", "LinearAccel_Y", "LinearAccel_Z"]
MAGNITUDES = {"Accel_Mag": SENSORS[0:3], "Gyro_Mag": SENSORS[3:6], "LinearAccel_Mag": SENSORS[6:9]}
CHANNELS = SENSORS + list(MAGNITUDES)
CLASSES = ["Walking", "Sitting", "Standing", "Walking Upstairs", "Walking Downstairs"]
WINDOW = 100
SEED = 42
EPOCHS = 30


def load_windows(path):
    df = pd.read_csv(path)
    df[SENSORS] = df[SENSORS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=SENSORS + ["Activity", "Participant_ID", "Recording_ID", "Time_s"]).copy()
    for name, cols in MAGNITUDES.items():
        df[name] = np.sqrt((df[cols] ** 2).sum(axis=1))

    W, y, groups = [], [], []
    for (pid, _), rec in df.groupby(["Participant_ID", "Recording_ID"]):
        data = rec.sort_values("Time_s")[CHANNELS].to_numpy(dtype=np.float32)
        n = len(data) // WINDOW
        if n == 0:
            continue
        W.append(data[:n * WINDOW].reshape(n, WINDOW, len(CHANNELS)))
        y += [CLASSES.index(rec["Activity"].iloc[0])] * n
        groups += [str(pid)] * n
    return np.concatenate(W), np.array(y), np.array(groups)


def features(W):
    return np.stack([W.mean(1), W.std(1), W.min(1), W.max(1)], axis=-1).reshape(len(W), -1).astype(float)


class CNN(nn.Module):
    def __init__(self, n_in=len(CHANNELS), n_out=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_in, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(128, n_out))

    def forward(self, x):
        return self.net(x.transpose(1, 2))


class LSTM(nn.Module):
    def __init__(self, n_in=len(CHANNELS), n_out=len(CLASSES)):
        super().__init__()
        self.lstm = nn.LSTM(n_in, 64, num_layers=2, batch_first=True, dropout=0.3)
        self.out = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, n_out))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])


def train_deep(model_cls, Xtr, ytr, Xte):
    torch.manual_seed(SEED)
    mu = Xtr.reshape(-1, Xtr.shape[2]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-6
    Xtr = torch.tensor((Xtr - mu) / sd)
    Xte = torch.tensor((Xte - mu) / sd)
    ytr = torch.tensor(ytr)

    model = model_cls()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xtr), generator=gen).split(64):
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        return model(Xte).argmax(1).numpy()


def train_rf(Wtr, ytr, Wte):
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
    return rf.fit(features(Wtr), ytr).predict(features(Wte))


def main():
    W, y, groups = load_windows(DATA_PATH)
    models = ["Random Forest", "CNN", "LSTM"]
    results = {m: {} for m in models}
    pooled = {m: ([], []) for m in models}

    for pid in sorted(np.unique(groups)):
        test = groups == pid
        Wtr, ytr, Wte, yte = W[~test], y[~test], W[test], y[test]
        preds = {"Random Forest": train_rf(Wtr, ytr, Wte),
                 "CNN": train_deep(CNN, Wtr, ytr, Wte),
                 "LSTM": train_deep(LSTM, Wtr, ytr, Wte)}
        for m in models:
            results[m][NAMES[pid]] = accuracy_score(yte, preds[m])
            pooled[m][0].extend(yte)
            pooled[m][1].extend(preds[m])
            print(f"{NAMES[pid]:7s} {m:14s} {results[m][NAMES[pid]]:.2%}")

    table = pd.DataFrame(results) * 100
    print("\nAccuracy per member (%):")
    print(table.round(2))
    print("\nAverage accuracy (%):")
    print(table.mean().round(2))
    table.to_csv(HERE / "DL_results.csv")

    table.plot(kind="bar", figsize=(10, 5.5), color=["#6C5FB5", "#2DD4BF", "#FBBF24"])
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)
    plt.title("Random Forest vs CNN vs LSTM")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(HERE / "model_comparison.png", dpi=300)
    plt.close()

    for m, (true, pred) in pooled.items():
        ConfusionMatrixDisplay.from_predictions([CLASSES[i] for i in true], [CLASSES[i] for i in pred],
                                                labels=CLASSES, cmap="Blues", xticks_rotation=45)
        plt.title(f"{m} - all 6 members")
        plt.tight_layout()
        plt.savefig(HERE / f"confusion_matrix_{m.split()[0]}.png", dpi=300)
        plt.close()


if __name__ == "__main__":
    main()