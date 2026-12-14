from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

# STEP 1: SETTINGS

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "Cleaned_Labeled_IoT.csv"

# Participant codes and member names
NAMES = {"P01": "Ayesha", "P02": "Bilal", "P03": "Hiba", "P04": "Yvone", "P05": "Sidrah", "P06": "Zyle"}

SENSORS = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z",
           "LinearAccel_X", "LinearAccel_Y", "LinearAccel_Z"]

# Overall size of each sensor (same value however the phone is held)
MAGNITUDES = {"Accel_Mag": SENSORS[0:3], "Gyro_Mag": SENSORS[3:6], "LinearAccel_Mag": SENSORS[6:9]}

CHANNELS = SENSORS + list(MAGNITUDES)  # 9 axes + 3 magnitudes = 12 channels
CLASSES = ["Walking", "Sitting", "Standing", "Walking Upstairs", "Walking Downstairs"]

WINDOW = 100  # About 2 seconds at 50 Hz
SEED = 42     # Same seed every run so results can be repeated
EPOCHS = 30   # How many times CNN and LSTM go through the training data

torch.set_num_threads(max(1, torch.get_num_threads()))


# STEP 2: LOAD DATA AND CUT INTO WINDOWS


def load_windows(path):
    df = pd.read_csv(path)

    # Clean sensor values and remove broken rows
    df[SENSORS] = df[SENSORS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=SENSORS + ["Activity", "Participant_ID", "Recording_ID", "Time_s"]).copy()

    # Add the 3 magnitude channels
    for name, cols in MAGNITUDES.items():
        df[name] = np.sqrt((df[cols] ** 2).sum(axis=1))

    W, y, groups = [], [], []

    # Cut each recording into 100-sample windows (no overlap)
    for (pid, _), rec in df.groupby(["Participant_ID", "Recording_ID"]):
        data = rec.sort_values("Time_s")[CHANNELS].to_numpy(dtype=np.float32)
        n = len(data) // WINDOW
        if n == 0:
            continue
        W.append(data[:n * WINDOW].reshape(n, WINDOW, len(CHANNELS)))
        y += [CLASSES.index(rec["Activity"].iloc[0])] * n
        groups += [str(pid)] * n

    W = np.concatenate(W)
    print(f"Windows: {len(W):,} of {WINDOW} samples x {len(CHANNELS)} channels")
    return W, np.array(y), np.array(groups)


# STEP 3: FEATURES FOR RANDOM FOREST

def features(W):
    # Mean, std, min and max of each channel = 48 features
    # Same order as private_random_forest.py so the RF results match
    return np.stack([W.mean(1), W.std(1), W.min(1), W.max(1)], axis=-1).reshape(len(W), -1).astype(float)


# STEP 4: CNN MODEL

# The CNN slides small filters along the raw signal to find short patterns (like a footstep)
class CNN(nn.Module):
    def __init__(self, n_in=len(CHANNELS), n_out=len(CLASSES)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_in, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(128, n_out))

    def forward(self, x):
        # Conv1d needs (batch, channels, time), so swap the last two dimensions
        return self.net(x.transpose(1, 2))


# STEP 5: LSTM MODEL

# The LSTM reads the signal step by step and remembers what came before
class LSTM(nn.Module):
    def __init__(self, n_in=len(CHANNELS), n_out=len(CLASSES)):
        super().__init__()
        self.lstm = nn.LSTM(n_in, 64, num_layers=2, batch_first=True, dropout=0.3)
        self.out = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, n_out))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])  # Use the output from the last time step


# STEP 6: TRAIN AND TEST CNN / LSTM

def train_predict_dl(model_cls, Xtr, ytr, Xte):
    torch.manual_seed(SEED)

    # Scale the data using the training people only
    mu = Xtr.reshape(-1, Xtr.shape[2]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[2]).std(0) + 1e-6
    Xtr = torch.tensor((Xtr - mu) / sd)
    Xte = torch.tensor((Xte - mu) / sd)
    ytr = torch.tensor(ytr)

    model = model_cls()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(SEED)

    # Train in shuffled batches of 64 windows
    for _ in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(Xtr), generator=gen).split(64):
            opt.zero_grad()
            loss_fn(model(Xtr[idx]), ytr[idx]).backward()
            opt.step()

    # Predict the activity for each test window
    model.eval()
    with torch.no_grad():
        return model(Xte).argmax(1).numpy()


# STEP 7: TRAIN AND TEST RANDOM FOREST

def train_predict_rf(Wtr, ytr, Wte):
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced",
                                random_state=SEED, n_jobs=-1)
    return rf.fit(features(Wtr), ytr).predict(features(Wte))


def main():
    W, y, groups = load_windows(DATA_PATH)

    models = {"Random Forest": lambda a, b, c: train_predict_rf(a, b, c),
              "CNN": lambda a, b, c: train_predict_dl(CNN, a, b, c),
              "LSTM (RNN)": lambda a, b, c: train_predict_dl(LSTM, a, b, c)}

    
    # STEP 8: LEAVE-ONE-PERSON-OUT TESTING

    # Train on 5 members, test on the 6th, repeat for all 6
    rows = []
    pooled = {m: ([], []) for m in models}
    for pid in sorted(np.unique(groups)):
        test = groups == pid
        for name, fit in models.items():
            pred = fit(W[~test], y[~test], W[test])
            pooled[name][0].extend(y[test]); pooled[name][1].extend(pred)
            rows.append({"Member": NAMES.get(pid, pid), "Model": name,
                         "Accuracy": accuracy_score(y[test], pred),
                         "Macro_F1": f1_score(y[test], pred, average="macro")})
            print(f"{NAMES.get(pid, pid):7s} {name:14s} {rows[-1]['Accuracy']:.2%}", flush=True)

    
    # STEP 9: SAVE AND PRINT RESULTS
    
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "DL_results_per_member.csv", index=False)

    table = res.pivot(index="Member", columns="Model", values="Accuracy")[list(models)]
    table = table.reindex([NAMES[p] for p in sorted(NAMES)])

    summary = res.groupby("Model").agg(Mean_accuracy=("Accuracy", "mean"),
                                       SD=("Accuracy", "std"),
                                       Mean_macro_F1=("Macro_F1", "mean")).reindex(list(models))
    summary.to_csv(HERE / "DL_summary.csv")

    print("\n=== Accuracy per member (each tested on a model trained on the other 5) ===")
    print((table * 100).round(2).to_string())
    print("\n=== Average over all 6 members ===")
    print(summary.to_string(float_format="{:.3f}".format))

    # STEP 10: COMPARISON CHART

    ax = (table * 100).plot(kind="bar", figsize=(10, 5.5), color=["#6C5FB5", "#2DD4BF", "#FBBF24"])
    ax.set_ylabel("Accuracy (%)"); ax.set_xlabel(""); ax.set_ylim(0, 100)
    ax.set_title("Random Forest vs CNN vs LSTM - each member tested once")
    ax.axhline(20, color="grey", linestyle="--", linewidth=1, label="Chance (20%)")  # 5 classes = 20% by guessing
    ax.legend(); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(HERE / "model_comparison.png", dpi=300); plt.close()

    # STEP 11: CONFUSION MATRICES

    # One matrix per model, with all 6 members combined
    for name, (t, p) in pooled.items():
        ConfusionMatrixDisplay.from_predictions([CLASSES[i] for i in t], [CLASSES[i] for i in p],
                                                labels=CLASSES, cmap="Blues", xticks_rotation=45)
        plt.title(f"{name} - all 6 members")
        plt.tight_layout()
        plt.savefig(HERE / f"confusion_matrix_{name.split()[0]}.png", dpi=300)
        plt.close()

    print("\nSaved DL_results_per_member.csv, DL_summary.csv, model_comparison.png and 3 confusion matrices")


if __name__ == "__main__":
    main()
    