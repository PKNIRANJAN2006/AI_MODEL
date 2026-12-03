import json
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import shap

BASE_DIR = Path(__file__).resolve().parent
SPLITS_DIR = BASE_DIR / "data" / "splits"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CENTRAL_MODEL_PATH = OUT_DIR / "central_model.pt"
RESULT_FILE = OUT_DIR / "test_central_result.json"

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TabularDPNet(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def clean_and_engineer_df(raw_df: pd.DataFrame):
    df = raw_df.drop(columns=["id", "age"], errors="ignore").copy()
    df["age_years"] = raw_df["age"] / 365.25
    df["bmi"] = df["weight"] / ((df["height"] / 100.0) ** 2)
    df = df[
        (df["height"].between(100, 230))
        & (df["weight"].between(30, 250))
        & (df["ap_hi"].between(70, 250))
        & (df["ap_lo"].between(40, 160))
        & (df["ap_hi"] >= df["ap_lo"])
    ].reset_index(drop=True)

    feature_cols = [c for c in df.columns if c != "cardio"]
    X = df[feature_cols].fillna(0).values.astype(np.float32)
    y = df["cardio"].values.astype(np.float32) if "cardio" in df.columns else None
    return X, y, feature_cols


def compute_fedavg_state(model_paths: list[Path], sample_counts: list[int]) -> dict:
    state_dicts = [torch.load(p, map_location="cpu", weights_only=False) for p in model_paths]
    total = float(sum(sample_counts))
    weights = [n / total for n in sample_counts]

    central_state = {}
    for key in state_dicts[0].keys():
        acc = torch.zeros_like(state_dicts[0][key], dtype=torch.float32)
        for w, sd in zip(weights, state_dicts):
            acc += w * sd[key].detach().cpu().to(torch.float32)
        central_state[key] = acc.to(state_dicts[0][key].dtype)
    return central_state


def run_central_test(patient: dict) -> dict:
    X_tr_list, train_counts = [], []
    feature_cols = None
    model_paths = [OUT_DIR / f"model_part_{i}.pt" for i in range(1, 6)]

    for i in range(1, 6):
        csv_path = SPLITS_DIR / f"part_{i}.csv"
        raw_df = pd.read_csv(csv_path, sep=None, engine="python")
        X, y, cols = clean_and_engineer_df(raw_df)
        feature_cols = cols
        x_tr, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=100 + i, stratify=y)
        X_tr_list.append(x_tr)
        train_counts.append(len(x_tr))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(np.vstack(X_tr_list)).astype(np.float32)

    if CENTRAL_MODEL_PATH.exists():
        loaded = torch.load(CENTRAL_MODEL_PATH, map_location="cpu", weights_only=False)
        central_state = loaded.state_dict() if hasattr(loaded, "state_dict") else loaded
        source_label = "central_model.pt (pre-generated FedAvg)"
    else:
        central_state = compute_fedavg_state(model_paths, train_counts)
        torch.save(central_state, CENTRAL_MODEL_PATH)
        source_label = "FedAvg computed from model_part_1.pt..model_part_5.pt"

    model = TabularDPNet(len(feature_cols)).to(device)
    model.load_state_dict({k: v.to(device) for k, v in central_state.items()})
    model.eval()

    bmi = float(patient["weight"]) / ((float(patient["height"]) / 100.0) ** 2)
    row = {
        "gender": float(patient["gender"]),
        "height": float(patient["height"]),
        "weight": float(patient["weight"]),
        "ap_hi": float(patient["ap_hi"]),
        "ap_lo": float(patient["ap_lo"]),
        "cholesterol": float(patient["cholesterol"]),
        "gluc": float(patient["gluc"]),
        "smoke": float(patient["smoke"]),
        "alco": float(patient["alco"]),
        "active": float(patient["active"]),
        "age_years": float(patient["age_years"]),
        "bmi": bmi,
    }

    x_raw = np.array([[row.get(c, 0.0) for c in feature_cols]], dtype=np.float32)
    x_scaled = scaler.transform(x_raw).astype(np.float32)

    with torch.no_grad():
        prob = float(torch.sigmoid(model(torch.tensor(x_scaled, device=device))).squeeze().cpu().item())

    bg = shap.sample(X_train_scaled, min(80, len(X_train_scaled)), random_state=SEED)

    def predict_proba_fn(data_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.tensor(data_np.astype(np.float32), device=device)
            return torch.sigmoid(model(t)).squeeze(1).cpu().numpy()

    sv = shap.KernelExplainer(predict_proba_fn, bg).shap_values(x_scaled, nsamples=80)
    sv = np.array(sv)
    if sv.ndim == 3:
        sv = sv[..., 0]

    shap_features = [
        {
            "feature": feat,
            "value": round(float(x_raw[0, idx]), 2),
            "shap": round(float(sv[0, idx]), 4),
        }
        for idx, feat in enumerate(feature_cols)
    ]
    shap_features.sort(key=lambda item: abs(item["shap"]), reverse=True)

    total_train = float(sum(train_counts))
    output = {
        "input": patient,
        "result": {
            "risk_probability": round(prob, 4),
            "risk_percent": round(prob * 100, 1),
            "pred_cardio": int(prob >= 0.5),
            "bmi": round(bmi, 1),
            "model_source": source_label,
            "client_weights": {
                f"model_part_{i}": round(train_counts[i - 1] / total_train, 4)
                for i in range(1, 6)
            },
            "shap_features": shap_features,
            "disclaimer": (
                "Prototype screening estimate from dataset patterns only. "
                "Does not diagnose heart disease or rule out other cardiac or non-cardiac conditions."
            ),
        },
    }
    RESULT_FILE.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    input_file = OUT_DIR / "current_patient_input.json"
    if input_file.exists():
        patient_data = json.loads(input_file.read_text(encoding="utf-8"))
    else:
        patient_data = {
            "age_years": 56.0,
            "gender": 2,
            "height": 170.0,
            "weight": 80.0,
            "ap_hi": 142.0,
            "ap_lo": 90.0,
            "cholesterol": 2,
            "gluc": 1,
            "smoke": 0,
            "alco": 0,
            "active": 1,
        }
    res = run_central_test(patient_data)
    print("Saved central test result to:", RESULT_FILE)
    print("Risk %:", res["result"]["risk_percent"], "| Pred:", res["result"]["pred_cardio"])