import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import shap

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Matches the 12 preprocessed features from your pipeline:
# ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, age_years, bmi, plus the 3 remaining raw cols
FEATURE_COLS = [
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "age_years",
    "bmi",
]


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


def fedavg_from_saved_weights(model_paths):
    """Combine learned weights from all 5 saved .pt models without reading raw data."""
    state_dicts = [torch.load(p, map_location="cpu") for p in model_paths]
    n_models = len(state_dicts)

    central_state = {}
    for key in state_dicts[0].keys():
        acc = torch.zeros_like(state_dicts[0][key], dtype=torch.float32)
        for sd in state_dicts:
            acc += sd[key].detach().cpu().to(torch.float32) / n_models
        central_state[key] = acc.to(state_dicts[0][key].dtype)

    return central_state


def summarize_dp_and_clipping(audit_paths, central_state):
    """Aggregate DP & clipping metrics from the 5 local audit CSVs + central weight norm."""
    weight_l2_norm = float(
        np.sqrt(sum(float((v.float() ** 2).sum().item()) for v in central_state.values()))
    )

    records = []
    for p in audit_paths:
        if p.exists():
            df = pd.read_csv(p)
            # Take final epoch row per part if available
            last_row = df.sort_values("epoch").iloc[-1].to_dict()
            records.append(last_row)

    if not records:
        summary = {
            "num_models_averaged": 5,
            "central_weight_l2_norm": weight_l2_norm,
            "note": "No dp_audit_part_X.csv files found; weight norm recorded.",
        }
        return pd.DataFrame([summary])

    adf = pd.DataFrame(records)
    summary = {
        "num_models_averaged": len(records),
        "central_weight_l2_norm": weight_l2_norm,
        "mean_max_grad_norm_clip": float(adf["max_grad_norm"].mean()) if "max_grad_norm" in adf else np.nan,
        "mean_clip_fraction": float(adf["clip_fraction"].mean()) if "clip_fraction" in adf else np.nan,
        "mean_sample_grad_norm": float(adf["mean_sample_grad_norm"].mean()) if "mean_sample_grad_norm" in adf else np.nan,
        "max_sample_grad_norm_across_parts": float(adf["max_sample_grad_norm"].max()) if "max_sample_grad_norm" in adf else np.nan,
        "mean_noise_multiplier": float(adf["noise_multiplier"].mean()) if "noise_multiplier" in adf else np.nan,
        "mean_noisy_param_grad_norm": float(adf["mean_noisy_param_grad_norm"].mean()) if "mean_noisy_param_grad_norm" in adf else np.nan,
        "mean_epsilon": float(adf["epsilon"].mean()) if "epsilon" in adf else np.nan,
        "max_epsilon": float(adf["epsilon"].max()) if "epsilon" in adf else np.nan,
        "delta": float(adf["delta"].iloc[0]) if "delta" in adf else 1e-5,
    }
    return pd.DataFrame([summary])


def compute_central_shap(central_model: nn.Module, feature_cols):
    """Compute SHAP importance on the combined central model using synthetic standardized inputs."""
    central_model.eval()

    def predict_proba_fn(data_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.tensor(data_np.astype(np.float32), device=device)
            return torch.sigmoid(central_model(t)).squeeze(1).cpu().numpy()

    rng = np.random.default_rng(SEED)
    bg_data = rng.normal(0.0, 1.0, size=(100, len(feature_cols))).astype(np.float32)
    explain_data = rng.normal(0.0, 1.0, size=(150, len(feature_cols))).astype(np.float32)

    explainer = shap.KernelExplainer(predict_proba_fn, bg_data)
    shap_vals = explainer.shap_values(explain_data, nsamples=100)
    shap_vals = np.array(shap_vals)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[..., 0]

    shap_df = pd.DataFrame({
        "Feature": feature_cols,
        "Mean_|SHAP|": np.mean(np.abs(shap_vals), axis=0),
        "Mean_SHAP": np.mean(shap_vals, axis=0),
    }).sort_values(by="Mean_|SHAP|", ascending=False)

    return shap_df


def main():
    model_paths = [OUT_DIR / f"model_part_{i}.pt" for i in range(1, 6)]
    audit_paths = [OUT_DIR / f"dp_audit_part_{i}.csv" for i in range(1, 6)]

    # 1. Combine learned weights only (no raw CSV reading)
    central_state = fedavg_from_saved_weights(model_paths)
    central_model_path = OUT_DIR / "central_model.pt"
    torch.save(central_state, central_model_path)

    central_model = TabularDPNet(len(FEATURE_COLS)).to(device)
    central_model.load_state_dict({k: v.to(device) for k, v in central_state.items()})
    central_model.eval()

    # 2. DP + Clipping summary for Central
    dp_summary_df = summarize_dp_and_clipping(audit_paths, central_state)
    dp_summary_path = OUT_DIR / "central_dp_summary.csv"
    dp_summary_df.to_csv(dp_summary_path, index=False)

    # 3. SHAP for Central
    shap_df = compute_central_shap(central_model, FEATURE_COLS)
    shap_path = OUT_DIR / "central_shap.csv"
    shap_df.to_csv(shap_path, index=False)

    print(f"Saved Central weights   -> {central_model_path}")
    print(f"Saved Central DP & clip -> {dp_summary_path}")
    print("\n--- Central DP & Clipping Summary ---")
    print(dp_summary_df.to_string(index=False))

    print(f"\nSaved Central SHAP      -> {shap_path}")
    print("\n--- Central SHAP Feature Importance ---")
    print(shap_df.to_string(index=False))


if __name__ == "__main__":
    main()