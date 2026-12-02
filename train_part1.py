import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from opacus.utils.batch_memory_manager import BatchMemoryManager

import shap

PART_ID = 1
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "splits" / f"part_{PART_ID}.csv"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 100 + PART_ID
BATCH_SIZE = 128
MAX_PHYSICAL_BATCH_SIZE = 64
EPOCHS = 10
TARGET_EPSILON = 2.0
TARGET_DELTA = 1e-5
MAX_GRAD_NORM = 1.0
LEARNING_RATE = 1e-2

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

raw_df = pd.read_csv(CSV_PATH, sep=None, engine="python")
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
y = df["cardio"].values.astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train).unsqueeze(1))
test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test).unsqueeze(1))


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


def compute_per_sample_grad_norms(dp_model: nn.Module) -> np.ndarray:
    """Compute L2 norm of per-sample gradients across parameters after backward()."""
    sq_norms_per_sample = None
    for p in dp_model.parameters():
        if p.requires_grad and hasattr(p, "grad_sample") and p.grad_sample is not None:
            gs = p.grad_sample.detach().reshape(p.grad_sample.shape[0], -1)
            s_norm = (gs ** 2).sum(dim=1)
            sq_norms_per_sample = s_norm if sq_norms_per_sample is None else (sq_norms_per_sample + s_norm)
    if sq_norms_per_sample is None:
        return np.array([], dtype=np.float32)
    return torch.sqrt(sq_norms_per_sample).cpu().numpy()


def compute_total_param_grad_norm(dp_model: nn.Module) -> float:
    """Compute global L2 norm of noisy/clipped parameter gradients before optimizer step."""
    sq_sum = 0.0
    for p in dp_model.parameters():
        if p.requires_grad and p.grad is not None:
            sq_sum += float((p.grad.detach() ** 2).sum().item())
    return float(np.sqrt(sq_sum))


model = ModuleValidator.fix(TabularDPNet(X_train.shape[1])).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
criterion = nn.BCEWithLogitsLoss()
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

privacy_engine = PrivacyEngine(accountant="prv")
dp_model, dp_optimizer, dp_loader = privacy_engine.make_private_with_epsilon(
    module=model,
    optimizer=optimizer,
    data_loader=train_loader,
    epochs=EPOCHS,
    target_epsilon=TARGET_EPSILON,
    target_delta=TARGET_DELTA,
    max_grad_norm=MAX_GRAD_NORM,
)

noise_mult = getattr(dp_optimizer, "noise_multiplier", None)
audit_rows = []

print(
    f"\n--- Training Part {PART_ID} ({CSV_PATH.name}) | "
    f"C={MAX_GRAD_NORM}, noise_multiplier={noise_mult:.4f} ---"
)

for epoch in range(1, EPOCHS + 1):
    dp_model.train()
    total_loss = 0.0
    steps = 0
    sample_norms_all = []
    param_grad_norms = []

    with BatchMemoryManager(
        data_loader=dp_loader,
        max_physical_batch_size=MAX_PHYSICAL_BATCH_SIZE,
        optimizer=dp_optimizer,
    ) as safe_loader:
        for xb, yb in safe_loader:
            xb, yb = xb.to(device), yb.to(device)
            dp_optimizer.zero_grad()
            loss = criterion(dp_model(xb), yb)
            loss.backward()

            # Inspect per-sample gradient norms & clipping before step
            ps_norms = compute_per_sample_grad_norms(dp_model)
            if ps_norms.size > 0:
                sample_norms_all.append(ps_norms)

            dp_optimizer.step()
            param_grad_norms.append(compute_total_param_grad_norm(dp_model))

            total_loss += loss.item()
            steps += 1

    all_norms = np.concatenate(sample_norms_all) if sample_norms_all else np.array([0.0])
    clip_frac = float(np.mean(all_norms > MAX_GRAD_NORM))
    mean_sample_norm = float(np.mean(all_norms))
    max_sample_norm = float(np.max(all_norms))
    mean_param_grad = float(np.mean(param_grad_norms)) if param_grad_norms else 0.0
    eps = privacy_engine.get_epsilon(delta=TARGET_DELTA)
    avg_loss = total_loss / max(steps, 1)

    print(
        f"[Part {PART_ID}] Ep {epoch:02d}/{EPOCHS:02d} | Loss: {avg_loss:.4f} | "
        f"SampleGradNorm(mean/max): {mean_sample_norm:.3f}/{max_sample_norm:.3f} | "
        f"Clipped%: {clip_frac*100:.1f}% | NoisyParamGrad: {mean_param_grad:.4f} | eps: {eps:.2f}"
    )

    audit_rows.append({
        "part_id": PART_ID,
        "epoch": epoch,
        "loss": avg_loss,
        "mean_sample_grad_norm": mean_sample_norm,
        "max_sample_grad_norm": max_sample_norm,
        "clip_fraction": clip_frac,
        "max_grad_norm": MAX_GRAD_NORM,
        "noise_multiplier": noise_mult,
        "mean_noisy_param_grad_norm": mean_param_grad,
        "epsilon": eps,
        "delta": TARGET_DELTA,
    })

pd.DataFrame(audit_rows).to_csv(OUT_DIR / f"dp_audit_part_{PART_ID}.csv", index=False)

dp_model.eval()
probs, targets = [], []
with torch.no_grad():
    for xb, yb in DataLoader(test_ds, batch_size=512, shuffle=False):
        p = torch.sigmoid(dp_model(xb.to(device))).squeeze(1).cpu().numpy()
        probs.extend(p)
        targets.extend(yb.squeeze(1).numpy())

probs = np.array(probs)
targets = np.array(targets)
acc = accuracy_score(targets, (probs >= 0.5).astype(int))
auc = roc_auc_score(targets, probs)
print(f"[Part {PART_ID}] Test Acc: {acc:.4f} | Test ROC-AUC: {auc:.4f}")

clean_model = dp_model._module if hasattr(dp_model, "_module") else dp_model
clean_model.eval()
clean_weights = {k.replace("_module.", ""): v.detach().cpu() for k, v in clean_model.state_dict().items()}
torch.save(clean_weights, OUT_DIR / f"model_part_{PART_ID}.pt")

def predict_proba_fn(data_np: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        t = torch.tensor(data_np.astype(np.float32), device=device)
        return torch.sigmoid(clean_model(t)).squeeze(1).cpu().numpy()

bg = shap.sample(X_train, min(100, len(X_train)), random_state=SEED)
x_exp = X_test[: min(150, len(X_test))]
shap_values = shap.KernelExplainer(predict_proba_fn, bg).shap_values(x_exp, nsamples=100)

shap_df = pd.DataFrame({
    "Feature": feature_cols,
    "Mean_|SHAP|": np.mean(np.abs(shap_values), axis=0),
}).sort_values(by="Mean_|SHAP|", ascending=False)
shap_df.to_csv(OUT_DIR / f"shap_part_{PART_ID}.csv", index=False)
print(f"[Part {PART_ID}] Saved model, DP audit log, and SHAP CSV to outputs/")