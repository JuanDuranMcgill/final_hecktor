import os, sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from itertools import product
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from torch import amp
from sklearn.preprocessing import StandardScaler

# -------------------------
# Device setup
# -------------------------
sys.path.append(os.path.abspath('/Data/Juan/HECKTOR/HECKTOR2025/Task2/tab-transformer-pytorch'))
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

print(f"Using device: {device}")
print(f"Device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# -------------------------
# Data
# -------------------------
df = pd.read_csv("/Data/task_2/task_2/HECKTOR_2025_Training_Task_2.csv", dtype={"PatientID": str})

# Load tumor volumes (keep only mL columns)
vol_df = pd.read_csv("tumor_volumes.csv", dtype={"PatientID": str})

keep_cols = ["PatientID", "GTVp_mL", "GTVn_mL", "GTV_total_mL"]
missing = [c for c in keep_cols if c not in vol_df.columns]
if missing:
    raise ValueError(f"tumor_volumes.csv missing columns: {missing}")

vol_df = vol_df[keep_cols].copy()

# ensure numeric
for c in ["GTVp_mL", "GTVn_mL", "GTV_total_mL"]:
    vol_df[c] = pd.to_numeric(vol_df[c], errors="coerce")

# merge on PatientID
before = len(df)
df = df.merge(vol_df, on="PatientID", how="inner")
after = len(df)
print(f"Merged volumes: kept {after}/{before} patients (dropped {before - after} without volumes).")

# handle any NaNs in volume cols
for c in ["GTVp_mL", "GTVn_mL", "GTV_total_mL"]:
    df[c] = df[c].fillna(df[c].median())

TIME_COL = "RFS"
EVENT_COL = "Relapse"
NUM_COLS = ["Age", "GTVp_mL", "GTVn_mL", "GTV_total_mL"]
CAT_COLS = [
    "CenterID", "Gender", "Tobacco Consumption", "Alcohol Consumption",
    "Performance Status", "Treatment", "M-stage"
]

# Encode categoricals once
for c in CAT_COLS:
    df[c] = pd.Categorical(df[c].fillna("Unknown"))
    df[c] = df[c].cat.codes.astype(np.int64)

categories = [int(df[c].max() + 1) for c in CAT_COLS]
num_continuous = len(NUM_COLS)

# Cache tensors
X_cat_all = torch.tensor(df[CAT_COLS].values, dtype=torch.long)
X_num_all = torch.tensor(df[NUM_COLS].values, dtype=torch.float32)
y_time_all = torch.tensor(pd.to_numeric(df[TIME_COL], errors="coerce").fillna(0).values, dtype=torch.float32)
y_event_all = torch.tensor(pd.to_numeric(df[EVENT_COL], errors="coerce").fillna(0).values, dtype=torch.float32)

# Stratified splits once
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(df, df[EVENT_COL].astype(int)))

# -------------------------
# Model
# -------------------------
class SurvivalModelClinical(nn.Module):
    def __init__(self, categories, num_continuous, dim=64, depth=6, heads=8, attn_dropout=0.3, ff_dropout=0.3):
        super().__init__()
        from tab_transformer_pytorch import FTTransformer
        self.ft = FTTransformer(
            categories=categories,
            num_continuous=num_continuous,
            dim=dim,
            depth=depth,
            heads=heads,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout
        )
        self.head = nn.Linear(dim, 1)

    def forward(self, x_cat, x_num, return_embedding=False):
        z = self.ft(x_cat, x_num, return_embedding=True)  # [B, dim]
        risk = self.head(z).squeeze(-1)
        if return_embedding:
            return risk, z
        return risk

# -------------------------
# Loss (DeepHit; AMP-safe)
# -------------------------
class DeepHitLoss(nn.Module):
    def __init__(self, ranking_weight=0.2, ranking_scale=1.0):
        super().__init__()
        self.ranking_weight = ranking_weight
        self.ranking_scale = ranking_scale

    def forward(self, risk_scores, survival_times, event_indicators):
        orig_dtype = risk_scores.dtype
        rs = risk_scores.float().view(-1)
        t = survival_times.float().view(-1)
        e = event_indicators.float().view(-1)

        if e.sum() == 0:
            return torch.tensor(0.01, device=rs.device).to(orig_dtype)

        order = torch.argsort(t)
        rs_ord = rs[order]
        e_ord = e[order] > 0.5

        rev_lse = torch.logcumsumexp(rs_ord.flip(0), dim=0)
        lse_sfx = rev_lse.flip(0)

        if e_ord.any():
            ll = (rs_ord[e_ord] - lse_sfx[e_ord]).mean()
            likelihood_loss = -ll
        else:
            likelihood_loss = rs.new_zeros(())

        ti = t[:, None]
        tj = t[None, :]
        ei = e[:, None]
        ej = e[None, :]

        mask1 = (ei == 1) & (ti < tj)
        mask2 = (ej == 1) & (tj < ti)

        if mask1.any() or mask2.any():
            diff = rs[None, :] - rs[:, None]
            r1 = torch.exp(self.ranking_scale * diff)[mask1].sum() if mask1.any() else rs.new_zeros(())
            r2 = torch.exp(self.ranking_scale * (-diff))[mask2].sum() if mask2.any() else rs.new_zeros(())
            pair_count = (mask1.sum() + mask2.sum()).clamp_min(1)
            ranking_loss = (r1 + r2) / pair_count
        else:
            ranking_loss = rs.new_zeros(())

        return (likelihood_loss + self.ranking_weight * ranking_loss).to(orig_dtype)

# -------------------------
# Contrastive (aux) loss
# -------------------------
class SurvivalInfoNCELoss(nn.Module):
    """
    Soft-label InfoNCE for survival:
      - positives weighted by exp(-|Δt| / time_sigma)
      - ignores pairs where both are censored
    """
    def __init__(self, temp=0.5, time_sigma=365.0, min_pairs=1e-6):
        super().__init__()
        self.temp = temp
        self.time_sigma = time_sigma
        self.min_pairs = min_pairs

    def forward(self, feats, times, events):
        B = feats.size(0)
        if B < 2:
            return feats.new_zeros(())

        x = nn.functional.normalize(feats, p=2, dim=1)        # [B, D]
        sim = (x @ x.t()) / max(self.temp, 1e-6)              # [B, B]
        sim = sim - torch.diag_embed(torch.diag(sim))         # zero diagonal

        t = times.view(-1, 1)
        dt = torch.abs(t - t.t())                             # [B, B]
        w_time = torch.exp(-dt / max(self.time_sigma, 1e-6))

        e = (events > 0.5).float().view(-1, 1)
        valid = (e + e.t()) > 0                               # drop censored–censored

        w = w_time * valid
        w = w - torch.diag_embed(torch.diag(w))
        row_sum = w.sum(dim=1, keepdim=True).clamp_min(self.min_pairs)
        targets = w / row_sum                                  # soft labels

        logp = sim.log_softmax(dim=1)
        loss = -(targets * logp).sum(dim=1)
        return loss.mean()

# -------------------------
# Params
# -------------------------
param_grid = {
    "dim": [192],
    "depth": [6],
    "heads": [8],
    "attn_dropout": [0.1],
    "ff_dropout": [0.1],
    "ranking_weight": [0.2],
    "ranking_scale": [1.0],
    "lr": [1e-3],
    "batch_size": [64]
}

# contrastive knobs (set lambda to 0.0 to disable)
LAMBDA_CONTRAST = 0.5
CONTRAST_TEMP = 0.07
CONTRAST_TIME_SIGMA = 650

MAX_EPOCHS = 50
ES_PATIENCE = 20

scaler = amp.GradScaler('cuda', enabled=torch.cuda.is_available())
contrastive_loss = SurvivalInfoNCELoss(temp=CONTRAST_TEMP, time_sigma=CONTRAST_TIME_SIGMA).to(device)

# -------------------------
# Grid search
# -------------------------
best_score = -1.0
results = []

for params in product(*param_grid.values()):
    param_dict = dict(zip(param_grid.keys(), params))
    print(f"\n=== Testing params: {param_dict} ===")
    fold_cindices = []

    for fold_i, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"  Fold {fold_i}/{len(splits)}")

        # ---- scale continuous features per-fold (fit on train, transform val) ----
        scaler_num = StandardScaler()
        Xn_train = torch.tensor(
            scaler_num.fit_transform(X_num_all[train_idx].numpy()),
            dtype=torch.float32
        )
        Xn_val = torch.tensor(
            scaler_num.transform(X_num_all[val_idx].numpy()),
            dtype=torch.float32
        )

        # build train loader with scaled train continuous features
        train_ds = TensorDataset(
            X_cat_all[train_idx], Xn_train, y_time_all[train_idx], y_event_all[train_idx]
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=param_dict["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        # move val tensors
        Xc_val = X_cat_all[val_idx].to(device, non_blocking=True)
        Xn_val = Xn_val.to(device, non_blocking=True)
        yt_val = y_time_all[val_idx].to(device, non_blocking=True)
        ye_val = y_event_all[val_idx].to(device, non_blocking=True)

        # ---- model / loss / opt ----
        model = SurvivalModelClinical(
            categories=categories,
            num_continuous=num_continuous,
            dim=param_dict["dim"],
            depth=param_dict["depth"],
            heads=param_dict["heads"],
            attn_dropout=param_dict["attn_dropout"],
            ff_dropout=param_dict["ff_dropout"]
        ).to(device)

        criterion = DeepHitLoss(
            ranking_weight=param_dict["ranking_weight"],
            ranking_scale=param_dict["ranking_scale"]
        )
        optimizer = optim.Adam(model.parameters(), lr=param_dict["lr"])

        best_fold_c = -1.0
        no_improve = 0

        # ---- train ----
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            running = 0.0
            batches = 0

            for Xc, Xn, yt, ye in train_loader:
                Xc = Xc.to(device, non_blocking=True)
                Xn = Xn.to(device, non_blocking=True)
                yt = yt.to(device, non_blocking=True)
                ye = ye.to(device, non_blocking=True)

                if ye.sum().item() == 0:
                    continue

                optimizer.zero_grad(set_to_none=True)
                with amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    # get risk & embeddings in one pass
                    risk, emb = model(Xc, Xn, return_embedding=True)
                    main_loss = criterion(risk, yt, ye)
                    aux_loss = contrastive_loss(emb, yt, ye) if LAMBDA_CONTRAST > 0 else torch.tensor(0.0, device=device)
                    loss = main_loss + LAMBDA_CONTRAST * aux_loss

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running += float(loss.detach())
                batches += 1

            # ---- validate ----
            model.eval()
            with torch.no_grad():
                val_scores = model(Xc_val, Xn_val)
            cidx = concordance_index(
                yt_val.cpu().numpy(),
                -val_scores.cpu().numpy(),
                ye_val.cpu().numpy()
            )
            print(f"    Epoch {epoch} - Loss: {running/max(batches,1):.4f} - C-index: {cidx:.4f}")

            if cidx > best_fold_c:
                best_fold_c = cidx
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= ES_PATIENCE:
                    print(f"    Early stopping at epoch {epoch}")
                    break

        fold_cindices.append(best_fold_c)

    avg_c = float(np.mean(fold_cindices))
    results.append({"params": param_dict.copy(), "fold_scores": fold_cindices, "mean_cindex": avg_c})
    print(f"=== Mean C-index: {avg_c:.4f} ===")

results_sorted = sorted(results, key=lambda r: r["mean_cindex"], reverse=True)
print("\nBest C-index:", results_sorted[0]["mean_cindex"])
print("Best Params:", results_sorted[0]["params"])

# Save to file
with open("grid_search_results_run.txt", "w") as f:
    f.write("=== All configs sorted by mean C-index ===\n")
    for r in results_sorted:
        f.write(
            f"C={r['mean_cindex']:.4f} | folds={['%.3f' % s for s in r['fold_scores']]} | params={r['params']}\n"
        )
    f.write("\nBest C-index: %.4f\n" % results_sorted[0]["mean_cindex"])
    f.write("Best Params: %s\n" % str(results_sorted[0]["params"]))
