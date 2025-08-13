# train_fusion_radiomics_clin.py
# Usage: python train_fusion_radiomics_clin.py

import os, sys, re, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index
from sklearn.preprocessing import StandardScaler
from itertools import product
from torch import amp

# -------------------------
# Device & imports
# -------------------------
sys.path.append(os.path.abspath('/Data/Juan/HECKTOR/HECKTOR2025/Task2/tab-transformer-pytorch'))
from tab_transformer_pytorch import FTTransformer

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

print(f"Using device: {device}")
print(f"Device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

# -------------------------
# Paths (edit if needed)
# -------------------------
CLIN_CSV = "/Data/task_2/task_2/HECKTOR_2025_Training_Task_2.csv"
VOLS_CSV = "tumor_volumes.csv"                  # must contain PatientID, GTVp_mL, GTVn_mL, GTV_total_mL
RADIO_CSV = "radiomics_pet_union.csv"           # must contain case_id + PET_* columns

# -------------------------
# Load clinical
# -------------------------
df = pd.read_csv(CLIN_CSV, dtype={"PatientID": str})

# Merge volumes
vol_df = pd.read_csv(VOLS_CSV, dtype={"PatientID": str})
need = ["PatientID", "GTVp_mL", "GTVn_mL", "GTV_total_mL"]
miss = [c for c in need if c not in vol_df.columns]
if miss:
    raise ValueError(f"tumor_volumes.csv missing: {miss}")
vol_df = vol_df[need].copy()
for c in ["GTVp_mL", "GTVn_mL", "GTV_total_mL"]:
    vol_df[c] = pd.to_numeric(vol_df[c], errors="coerce")
df = df.merge(vol_df, on="PatientID", how="inner")

# -------------------------
# Load radiomics and align
# -------------------------
rad = pd.read_csv(RADIO_CSV)
rad = rad.rename(columns={"case_id":"PatientID"})  # adjust here if needed
df = df.merge(rad, on="PatientID", how="inner")

print(f"Total patients after merges: {len(df)}")

# -------------------------
# Columns
# -------------------------
TIME_COL  = "RFS"
EVENT_COL = "Relapse"

NUM_COLS_CLIN = ["Age", "GTVp_mL", "GTVn_mL", "GTV_total_mL"]
CAT_COLS_CLIN = [
    "CenterID", "Gender", "Tobacco Consumption", "Alcohol Consumption",
    "Performance Status", "Treatment", "M-stage"
]

RADIO_COLS = [c for c in df.columns if c.startswith("PET_")]
if not RADIO_COLS:
    raise RuntimeError("No PET_* radiomics columns found!")

# Encode categoricals
for c in CAT_COLS_CLIN:
    df[c] = pd.Categorical(df[c].fillna("Unknown"))
    df[c] = df[c].cat.codes.astype(np.int64)

# Numeric + impute
for c in NUM_COLS_CLIN:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median())

for c in RADIO_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df[RADIO_COLS] = df[RADIO_COLS].fillna(df[RADIO_COLS].median())

# Targets
y_time_all  = torch.tensor(pd.to_numeric(df[TIME_COL],  errors="coerce").fillna(0).values, dtype=torch.float32)
y_event_all = torch.tensor(pd.to_numeric(df[EVENT_COL], errors="coerce").fillna(0).values, dtype=torch.float32)

# Tensors
X_cat_all   = torch.tensor(df[CAT_COLS_CLIN].values, dtype=torch.long)
X_num_all   = torch.tensor(df[NUM_COLS_CLIN].values, dtype=torch.float32)
X_radio_all = torch.tensor(df[RADIO_COLS].values, dtype=torch.float32)

# FTTransformer category sizes
categories = [int(df[c].max() + 1) for c in CAT_COLS_CLIN]
num_cont_clin  = len(NUM_COLS_CLIN)
num_cont_radio = len(RADIO_COLS)

# Splits
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(df, df[EVENT_COL].astype(int)))

# -------------------------
# Losses
# -------------------------
class DeepHitLoss(nn.Module):
    def __init__(self, ranking_weight=0.2, ranking_scale=1.0):
        super().__init__()
        self.rw = ranking_weight
        self.rs = ranking_scale
    def forward(self, risk_scores, survival_times, event_indicators):
        orig_dtype = risk_scores.dtype
        rs = risk_scores.float().view(-1)
        t  = survival_times.float().view(-1)
        e  = event_indicators.float().view(-1)
        if e.sum() == 0:
            return torch.tensor(0.01, device=rs.device).to(orig_dtype)
        order  = torch.argsort(t)
        rs_ord = rs[order]
        e_ord  = e[order] > 0.5
        rev_lse = torch.logcumsumexp(rs_ord.flip(0), dim=0)
        lse_sfx = rev_lse.flip(0)
        ll = (rs_ord[e_ord] - lse_sfx[e_ord]).mean() if e_ord.any() else rs.new_zeros(())
        likelihood_loss = -ll
        ti = t[:, None]; tj = t[None, :]
        ei = e[:, None]; ej = e[None, :]
        mask1 = (ei == 1) & (ti < tj)
        mask2 = (ej == 1) & (tj < ti)
        if mask1.any() or mask2.any():
            diff = rs[None,:] - rs[:,None]
            r1 = torch.exp(self.rs * diff)[mask1].sum() if mask1.any() else rs.new_zeros(())
            r2 = torch.exp(self.rs * (-diff))[mask2].sum() if mask2.any() else rs.new_zeros(())
            pair_cnt = (mask1.sum() + mask2.sum()).clamp_min(1)
            ranking_loss = (r1 + r2) / pair_cnt
        else:
            ranking_loss = rs.new_zeros(())
        return (likelihood_loss + self.rw * ranking_loss).to(orig_dtype)

class SurvivalInfoNCELoss(nn.Module):
    def __init__(self, temp=0.5, time_sigma=365.0, min_pairs=1e-6):
        super().__init__()
        self.temp = temp
        self.time_sigma = time_sigma
        self.min_pairs = min_pairs
    def forward(self, feats, times, events):
        B = feats.size(0)
        if B < 2:
            return feats.new_zeros(())
        x = nn.functional.normalize(feats, p=2, dim=1)
        sim = (x @ x.t()) / max(self.temp, 1e-6)
        sim = sim - torch.diag_embed(torch.diag(sim))
        t = times.view(-1,1); dt = torch.abs(t - t.t())
        w_time = torch.exp(-dt / max(self.time_sigma, 1e-6))
        e = (events > 0.5).float().view(-1,1)
        valid = (e + e.t()) > 0
        w = w_time * valid
        w = w - torch.diag_embed(torch.diag(w))
        row_sum = w.sum(dim=1, keepdim=True).clamp_min(self.min_pairs)
        targets = w / row_sum
        logp = sim.log_softmax(dim=1)
        loss = -(targets * logp).sum(dim=1).mean()
        return loss

# -------------------------
# Fusion model
# -------------------------
class VAEFusion(nn.Module):
    def __init__(self, input_dim=384, latent_dim=192, hidden_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim))
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar); eps = torch.randn_like(std)
        return mu + eps * std
    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        x_rec = self.decoder(z)
        return z, x_rec, mu, logvar

class FusionSurvivalModel(nn.Module):
    """
    Two FTTransformers -> LayerNorm + L2 on each embedding -> concat -> VAE -> risk head.
    Clinical FT params match clinvars; radiomics uses same dim/depth/heads/dropout.
    """
    def __init__(self, categories, num_cont_clin, num_cont_radio,
                 dim=192, depth=6, heads=8, attn_dropout=0.1, ff_dropout=0.1,
                 vae_hidden=256, vae_latent=192):
        super().__init__()
        self.ft_clin = FTTransformer(
            categories=categories,
            num_continuous=num_cont_clin,
            dim=dim, depth=depth, heads=heads,
            attn_dropout=attn_dropout, ff_dropout=ff_dropout
        )
        # Radiomics branch: continuous-only, but FTTransformer still expects a cats tensor
        self.ft_radio = FTTransformer(
            categories=[],  # no categories
            num_continuous=num_cont_radio,
            dim=dim, depth=depth, heads=heads,
            attn_dropout=attn_dropout, ff_dropout=ff_dropout
        )
        self.ln_clin  = nn.LayerNorm(dim)
        self.ln_radio = nn.LayerNorm(dim)
        self.vae = VAEFusion(input_dim=dim*2, latent_dim=vae_latent, hidden_dim=vae_hidden)
        self.head = nn.Linear(vae_latent, 1)

    def forward(self, x_cat, x_num_clin, x_num_radio, return_all=False):
        # Clinical embedding
        zc = self.ft_clin(x_cat, x_num_clin, return_embedding=True)
        # Radiomics: pass an EMPTY categorical tensor (B, 0) instead of None
        B = x_num_radio.size(0)
        empty_cats = torch.empty(B, 0, dtype=torch.long, device=x_num_radio.device)
        zr = self.ft_radio(empty_cats, x_num_radio, return_embedding=True)

        # Balance scales
        zc = self.ln_clin(zc);  zc = nn.functional.normalize(zc, p=2, dim=1)
        zr = self.ln_radio(zr); zr = nn.functional.normalize(zr, p=2, dim=1)

        # VAE fusion
        zcat = torch.cat([zc, zr], dim=1)              # (B, 384)
        z, x_rec, mu, logvar = self.vae(zcat)

        risk = self.head(z).squeeze(-1)
        if return_all:
            return risk, z, zc, zr, x_rec, mu, logvar
        return risk

# -------------------------
# Train / CV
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
    "batch_size": [64],
    "vae_hidden": [256],
    "vae_latent": [192],
    "vae_beta": [1e-3]
}

MAX_EPOCHS = 50
ES_PATIENCE = 20
LAMBDA_CONTRAST = 0.0
CONTRAST_TEMP = 0.07
CONTRAST_TIME_SIGMA = 650.0

scaler = amp.GradScaler('cuda', enabled=torch.cuda.is_available())
contrastive_loss = SurvivalInfoNCELoss(temp=CONTRAST_TEMP, time_sigma=CONTRAST_TIME_SIGMA).to(device)

def vae_loss(x, x_rec, mu, logvar):
    recon = nn.functional.mse_loss(x_rec, x, reduction='mean')
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon, kl

results = []
best_score = -1.0

for params in product(*param_grid.values()):
    P = dict(zip(param_grid.keys(), params))
    print(f"\n=== Params: {P} ===")
    fold_c = []

    for fold_i, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"  Fold {fold_i}/{len(splits)}")

        # --- per-fold scalers ---
        clin_scaler  = StandardScaler()
        Xn_clin_train = torch.tensor(clin_scaler.fit_transform(X_num_all[train_idx].numpy()), dtype=torch.float32)
        Xn_clin_val   = torch.tensor(clin_scaler.transform(X_num_all[val_idx].numpy()), dtype=torch.float32)

        radio_scaler = StandardScaler()
        Xn_radio_train = torch.tensor(radio_scaler.fit_transform(X_radio_all[train_idx].numpy()), dtype=torch.float32)
        Xn_radio_val   = torch.tensor(radio_scaler.transform(X_radio_all[val_idx].numpy()), dtype=torch.float32)

        Xc_train = X_cat_all[train_idx]
        yt_train = y_time_all[train_idx]; ye_train = y_event_all[train_idx]

        Xc_val   = X_cat_all[val_idx].to(device, non_blocking=True)
        yt_val   = y_time_all[val_idx].to(device, non_blocking=True)
        ye_val   = y_event_all[val_idx].to(device, non_blocking=True)

        train_ds = TensorDataset(
            Xc_train,
            Xn_clin_train,
            Xn_radio_train,
            yt_train,
            ye_train
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=P["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            persistent_workers=True
        )

        model = FusionSurvivalModel(
            categories=categories,
            num_cont_clin=len(NUM_COLS_CLIN),
            num_cont_radio=len(RADIO_COLS),
            dim=P["dim"], depth=P["depth"], heads=P["heads"],
            attn_dropout=P["attn_dropout"], ff_dropout=P["ff_dropout"],
            vae_hidden=P["vae_hidden"], vae_latent=P["vae_latent"]
        ).to(device)

        criterion = DeepHitLoss(P["ranking_weight"], P["ranking_scale"])
        optimizer = optim.Adam(model.parameters(), lr=P["lr"])

        best_fold = -1.0
        no_imp = 0

        for epoch in range(1, MAX_EPOCHS+1):
            model.train()
            run_loss = 0.0; batches = 0

            for Xc_b, Xnclin_b, Xnrad_b, yt_b, ye_b in train_loader:
                if ye_b.sum().item() == 0:
                    continue
                Xc_b     = Xc_b.to(device, non_blocking=True)
                Xnclin_b = Xnclin_b.to(device, non_blocking=True)
                Xnrad_b  = Xnrad_b.to(device, non_blocking=True)
                yt_b     = yt_b.to(device, non_blocking=True)
                ye_b     = ye_b.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    risk, z, zc, zr, x_rec, mu, logvar = model(Xc_b, Xnclin_b, Xnrad_b, return_all=True)

                    # VAE loss on the SAME embeddings used in forward (balance already applied in model)
                    zcat = torch.cat([zc, zr], dim=1)  # (B, 384)
                    recon_l, kl_l = vae_loss(zcat, x_rec, mu, logvar)
                    vae_total = recon_l + P["vae_beta"] * kl_l

                    main_loss = criterion(risk, yt_b, ye_b)
                    contr_l = contrastive_loss(z, yt_b, ye_b) if LAMBDA_CONTRAST > 0 else torch.tensor(0.0, device=device)
                    loss = main_loss + vae_total + LAMBDA_CONTRAST * contr_l

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                run_loss += float(loss.detach())
                batches += 1

            # ---- validation ----
            model.eval()
            with torch.no_grad():
                Xn_clin_v  = Xn_clin_val.to(device, non_blocking=True)
                Xn_radio_v = Xn_radio_val.to(device, non_blocking=True)
                risk_val   = model(Xc_val, Xn_clin_v, Xn_radio_v)
            cidx = concordance_index(
                yt_val.cpu().numpy(),
                -risk_val.cpu().numpy(),
                ye_val.cpu().numpy()
            )
            print(f"    Epoch {epoch} | loss={run_loss/max(batches,1):.4f} | C={cidx:.4f} | VAE(recon,KL)=({recon_l.item():.4f},{kl_l.item():.4f})")

            if cidx > best_fold:
                best_fold = cidx; no_imp = 0
            else:
                no_imp += 1
                if no_imp >= ES_PATIENCE:
                    print(f"    Early stop @ epoch {epoch}")
                    break

        fold_c.append(best_fold)

    mean_c = float(np.mean(fold_c))
    results.append({"params": P.copy(), "folds": fold_c, "mean_cindex": mean_c})
    print(f"=== Mean C-index: {mean_c:.4f} ===")

# -------------------------
# Summarize & save
# -------------------------
results_sorted = sorted(results, key=lambda r: r["mean_cindex"], reverse=True)
print("\nBest C-index:", results_sorted[0]["mean_cindex"])
print("Best Params:", results_sorted[0]["params"])

with open("fusion_grid_results.txt", "w") as f:
    f.write("=== All configs sorted by mean C-index ===\n")
    for r in results_sorted:
        f.write(f"C={r['mean_cindex']:.4f} | folds={['%.3f' % s for s in r['folds']]} | params={r['params']}\n")
    f.write("\nBest C-index: %.4f\n" % results_sorted[0]["mean_cindex"])
    f.write("Best Params: %s\n" % str(results_sorted[0]["params"]))
