# train_fusion_radiomics_clin.py
# Two FTTransformers (clinical + radiomics) -> LN+L2 -> interactions -> per-sample gated late fusion
# Risk = α(x)*risk_radio + (1-α(x))*risk_clin + joint_head([zc, zr, |zc-zr|, zc*zr])

import os, sys, random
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

# ----- Repro
def set_seeds(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
set_seeds(42)

# ----- device & FTTransformer
sys.path.append(os.path.abspath('/Data/Juan/HECKTOR/HECKTOR2025/Task2/tab-transformer-pytorch'))
from tab_transformer_pytorch import FTTransformer
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
if hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")
print(f"Using device: {device}")

# ----- paths
CLIN_CSV = "/Data/task_2/task_2/HECKTOR_2025_Training_Task_2.csv"
VOLS_CSV = "tumor_volumes.csv"       # PatientID, GTVp_mL, GTVn_mL, GTV_total_mL
RADIO_CSV = "radiomics_pet_union.csv"  # case_id + PET_*

# ----- load clinical + volumes
df = pd.read_csv(CLIN_CSV, dtype={"PatientID": str})
vol_df = pd.read_csv(VOLS_CSV, dtype={"PatientID": str})
need = ["PatientID","GTVp_mL","GTVn_mL","GTV_total_mL"]
missing = [c for c in need if c not in vol_df.columns]
if missing:
    raise ValueError(f"tumor_volumes.csv missing columns: {missing}")
vol_df = vol_df[need].copy()
for c in need[1:]:
    vol_df[c] = pd.to_numeric(vol_df[c], errors="coerce")
df = df.merge(vol_df, on="PatientID", how="inner")

# ----- load radiomics & merge
rad = pd.read_csv(RADIO_CSV).rename(columns={"case_id":"PatientID"})
df = df.merge(rad, on="PatientID", how="inner")
print("N after merge:", len(df))

# ----- columns
TIME_COL, EVENT_COL = "RFS", "Relapse"
NUM_CLIN = ["Age","GTVp_mL","GTVn_mL","GTV_total_mL"]
CAT_CLIN = ["CenterID","Gender","Tobacco Consumption","Alcohol Consumption",
            "Performance Status","Treatment","M-stage"]
RAD_COLS = [c for c in df.columns if c.startswith("PET_")]
if not RAD_COLS:
    raise RuntimeError("No PET_* radiomics columns found!")

# ----- encode clinical cats & impute nums
for c in CAT_CLIN:
    df[c] = pd.Categorical(df[c].fillna("Unknown"))
    df[c] = df[c].cat.codes.astype(np.int64)
for c in NUM_CLIN:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median())

# radiomics -> numeric + median impute
for c in RAD_COLS: df[c] = pd.to_numeric(df[c], errors="coerce")
df[RAD_COLS] = df[RAD_COLS].fillna(df[RAD_COLS].median())

# ----- tensors (raw; we’ll scale per-fold)
X_cat_all   = torch.tensor(df[CAT_CLIN].values, dtype=torch.long)
X_num_all   = torch.tensor(df[NUM_CLIN].values, dtype=torch.float32)
X_radio_all = torch.tensor(df[RAD_COLS].values, dtype=torch.float32)
y_time_all  = torch.tensor(pd.to_numeric(df[TIME_COL], errors="coerce").fillna(0).values, dtype=torch.float32)
y_event_all = torch.tensor(pd.to_numeric(df[EVENT_COL], errors="coerce").fillna(0).values, dtype=torch.float32)
centers_all = df["CenterID"].values

categories   = [int(df[c].max()+1) for c in CAT_CLIN]
n_num_clin   = len(NUM_CLIN)
n_num_radio  = len(RAD_COLS)

# ----- splits
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
splits = list(skf.split(df, df[EVENT_COL].astype(int)))

# ----- DeepHit loss
class DeepHitLoss(nn.Module):
    def __init__(self, ranking_weight=0.2, ranking_scale=1.0):
        super().__init__()
        self.rw = ranking_weight; self.rs = ranking_scale
    def forward(self, risk, t, e):
        dtype = risk.dtype
        r = risk.float().view(-1); t=t.float().view(-1); e=e.float().view(-1)
        if e.sum()==0: return torch.tensor(0.01, device=r.device, dtype=dtype)
        order = torch.argsort(t); r_ord=r[order]; e_ord=(e[order]>0.5)
        rev = torch.logcumsumexp(r_ord.flip(0), dim=0); lse = rev.flip(0)
        ll = (r_ord[e_ord]-lse[e_ord]).mean() if e_ord.any() else r.new_zeros(())
        lik = -ll
        ti=t[:,None]; tj=t[None,:]; ei=e[:,None]; ej=e[None,:]
        m1=(ei==1)&(ti<tj); m2=(ej==1)&(tj<ti)
        if m1.any() or m2.any():
            diff=r[None,:]-r[:,None]
            r1=torch.exp(self.rs*diff)[m1].sum() if m1.any() else r.new_zeros(())
            r2=torch.exp(self.rs*(-diff))[m2].sum() if m2.any() else r.new_zeros(())
            cnt=(m1.sum()+m2.sum()).clamp_min(1)
            rank=(r1+r2)/cnt
        else:
            rank=r.new_zeros(())
        return (lik + self.rw*rank).to(dtype)

# ----- per-center standardize for radiomics (fit on train, apply to val)
def per_center_standardize(train_vals, val_vals, train_centers, val_centers):
    train = train_vals.copy(); val = val_vals.copy()
    g_mean = train.mean(axis=0, keepdims=True)
    g_std  = train.std(axis=0, ddof=0, keepdims=True).clip(min=1e-8)
    c_mean, c_std = {}, {}
    for c in np.unique(train_centers):
        idx = (train_centers==c)
        c_mean[int(c)] = train[idx].mean(axis=0, keepdims=True)
        c_std[int(c)]  = train[idx].std(axis=0, ddof=0, keepdims=True).clip(min=1e-8)
    for i,c in enumerate(train_centers):
        cm,cs = c_mean[int(c)], c_std[int(c)]
        train[i] = (train[i]-cm)/cs
    for i,c in enumerate(val_centers):
        cm,cs = (c_mean[int(c)], c_std[int(c)]) if int(c) in c_mean else (g_mean,g_std)
        val[i] = (val[i]-cm)/cs
    return train, val

# ----- Fusion model: per-sample gated late fusion with interactions
class LateFusionSurv(nn.Module):
    """
    Two FTTransformers -> LN+L2 -> per-sample gate α(x) from interactions
    Risk = α*R_radio + (1-α)*R_clin + Joint([zc, zr, |zc-zr|, zc*zr])
    """
    def __init__(self, categories, n_num_clin, n_num_radio,
                 dim=192, depth=6, heads=8, attn_dropout=0.1, ff_dropout=0.1):
        super().__init__()
        self.ft_clin = FTTransformer(
            categories=categories, num_continuous=n_num_clin,
            dim=dim, depth=depth, heads=heads,
            attn_dropout=attn_dropout, ff_dropout=ff_dropout
        )
        self.ft_radio = FTTransformer(
            categories=[], num_continuous=n_num_radio,
            dim=dim, depth=depth, heads=heads,
            attn_dropout=attn_dropout, ff_dropout=ff_dropout
        )
        self.ln_c = nn.LayerNorm(dim); self.ln_r = nn.LayerNorm(dim)

        self.head_clin  = nn.Linear(dim, 1)
        self.head_radio = nn.Linear(dim, 1)

        gate_in = dim * 4
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )
        self.gate_temp = nn.Parameter(torch.tensor(1.0))  # temperature

        self.joint_head = nn.Sequential(
            nn.Linear(gate_in, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )

    def forward(self, x_cat, x_num_c, x_num_r):
        # embeddings
        zc = self.ft_clin(x_cat, x_num_c, return_embedding=True)   # (B, dim)
        B  = x_num_r.size(0)
        empty = torch.empty(B, 0, dtype=torch.long, device=x_num_r.device)
        zr = self.ft_radio(empty, x_num_r, return_embedding=True)  # (B, dim)

        # balance scales
        zc = nn.functional.normalize(self.ln_c(zc), p=2, dim=1)
        zr = nn.functional.normalize(self.ln_r(zr), p=2, dim=1)

        # interactions
        diff = torch.abs(zc - zr)
        prod = zc * zr
        inter = torch.cat([zc, zr, diff, prod], dim=1)   # (B, 4*dim)

        # per-sample α in (0,1)
        alpha = torch.sigmoid(self.gate_mlp(inter) / self.gate_temp).squeeze(-1)  # (B,)

        # branch risks + joint residual
        rc = self.head_clin(zc).squeeze(-1)
        rr = self.head_radio(zr).squeeze(-1)
        rj = self.joint_head(inter).squeeze(-1)

        # final risk
        risk = alpha * rr + (1 - alpha) * rc + rj
        return risk

# ----- grid (FT params match clinvars)
param_grid = {
    "dim":[192], "depth":[6], "heads":[8],
    "attn_dropout":[0.1], "ff_dropout":[0.1],
    "lr":[3e-4], "batch_size":[64],
    "ranking_weight":[0.2], "ranking_scale":[1.0]
}
MAX_EPOCHS = 50
ES_PATIENCE = 15
criterion = DeepHitLoss()
scaler = amp.GradScaler('cuda', enabled=torch.cuda.is_available())
results=[]

for P_vals in product(*param_grid.values()):
    P = dict(zip(param_grid.keys(), P_vals))
    print("\nParams:", P)
    fold_scores=[]

    for f,(tr,va) in enumerate(splits,1):
        # clinical z-score
        sc_clin = StandardScaler()
        Xn_c_tr = sc_clin.fit_transform(X_num_all[tr].numpy())
        Xn_c_va = sc_clin.transform(X_num_all[va].numpy())

        # radiomics per-center z using train stats
        Xr_tr_np, Xr_va_np = per_center_standardize(
            X_radio_all[tr].numpy(), X_radio_all[va].numpy(),
            centers_all[tr], centers_all[va]
        )

        # tensors
        Xc_tr = X_cat_all[tr]
        yt_tr, ye_tr = y_time_all[tr], y_event_all[tr]
        ds = TensorDataset(
            Xc_tr,
            torch.tensor(Xn_c_tr, dtype=torch.float32),
            torch.tensor(Xr_tr_np, dtype=torch.float32),
            yt_tr, ye_tr
        )
        loader = DataLoader(ds, batch_size=P["batch_size"], shuffle=True,
                            num_workers=4, pin_memory=True, persistent_workers=True)

        model = LateFusionSurv(
            categories=categories,
            n_num_clin=n_num_clin,
            n_num_radio=n_num_radio,
            dim=P["dim"], depth=P["depth"], heads=P["heads"],
            attn_dropout=P["attn_dropout"], ff_dropout=P["ff_dropout"]
        ).to(device)

        opt = optim.AdamW(model.parameters(), lr=P["lr"], weight_decay=1e-4)

        # val tensors
        Xc_va = X_cat_all[va].to(device, non_blocking=True)
        Xn_c_va = torch.tensor(Xn_c_va, dtype=torch.float32).to(device, non_blocking=True)
        Xr_va   = torch.tensor(Xr_va_np, dtype=torch.float32).to(device, non_blocking=True)
        yt_va   = y_time_all[va].to(device, non_blocking=True)
        ye_va   = y_event_all[va].to(device, non_blocking=True)

        best=-1.0; no_imp=0
        for ep in range(1, MAX_EPOCHS+1):
            model.train(); run=0.0; nb=0
            for Xc_b, Xnc_b, Xnr_b, yt_b, ye_b in loader:
                if ye_b.sum().item()==0: continue
                Xc_b=Xc_b.to(device, non_blocking=True)
                Xnc_b=Xnc_b.to(device, non_blocking=True)
                Xnr_b=Xnr_b.to(device, non_blocking=True)
                yt_b=yt_b.to(device, non_blocking=True)
                ye_b=ye_b.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    risk = model(Xc_b, Xnc_b, Xnr_b)
                    loss = criterion(risk, yt_b, ye_b)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                run += float(loss.detach()); nb += 1

            model.eval()
            with torch.no_grad():
                rv = model(Xc_va, Xn_c_va, Xr_va)
            cidx = concordance_index(yt_va.cpu().numpy(), -rv.cpu().numpy(), ye_va.cpu().numpy())
            print(f"  Fold {f} Ep {ep:02d} | loss={run/max(nb,1):.4f} | C={cidx:.4f}")
            if cidx>best:
                best=cidx; no_imp=0
            else:
                no_imp+=1
                if no_imp>=ES_PATIENCE:
                    print("  Early stop"); break

        fold_scores.append(best)

    mean_c=float(np.mean(fold_scores))
    results.append({"params":P.copy(),"folds":fold_scores,"mean_cindex":mean_c})
    print(f"Mean C-index: {mean_c:.4f}")

res_sorted=sorted(results,key=lambda r:r["mean_cindex"], reverse=True)
print("\nBest C-index:", res_sorted[0]["mean_cindex"])
print("Best Params:", res_sorted[0]["params"])
with open("fusion_grid_results.txt","w") as f:
    f.write("=== Per-sample gated late fusion results ===\n")
    for r in res_sorted:
        f.write(f"C={r['mean_cindex']:.4f} | folds={['%.3f'%s for s in r['folds']]} | params={r['params']}\n")
