import os
import sys
import pandas as pd
import numpy as np
import torch
import csv 
import pickle
import random
import json
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from tqdm import tqdm
sys.path.append(os.path.abspath('/Data/Juan/HECKTOR/HECKTOR2025/Task2/tab-transformer-pytorch'))

import os
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
df = pd.read_csv("/Data/task_2/task_2/HECKTOR_2025_Training_Task_2.csv")

class SurvivalModel_clinical(nn.Module):
    def __init__(
        self,
        categories,
        num_continuous,
        dim=64,
        depth=6,
        heads=8,
        attn_dropout=0.3,
        ff_dropout=0.3
    ):
        super().__init__()
        from tab_transformer_pytorch import FTTransformer
        self.ft_transformer = FTTransformer(
            categories=categories,
            num_continuous=num_continuous,
            dim=dim,
            depth=depth,
            heads=heads,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout
        )
        self.survival_head = nn.Linear(dim, 1)

    def forward(self, x_cat, x_num):
        embeddings = self.ft_transformer(x_cat, x_num, return_embedding=True)
        return self.survival_head(embeddings).squeeze(-1)
    
class DeepHitLoss(nn.Module):
    """
    DeepHit-style loss combining likelihood and ranking components.
    """
    def __init__(self, ranking_weight=0.2, ranking_scale=1.0):
        super().__init__()
        self.ranking_weight = ranking_weight
        self.ranking_scale = ranking_scale

    def forward(self, risk_scores, survival_times, event_indicators):
        if event_indicators.sum() == 0:
            return torch.tensor(0.01, device=risk_scores.device, requires_grad=True)
        
        device = risk_scores.device
        batch_size = len(survival_times)
        
        # Likelihood component
        #sorted_indices = torch.argsort(survival_times, descending=True)
        sorted_indices = torch.argsort(survival_times)
        sorted_risk_scores = risk_scores[sorted_indices]
        sorted_events = event_indicators[sorted_indices]
        
        likelihood_loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        for i in range(batch_size):
            if sorted_events[i] == 1:
                risk_set_scores = sorted_risk_scores[i:]
                numerator = sorted_risk_scores[i]
                denominator = torch.logsumexp(risk_set_scores, dim=0)
                likelihood_loss = likelihood_loss + numerator - denominator
        
        likelihood_loss = -likelihood_loss / (event_indicators.sum() + 1e-8)
        
        # Ranking component
        ranking_loss = torch.tensor(0.0, device=device, requires_grad=True)
        pair_count = 0
        
        for i in range(batch_size):
            for j in range(i + 1, batch_size):
                if event_indicators[i] == 1 and survival_times[i] < survival_times[j]:
                    risk_difference = risk_scores[j] - risk_scores[i]
                    ranking_loss = ranking_loss + torch.exp(self.ranking_scale * risk_difference)
                    pair_count += 1
                elif event_indicators[j] == 1 and survival_times[j] < survival_times[i]:
                    risk_difference = risk_scores[i] - risk_scores[j]
                    ranking_loss = ranking_loss + torch.exp(self.ranking_scale * risk_difference)
                    pair_count += 1
        
        if pair_count > 0:
            ranking_loss = ranking_loss / pair_count
        
        return likelihood_loss + self.ranking_weight * ranking_loss

import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

# -------------------------
# 1) declare columns
# -------------------------
TIME_COL   = "RFS"
EVENT_COL  = "Relapse"

NUM_COLS   = ["Age"]  # keep numeric scalars here (can add more later)
CAT_COLS   = [
    "CenterID",
    "Gender",
    "Tobacco Consumption",
    "Alcohol Consumption",
    "Performance Status",
    "Treatment",
    "M-stage",
]

# -------------------------
# 2) helpers: fit/transform
# -------------------------
def build_cat_mappings(train_df: pd.DataFrame, cat_cols):
    """
    Build per-column vocab dicts with 0 reserved for 'Unknown'.
    Returns: {col: {value: id, ...}}, and a list of cardinalities per col.
    """
    mappings = {}
    cardinalities = []
    for col in cat_cols:
        # take train values, treat NaN as 'Unknown'
        vals = train_df[col].astype("object").where(train_df[col].notna(), "Unknown")
        uniq = pd.Index(vals.unique())
        # reserve 0 for 'Unknown'
        vocab = {"Unknown": 0}
        next_id = 1
        for v in uniq:
            if v == "Unknown":
                continue
            vocab[v] = next_id
            next_id += 1
        mappings[col] = vocab
        cardinalities.append(len(vocab))  # K per column
    return mappings, cardinalities

def encode_categoricals(df: pd.DataFrame, mappings: dict, cat_cols):
    """
    Map raw categorical values to integer IDs per column using fitted mappings.
    Unseen or NaN → 0 (Unknown).
    Returns: np.ndarray [N, C] (int64)
    """
    out = []
    for col in cat_cols:
        vocab = mappings[col]
        col_vals = df[col].astype("object").where(df[col].notna(), "Unknown")
        ids = col_vals.map(lambda v: vocab.get(v, 0)).astype(np.int64).to_numpy()
        out.append(ids)
    if len(out) == 0:
        return np.zeros((len(df), 0), dtype=np.int64)
    return np.stack(out, axis=1)

def fit_numeric_scaler(train_df: pd.DataFrame, num_cols):
    """
    Fit mean/std on train for each numeric column. Returns stats dict.
    """
    stats = {}
    for col in num_cols:
        col_train = pd.to_numeric(train_df[col], errors="coerce")
        mu = np.nanmean(col_train)
        sigma = np.nanstd(col_train)
        # avoid zero std
        if not np.isfinite(sigma) or sigma == 0:
            sigma = 1.0
        stats[col] = (mu, sigma)
    return stats

def transform_numericals(df: pd.DataFrame, stats: dict, num_cols):
    """
    Apply z-score using provided stats. NaNs → column mean before z.
    Returns: np.ndarray [N, D_num] (float32)
    """
    outs = []
    for col in num_cols:
        mu, sigma = stats[col]
        col_vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
        # impute NaN with mean
        mask = ~np.isfinite(col_vals)
        if mask.any():
            col_vals[mask] = np.float32(mu)
        z = (col_vals - np.float32(mu)) / np.float32(sigma)
        outs.append(z.astype(np.float32))
    if len(outs) == 0:
        return np.zeros((len(df), 0), dtype=np.float32)
    return np.stack(outs, axis=1).astype(np.float32)

# -------------------------
# 3) make tensors per fold
# -------------------------
def make_fold_tensors(df: pd.DataFrame, train_idx, val_idx):
    """
    Fit encoders/scaler on train split, transform both splits.
    Returns tensors for FTTransformer, plus categories list and ids (separately).
    """
    df_train = df.iloc[train_idx].copy()
    df_val   = df.iloc[val_idx].copy()

    # fit on train
    cat_maps, categories = build_cat_mappings(df_train, CAT_COLS)
    num_stats = fit_numeric_scaler(df_train, NUM_COLS)

    # transform to arrays
    X_cat_tr = encode_categoricals(df_train, cat_maps, CAT_COLS)
    X_num_tr = transform_numericals(df_train, num_stats, NUM_COLS)
    X_cat_va = encode_categoricals(df_val,   cat_maps, CAT_COLS)
    X_num_va = transform_numericals(df_val,   num_stats, NUM_COLS)

    # times/events
    t_tr = pd.to_numeric(df_train[TIME_COL],  errors="coerce").to_numpy(np.float32)
    e_tr = pd.to_numeric(df_train[EVENT_COL], errors="coerce").fillna(0).astype(bool).to_numpy()
    t_va = pd.to_numeric(df_val[TIME_COL],    errors="coerce").to_numpy(np.float32)
    e_va = pd.to_numeric(df_val[EVENT_COL],   errors="coerce").fillna(0).astype(bool).to_numpy()

    # tensors (no PatientID inside features)
    tensors = {
        "train": {
            "X_cat": torch.from_numpy(X_cat_tr).long(),
            "X_num": torch.from_numpy(X_num_tr).float(),
            "time":  torch.from_numpy(t_tr).float(),
            "event": torch.from_numpy(e_tr.astype(np.float32)).float(),  # for loss; cast to bool when scoring
        },
        "val": {
            "X_cat": torch.from_numpy(X_cat_va).long(),
            "X_num": torch.from_numpy(X_num_va).float(),
            "time":  torch.from_numpy(t_va).float(),
            "event": torch.from_numpy(e_va.astype(np.float32)).float(),
        },
        "meta": {
            "categories": categories,          # list[int] per categorical col
            "num_continuous": len(NUM_COLS),   # int
            "cat_cols": CAT_COLS,
            "num_cols": NUM_COLS,
            # keep ids OUT of features but return them for later JSON mapping
            "train_ids": df_train["PatientID"].tolist() if "PatientID" in df_train.columns else None,
            "val_ids":   df_val["PatientID"].tolist()   if "PatientID" in df_val.columns   else None,
            "cat_maps":  cat_maps,
            "num_stats": num_stats,
        }
    }
    return tensors

param_grid = {
    "dim": [64, 128],
    "depth": [4, 6],
    "heads": [4, 8],
    "attn_dropout": [0.1, 0.3],
    "ff_dropout": [0.1, 0.3],
    "ranking_weight": [0.1, 0.2, 0.3],
    "ranking_scale": [1.0],
    "lr": [1e-3, 3e-4],
    "batch_size":[64]
}


print(f"Using device: {device}")
print(f"Device name: {torch.cuda.get_device_name(device) if torch.cuda.is_available() else 'CPU'}")

from sklearn.model_selection import StratifiedKFold
from itertools import product
from torch.utils.data import TensorDataset, DataLoader

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

best_score = -1
best_params = None
results = []

for params in product(*param_grid.values()):
    param_dict = dict(zip(param_grid.keys(), params))
    print(f"\n=== Testing params: {param_dict} ===")
    cindex_scores = []

    # before StratifiedKFold loop, once:
    for c in CAT_COLS:
        df[c] = pd.Categorical(df[c].fillna("Unknown"))
        df[c] = df[c].cat.codes.astype(int)

    categories = [int(df[c].max() + 1) for c in CAT_COLS]  # use these for FTTransformer

    for fold_num, (train_idx, val_idx) in enumerate(skf.split(df, df[EVENT_COL].astype(int)), start=1):
        print(f"\n  Fold {fold_num}/{skf.get_n_splits()}")

        df_train, df_val = df.iloc[train_idx], df.iloc[val_idx]
        df_train = df_train.copy()
        df_val = df_val.copy()

        # Encode categorical features
        #for c in CAT_COLS:
        #    df_train[c] = df_train[c].astype('category').cat.codes
        #    df_val[c]   = df_val[c].astype('category').cat.codes

        # Convert to tensors
        X_cat_train = torch.tensor(df_train[CAT_COLS].values, dtype=torch.long)
        X_num_train = torch.tensor(df_train[NUM_COLS].values, dtype=torch.float32)
        y_time_train = torch.tensor(df_train[TIME_COL].values, dtype=torch.float32)
        y_event_train = torch.tensor(df_train[EVENT_COL].values, dtype=torch.float32)

        X_cat_val = torch.tensor(df_val[CAT_COLS].values, dtype=torch.long)
        X_num_val = torch.tensor(df_val[NUM_COLS].values, dtype=torch.float32)
        y_time_val = torch.tensor(df_val[TIME_COL].values, dtype=torch.float32)
        y_event_val = torch.tensor(df_val[EVENT_COL].values, dtype=torch.float32)

        # Create DataLoader for training
        train_dataset = TensorDataset(X_cat_train, X_num_train, y_time_train, y_event_train)
        train_loader = DataLoader(train_dataset, batch_size=param_dict["batch_size"], shuffle=True)

        categories = [df[c].nunique() for c in CAT_COLS]
        num_continuous = len(NUM_COLS)

        model = SurvivalModel_clinical(
            categories=categories,
            num_continuous=num_continuous,
            dim=param_dict["dim"],
            depth=param_dict["depth"],
            heads=param_dict["heads"],
            attn_dropout=param_dict["attn_dropout"],
            ff_dropout=param_dict["ff_dropout"]
        ).to(device)

        X_cat_val = X_cat_val.to(device)
        X_num_val = X_num_val.to(device)
        y_time_val = y_time_val.to(device)
        y_event_val = y_event_val.to(device)

        criterion = DeepHitLoss(
            ranking_weight=param_dict["ranking_weight"],
            ranking_scale=param_dict["ranking_scale"]
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=param_dict["lr"])

        # Training loop with batches
        for epoch in range(1, 21):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                Xc, Xn, yt, ye = [b.to(device) for b in batch]

                # Skip batch if it has no events
                if ye.sum().item() == 0:
                    continue

                optimizer.zero_grad()
                risk_scores = model(Xc, Xn)
                loss = criterion(risk_scores, yt, ye)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            print(f"    Epoch {epoch}/20 - Avg Loss: {running_loss / len(train_loader):.4f}")

        # Validation
        model.eval()
        with torch.no_grad():
            val_scores = model(X_cat_val, X_num_val)
        cindex = concordance_index(
            y_time_val.cpu().numpy(),
            -val_scores.cpu().numpy(),
            y_event_val.cpu().numpy()
        )
        print(f"  Fold {fold_num} C-index: {cindex:.4f}")
        cindex_scores.append(cindex)

    # ... inside the param loop, after cindex_scores is filled
    avg_cindex = np.mean(cindex_scores)
    print(f"=== Avg C-index for params: {avg_cindex:.4f} ===")

    # store BOTH mean and per-fold scores so you can inspect later
    results.append({
        "params": param_dict.copy(),
        "fold_scores": cindex_scores.copy(),
        "mean_cindex": float(avg_cindex)
    })

    if avg_cindex > best_score:
        best_score = avg_cindex
        best_params = param_dict
# sort best to worst
results_sorted = sorted(results, key=lambda r: r["mean_cindex"], reverse=True)

print("\n=== All configs sorted by mean C-index ===")
for r in results_sorted:
    print(f"C={r['mean_cindex']:.4f} | folds={['%.3f' % s for s in r['fold_scores']]} | params={r['params']}")

print("\nBest C-index:", results_sorted[0]["mean_cindex"])
print("Best Params:", results_sorted[0]["params"])

