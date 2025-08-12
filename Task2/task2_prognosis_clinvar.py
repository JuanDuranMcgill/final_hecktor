#!/usr/bin/env python3
# task2_prognosis.py
import os, sys, json, pickle, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from torch import amp

# -------------- args --------------
def get_args():
    p = argparse.ArgumentParser(description="HECKTOR Task 2 - Train prognosis model (clinical + volumes)")
    p.add_argument("--data_csv", required=True, type=str,
                   help="Path to HECKTOR_2025_Training_Task_2.csv")
    p.add_argument("--vol_csv", required=True, type=str,
                   help="Path to tumor_volumes.csv (with PatientID, GTVp_mL, GTVn_mL, GTV_total_mL)")
    p.add_argument("--model_out", required=True, type=str,
                   help="Output .pkl path, e.g., clinvar_only.pkl")
    # model / train hyperparams
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--attn_dropout", type=float, default=0.1)
    p.add_argument("--ff_dropout", type=float, default=0.1)
    p.add_argument("--ranking_weight", type=float, default=0.2)
    p.add_argument("--ranking_scale", type=float, default=1.0)
    p.add_argument("--lambda_contrast", type=float, default=0.0)
    p.add_argument("--contrast_temp", type=float, default=0.07)
    p.add_argument("--contrast_time_sigma", type=float, default=650.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--cuda", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    # tab-transformer local path if needed
    p.add_argument("--tt_path", type=str, default="/Data/Juan/HECKTOR/HECKTOR2025/Task2/tab-transformer-pytorch")
    return p.parse_args()

# -------------- utils --------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# -------------- model --------------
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

# -------------- losses --------------
class DeepHitLoss(nn.Module):
    def __init__(self, ranking_weight=0.2, ranking_scale=1.0):
        super().__init__()
        self.ranking_weight = ranking_weight
        self.ranking_scale = ranking_scale

    def forward(self, risk_scores, survival_times, event_indicators):
        orig_dtype = risk_scores.dtype
        rs = risk_scores.float().view(-1)
        t  = survival_times.float().view(-1)
        e  = event_indicators.float().view(-1)

        if e.sum() == 0:
            return torch.tensor(0.01, device=rs.device).to(orig_dtype)

        order = torch.argsort(t)
        rs_ord = rs[order]
        e_ord  = e[order] > 0.5

        rev_lse = torch.logcumsumexp(rs_ord.flip(0), dim=0)
        lse_sfx = rev_lse.flip(0)

        if e_ord.any():
            ll = (rs_ord[e_ord] - lse_sfx[e_ord]).mean()
            likelihood_loss = -ll
        else:
            likelihood_loss = rs.new_zeros(())

        ti = t[:, None]; tj = t[None, :]
        ei = e[:, None]; ej = e[None, :]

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

        t = times.view(-1, 1)
        dt = torch.abs(t - t.t())
        w_time = torch.exp(-dt / max(self.time_sigma, 1e-6))

        e = (events > 0.5).float().view(-1, 1)
        valid = (e + e.t()) > 0

        w = w_time * valid
        w = w - torch.diag_embed(torch.diag(w))
        row_sum = w.sum(dim=1, keepdim=True).clamp_min(self.min_pairs)
        targets = w / row_sum

        logp = sim.log_softmax(dim=1)
        loss = -(targets * logp).sum(dim=1).mean()
        return loss

# -------------- training --------------
def train_full(Xc_cpu, Xn_cpu, yt_cpu, ye_cpu, categories, num_continuous, args, device):
    # DataLoader (CPU tensors; move to GPU inside loop)
    ds = TensorDataset(Xc_cpu, Xn_cpu, yt_cpu, ye_cpu)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)

    model = SurvivalModelClinical(
        categories=categories,
        num_continuous=num_continuous,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        attn_dropout=args.attn_dropout,
        ff_dropout=args.ff_dropout
    ).to(device)

    dh_loss = DeepHitLoss(ranking_weight=args.ranking_weight, ranking_scale=args.ranking_scale).to(device)
    contrast_loss = SurvivalInfoNCELoss(temp=args.contrast_temp, time_sigma=args.contrast_time_sigma).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = amp.GradScaler('cuda', enabled=torch.cuda.is_available())

    print("\nFTTransformer")
    print(f"\n[Train] dim={args.dim}, depth={args.depth}, heads={args.heads}, attn_drop={args.attn_dropout}, ff_drop={args.ff_dropout}")
    print(f"[Train] lr={args.lr}, wd={args.weight_decay}, bs={args.batch_size}, epochs={args.epochs}")
    print(f"[Train] ranking_w={args.ranking_weight}, ranking_scale={args.ranking_scale}, lambda_contrast={args.lambda_contrast}")

    best_loss = float("inf")
    no_improve = 0

    model.train()
    for epoch in range(1, args.epochs + 1):
        running, batches = 0.0, 0
        for Xc, Xn, yt, ye in dl:
            Xc = Xc.to(device, non_blocking=True)
            Xn = Xn.to(device, non_blocking=True)
            yt = yt.to(device, non_blocking=True)
            ye = ye.to(device, non_blocking=True)

            if ye.sum().item() == 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast('cuda', enabled=torch.cuda.is_available()):
                risk, emb = model(Xc, Xn, return_embedding=True)
                loss_main = dh_loss(risk, yt, ye)
                loss_aux  = contrast_loss(emb, yt, ye) if args.lambda_contrast > 0 else torch.tensor(0.0, device=device)
                loss = loss_main + args.lambda_contrast * loss_aux

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running += float(loss.detach())
            batches += 1

        avg_loss = running / max(batches, 1)
        print(f"Epoch {epoch}/{args.epochs} - Train Loss: {avg_loss:.4f}")

        # simple early stopping on train loss
        if avg_loss + 1e-6 < best_loss:
            best_loss = avg_loss
            no_improve = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # load best weights (by train loss)
    model.load_state_dict(best_state)
    return model

# -------------- main --------------
def main():
    args = get_args()
    set_seed(args.seed)

    # tab-transformer path (if module not installed)
    if args.tt_path and os.path.isdir(args.tt_path):
        sys.path.append(os.path.abspath(args.tt_path))

    device = torch.device(f"cuda:{args.cuda}" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    print(f"GPU: {torch.cuda.get_device_name(args.cuda) if torch.cuda.is_available() else 'CPU'}")

    # ---------------- data ----------------
    df = pd.read_csv(args.data_csv, dtype={"PatientID": str})

    vol_df = pd.read_csv(args.vol_csv, dtype={"PatientID": str})
    need = ["PatientID", "GTVp_mL", "GTVn_mL", "GTV_total_mL"]
    miss = [c for c in need if c not in vol_df.columns]
    if miss:
        raise ValueError(f"{args.vol_csv} missing columns: {miss}")
    for c in ["GTVp_mL", "GTVn_mL", "GTV_total_mL"]:
        vol_df[c] = pd.to_numeric(vol_df[c], errors="coerce")

    before = len(df)
    df = df.merge(vol_df[need], on="PatientID", how="inner")
    after = len(df)
    print(f"Merged volumes: kept {after}/{before} patients (dropped {before - after} without volumes).")

    for c in ["GTVp_mL", "GTVn_mL", "GTV_total_mL"]:
        df[c] = df[c].fillna(df[c].median())

    TIME_COL = "RFS"
    EVENT_COL = "Relapse"
    NUM_COLS = ["Age", "GTVp_mL", "GTVn_mL", "GTV_total_mL"]
    CAT_COLS = ["CenterID", "Gender", "Tobacco Consumption", "Alcohol Consumption",
                "Performance Status", "Treatment", "M-stage"]

    # encode categoricals ONCE
    for c in CAT_COLS:
        df[c] = pd.Categorical(df[c].fillna("Unknown"))
        df[c] = df[c].cat.codes.astype(np.int64)
    categories = [int(df[c].max() + 1) for c in CAT_COLS]
    num_continuous = len(NUM_COLS)

    # build CPU tensors
    Xc_cpu = torch.tensor(df[CAT_COLS].values, dtype=torch.long)            # CPU
    # scale nums on full train (since no CV)
    scaler_num = StandardScaler()
    Xn_scaled = scaler_num.fit_transform(df[NUM_COLS].values.astype(np.float32))
    Xn_cpu = torch.tensor(Xn_scaled, dtype=torch.float32)                   # CPU
    yt_cpu = torch.tensor(pd.to_numeric(df[TIME_COL], errors="coerce").fillna(0).values, dtype=torch.float32)  # CPU
    ye_cpu = torch.tensor(pd.to_numeric(df[EVENT_COL], errors="coerce").fillna(0).values, dtype=torch.float32) # CPU

    # ---------------- train ----------------
    model = train_full(
        Xc_cpu=Xc_cpu,
        Xn_cpu=Xn_cpu,
        yt_cpu=yt_cpu,
        ye_cpu=ye_cpu,
        categories=categories,
        num_continuous=num_continuous,
        args=args,
        device=device
    )

    # ---------------- save ----------------
    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "categories": categories,
        "num_continuous": num_continuous,
        "config": {
            "dim": args.dim,
            "depth": args.depth,
            "heads": args.heads,
            "attn_dropout": args.attn_dropout,
            "ff_dropout": args.ff_dropout,
            "ranking_weight": args.ranking_weight,
            "ranking_scale": args.ranking_scale,
            "lambda_contrast": args.lambda_contrast,
            "contrast_temp": args.contrast_temp,
            "contrast_time_sigma": args.contrast_time_sigma,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
        },
        "scaler_num": scaler_num,          # sklearn object (picklable)
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "time_col": "RFS",
        "event_col": "Relapse",
    }
    with open(args.model_out, "wb") as f:
        pickle.dump(payload, f)
    print(f"\nSaved model to: {args.model_out}")

if __name__ == "__main__":
    # safer multiprocessing start on some systems
    try:
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()


#how to use:

#python task2_prognosis_clinvar.py --data_csv /Data/task_2/task_2/HECKTOR_2025_Training_Task_2.csv --vol_csv tumor_volumes.csv --model_out clinvar_only.pkl --lambda_contrast 0.5