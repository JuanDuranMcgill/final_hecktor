#!/usr/bin/env python3
# train_and_save_task2.py
# One-shot: extract PET radiomics -> prepare data -> train late-fusion FTTransformer -> save model + preprocessors

import os, sys, glob, argparse, pickle, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from concurrent.futures import ProcessPoolExecutor, as_completed
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from torch import amp

# --------------------------
# Try to import FTTransformer
# --------------------------
try:
    from tab_transformer_pytorch import FTTransformer
except Exception:
    # fallback to your local clone path (adjust if needed)
    LOCAL_TABTX = '/Data/Juan/HECKTOR/HECKTOR2025/Task2/tab-transformer-pytorch'
    if os.path.isdir(LOCAL_TABTX) and LOCAL_TABTX not in sys.path:
        sys.path.append(LOCAL_TABTX)
    from tab_transformer_pytorch import FTTransformer

# --------------------------
# Radiomics extraction bits
# --------------------------
import SimpleITK as sitk
from radiomics import featureextractor

SUV_CAP = 20.0
GAUSS_SIGMA = 1.0
KEEP_COMPONENTS = 3
OUT_RAD_CSV = "radiomics_pet_union.csv"
N_WORKERS_DEFAULT = 6

def _find_one(pattern):
    hits = glob.glob(pattern)
    if not hits:
        raise FileNotFoundError(f"No match for {pattern}")
    return hits[0]

def _build_union_mask_from_pet(pet_img):
    """40% of SUVmax thresholding in PET space + keep top components."""
    pet = sitk.Cast(pet_img, sitk.sitkFloat32)
    pet = sitk.Clamp(pet, lowerBound=0.0, upperBound=SUV_CAP)
    if GAUSS_SIGMA > 0:
        pet = sitk.SmoothingRecursiveGaussian(pet, GAUSS_SIGMA)

    arr = sitk.GetArrayFromImage(pet)
    suvmax = float(np.max(arr)) if arr.size > 0 else 0.0
    thr = 0.40 * max(suvmax, 1e-6)

    mask = pet > thr
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(cc)
    labels_sorted = sorted(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l), reverse=True)

    keep = sitk.Image(mask.GetSize(), sitk.sitkUInt8); keep.CopyInformation(mask)
    for lbl in labels_sorted[:KEEP_COMPONENTS]:
        keep = keep | sitk.Cast(cc == lbl, sitk.sitkUInt8)

    keep = sitk.BinaryMorphologicalClosing(keep, [1,1,1])
    return sitk.Cast(keep > 0, sitk.sitkUInt8)

def _clean_feats(d):
    out = {}
    for k, v in d.items():
        if isinstance(k, str) and "diagnostics" in k.lower():
            continue
        try:
            import numpy as _np
            if isinstance(v, (_np.floating, _np.integer)):
                v = v.item()
        except Exception:
            pass
        out[k] = v
    return out

def _make_pet_extractor():
    # Original image; include firstorder + shape + textures (glcm, glrlm, glszm, gldm, ngtdm)
    cfg = dict(
        imageType={"Original": {}},
        setting={
            "resampledPixelSpacing": [3, 3, 3],      # coarser for speed
            "interpolator": "sitkBSpline",
            "padDistance": 5,
            "binWidth": 0.8,
            "resegmentRange": [0, 20],
            "force2D": False
        },
        featureClass={
            "firstorder": {},
            "shape": {},
            "glcm": {},
            "glrlm": {},
            "glszm": {},
            "gldm": {},
            "ngtdm": {}
        }
    )
    return featureextractor.RadiomicsFeatureExtractor(**cfg)

def _process_case(root, case):
    # Make SimpleITK single-threaded per process; we parallelize across cases
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        cdir = os.path.join(root, case)
        pet_path = _find_one(os.path.join(cdir, "*__PT.nii.gz"))
        pet_img  = sitk.ReadImage(pet_path)

        mask_pet = _build_union_mask_from_pet(pet_img)

        # Extract PET features
        ext = _make_pet_extractor()
        feats = _clean_feats(ext.execute(pet_img, mask_pet, label=1))

        row = {"case_id": case}
        row.update({f"PET_{k}": v for k, v in feats.items()})
        return case, row, None
    except Exception as e:
        return case, None, str(e)

def extract_pet_radiomics(images_root, n_workers=N_WORKERS_DEFAULT, out_csv=OUT_RAD_CSV):
    root = os.path.abspath(images_root)
    cases = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    rows, errs = [], []

    with ProcessPoolExecutor(max_workers=max(1, n_workers)) as ex:
        futures = {ex.submit(_process_case, root, c): c for c in cases}
        for fut in as_completed(futures):
            case = futures[fut]
            c, row, err = fut.result()
            if err:
                print(f"[err] {case}: {err}")
                errs.append((case, err))
            else:
                print(f"[ok]  {case}")
                rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        cols = ["case_id"] + [c for c in df.columns if c != "case_id"]
        df = df[cols]
    out_path = os.path.join(os.getcwd(), out_csv)
    df.to_csv(out_path, index=False)
    print(f"[radiomics] wrote {out_path} with shape {df.shape} | workers={n_workers}")
    if errs:
        print(f"[radiomics] {len(errs)} cases failed")
    return out_path

# --------------------------
# Training bits
# --------------------------
class DeepHitLoss(nn.Module):
    def __init__(self, ranking_weight=0.2, ranking_scale=1.0):
        super().__init__()
        self.rw = ranking_weight
        self.rs = ranking_scale
    def forward(self, risk, t, e):
        dtype = risk.dtype
        r = risk.float().view(-1)
        t = t.float().view(-1)
        e = e.float().view(-1)
        if e.sum() == 0:
            return torch.tensor(0.01, device=r.device, dtype=dtype)
        order = torch.argsort(t)
        r_ord = r[order]
        e_ord = e[order] > 0.5
        rev = torch.logcumsumexp(r_ord.flip(0), dim=0)
        lse = rev.flip(0)
        ll = (r_ord[e_ord] - lse[e_ord]).mean() if e_ord.any() else r.new_zeros(())
        lik = -ll
        ti = t[:, None]; tj = t[None, :]
        ei = e[:, None]; ej = e[None, :]
        m1 = (ei == 1) & (ti < tj); m2 = (ej == 1) & (tj < ti)
        if m1.any() or m2.any():
            diff = r[None, :] - r[:, None]
            r1 = torch.exp(self.rs * diff)[m1].sum() if m1.any() else r.new_zeros(())
            r2 = torch.exp(self.rs * (-diff))[m2].sum() if m2.any() else r.new_zeros(())
            cnt = (m1.sum() + m2.sum()).clamp_min(1)
            rank = (r1 + r2) / cnt
        else:
            rank = r.new_zeros(())
        return (lik + self.rw * rank).to(dtype)

def per_center_standardize_all(X_radio_np, centers_np):
    """Fit per-center mean/std on ALL data (since we're training on full set) and return standardized + stats."""
    X = X_radio_np.copy()
    centers = centers_np.copy()
    c_mean, c_std = {}, {}
    for c in np.unique(centers):
        idx = centers == c
        mu = X[idx].mean(axis=0, keepdims=True)
        sd = X[idx].std(axis=0, ddof=0, keepdims=True).clip(min=1e-8)
        c_mean[int(c)] = mu
        c_std[int(c)] = sd
        X[idx] = (X[idx] - mu) / sd
    # Global fallback for unseen centers at inference
    g_mean = X_radio_np.mean(axis=0, keepdims=True)
    g_std  = X_radio_np.std(axis=0, ddof=0, keepdims=True).clip(min=1e-8)
    return X, {"center_mean": c_mean, "center_std": c_std, "global_mean": g_mean, "global_std": g_std}

class LateFusionSurv(nn.Module):
    def __init__(self, categories, n_num_clin, n_num_radio,
                 dim=192, depth=6, heads=8, attn_dropout=0.1, ff_dropout=0.1):
        super().__init__()
        self.ft_clin = FTTransformer(categories=categories, num_continuous=n_num_clin,
                                     dim=dim, depth=depth, heads=heads,
                                     attn_dropout=attn_dropout, ff_dropout=ff_dropout)
        self.ft_radio = FTTransformer(categories=[], num_continuous=n_num_radio,
                                      dim=dim, depth=depth, heads=heads,
                                      attn_dropout=attn_dropout, ff_dropout=ff_dropout)
        self.ln_c = nn.LayerNorm(dim); self.ln_r = nn.LayerNorm(dim)
        self.head_clin  = nn.Linear(dim, 1)
        self.head_radio = nn.Linear(dim, 1)
        self.head_joint = nn.Sequential(nn.Linear(dim*2, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
        self.gate = nn.Parameter(torch.tensor(0.0))  # α = sigmoid(gate)
    def forward(self, x_cat, x_num_c, x_num_r):
        zc = self.ft_clin(x_cat, x_num_c, return_embedding=True)
        B = x_num_r.size(0)
        empty = torch.empty(B, 0, dtype=torch.long, device=x_num_r.device)
        zr = self.ft_radio(empty, x_num_r, return_embedding=True)
        zc = nn.functional.normalize(self.ln_c(zc), p=2, dim=1)
        zr = nn.functional.normalize(self.ln_r(zr), p=2, dim=1)
        rc = self.head_clin(zc).squeeze(-1)
        rr = self.head_radio(zr).squeeze(-1)
        alpha = torch.sigmoid(self.gate)
        r_joint = self.head_joint(torch.cat([zc, zr], dim=1)).squeeze(-1)
        risk = alpha*rr + (1-alpha)*rc + r_joint
        return risk

def train_full_and_save(images_root, clin_csv, out_model, out_preproc, workers=N_WORKERS_DEFAULT):
    # 1) Extract PET radiomics (writes radiomics_pet_union.csv locally)
    rad_csv_path = extract_pet_radiomics(images_root, n_workers=workers, out_csv=OUT_RAD_CSV)

    # 2) Load data
    df_clin = pd.read_csv(clin_csv, dtype={"PatientID": str})
    df_rad  = pd.read_csv(rad_csv_path).rename(columns={"case_id":"PatientID"})
    df = df_clin.merge(df_rad, on="PatientID", how="inner")
    print(f"[merge] patients after merge: {len(df)}")

    # Columns
    TIME_COL, EVENT_COL = "RFS", "Relapse"
    NUM_CLIN = ["Age"]  # leanest clinical numeric (no tumor volumes)
    CAT_CLIN = ["CenterID","Gender","Tobacco Consumption","Alcohol Consumption",
                "Performance Status","Treatment","M-stage"]
    RAD_COLS = [c for c in df.columns if c.startswith("PET_")]
    assert len(RAD_COLS) > 0, "No PET_* radiomics columns found"

    # Encode categoricals and remember category levels
    cat_levels = {}
    for c in CAT_CLIN:
        cats = pd.Categorical(df[c].fillna("Unknown"))
        cat_levels[c] = list(cats.categories)  # save order
        df[c] = cats.codes.astype(np.int64)

    # Numeric imputes
    for c in NUM_CLIN:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median())

    # Radiomics numeric + median impute
    for c in RAD_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[RAD_COLS] = df[RAD_COLS].fillna(df[RAD_COLS].median())

    # Tensors (raw)
    X_cat_all   = torch.tensor(df[CAT_CLIN].values, dtype=torch.long)
    X_num_all   = torch.tensor(df[NUM_CLIN].values, dtype=torch.float32)
    X_radio_all = df[RAD_COLS].values.astype(np.float32)   # keep as np for per-center std
    y_time_all  = torch.tensor(pd.to_numeric(df[TIME_COL], errors="coerce").fillna(0).values, dtype=torch.float32)
    y_event_all = torch.tensor(pd.to_numeric(df[EVENT_COL], errors="coerce").fillna(0).values, dtype=torch.float32)
    centers_all = df["CenterID"].values

    categories = [int(df[c].max() + 1) for c in CAT_CLIN]
    n_num_clin  = len(NUM_CLIN)
    n_num_radio = len(RAD_COLS)

    # 3) Preprocess: clinical z-score, radiomics per-center standardize (fit on all)
    sc_clin = StandardScaler().fit(X_num_all.numpy())
    Xn_clin = torch.tensor(sc_clin.transform(X_num_all.numpy()).astype(np.float32))
    Xr_std, center_stats = per_center_standardize_all(X_radio_all, centers_all)
    Xr_std = torch.tensor(Xr_std, dtype=torch.float32)

    # 4) Train on all data
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    ds = TensorDataset(X_cat_all, Xn_clin, Xr_std, y_time_all, y_event_all)
    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)

    model = LateFusionSurv(categories, n_num_clin, n_num_radio,
                           dim=192, depth=6, heads=8, attn_dropout=0.1, ff_dropout=0.1).to(device)
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = DeepHitLoss(ranking_weight=0.2, ranking_scale=1.0)
    scaler = amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    MAX_EPOCHS = 60
    for ep in range(1, MAX_EPOCHS+1):
        model.train(); run=0.0; nb=0
        for Xc_b, Xnc_b, Xnr_b, yt_b, ye_b in loader:
            if ye_b.sum().item() == 0:  # skip batches with no events
                continue
            Xc_b = Xc_b.to(device, non_blocking=True)
            Xnc_b = Xnc_b.to(device, non_blocking=True)
            Xnr_b = Xnr_b.to(device, non_blocking=True)
            yt_b = yt_b.to(device, non_blocking=True)
            ye_b = ye_b.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with amp.autocast("cuda", enabled=torch.cuda.is_available()):
                risk = model(Xc_b, Xnc_b, Xnr_b)
                loss = crit(risk, yt_b, ye_b)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run += float(loss.detach()); nb += 1

        # quick train C-index monitor (on full set)
        model.eval()
        with torch.no_grad():
            Xc_all = X_cat_all.to(device, non_blocking=True)
            Xn_all = Xn_clin.to(device, non_blocking=True)
            Xr_all = Xr_std.to(device, non_blocking=True)
            preds = model(Xc_all, Xn_all, Xr_all).detach().cpu().numpy()
        cidx = concordance_index(y_time_all.numpy(), -preds, y_event_all.numpy())
        print(f"[epoch {ep:02d}] loss={run/max(nb,1):.4f} | train C-index={cidx:.4f}")

    # 5) Save artifacts
    torch.save(model.state_dict(), out_model)
    print(f"[save] model -> {out_model}")

    preproc = {
        "num_cols": NUM_CLIN,
        "cat_cols": CAT_CLIN,
        "rad_cols": RAD_COLS,
        "cat_levels": cat_levels,  # for consistent encoding at inference
        "scaler_clin": sc_clin,    # StandardScaler instance
        "center_stats": {          # per-center radiomics stats
            "mean": {int(k): v.astype(np.float32) for k, v in center_stats["center_mean"].items()},
            "std":  {int(k): v.astype(np.float32) for k, v in center_stats["center_std"].items()},
            "global_mean": center_stats["global_mean"].astype(np.float32),
            "global_std":  center_stats["global_std"].astype(np.float32),
        },
        "model_params": {"dim":192,"depth":6,"heads":8,"attn_dropout":0.1,"ff_dropout":0.1}
    }
    with open(out_preproc, "wb") as f:
        pickle.dump(preproc, f)
    print(f"[save] preprocessors -> {out_preproc}")

def parse_args():
    ap = argparse.ArgumentParser(description="Train Task2 model on full data (extract PET radiomics -> train late fusion -> save)")
    ap.add_argument("--images", required=True, help="Path to Task 2 images root (folders with *__PT.nii.gz)")
    ap.add_argument("--clin_csv", required=True, help="Path to HECKTOR_2025_Training_Task_2.csv")
    ap.add_argument("--out_model", required=True, help="Output model weights .pt path")
    ap.add_argument("--out_preproc", required=True, help="Output preprocessors .pkl path")
    ap.add_argument("--workers", type=int, default=N_WORKERS_DEFAULT, help="Radiomics extraction parallel workers (default 6)")
    return ap.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train_full_and_save(args.images, args.clin_csv, args.out_model, args.out_preproc, workers=args.workers)

#python task2_train_final.py --images /Data/task_2/task_2/Task_2 --clin_csv /Data/task_2/task_2/HECKTOR_2025_Training_Task_2.csv --out_model trained_model.pt --out_preproc hecktor_cache_clinical_preprocessors.pkl