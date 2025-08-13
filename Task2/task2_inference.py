#!/usr/bin/env python3
"""
HECKTOR 2025 - Task 2 inference
One-patient forward pass:
  - loads PET + EHR from /input
  - builds perc40 PET mask (union GTV) on-the-fly
  - extracts PET radiomics (first-order + shape)
  - encodes clinical features with cached preprocessors
  - runs Late-Fusion FTTransformer model
  - writes a single float to /output/rfs.json (anti-concordant risk)
"""

from __future__ import annotations
import os, json, pickle, glob
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import SimpleITK as sitk

# ------------------------
# Fixed I/O locations
# ------------------------
INPUT_DIR = Path("/input")
OUTPUT_DIR = Path("/output")

# where to find model + preprocessors inside the container
RESOURCE_CANDIDATES = [
    Path(os.environ.get("HECKTOR_RESOURCE_DIR", "/opt/model")),
    Path("/resources"),
    Path("resources"),
]

# ------------------------
# FT-Transformer backbone
# ------------------------
try:
    from tab_transformer_pytorch import FTTransformer
except Exception as e:
    raise RuntimeError("tab_transformer_pytorch must be installed in the container.") from e

# ------------------------
# Model (must match training)
# ------------------------
class LateFusionSurv(nn.Module):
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
        self.head_joint = nn.Sequential(
            nn.Linear(dim*2, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )
        self.gate = nn.Parameter(torch.tensor(0.0))  # α = sigmoid(g)

    @torch.no_grad()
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

# ------------------------
# Radiomics (PET, perc40)
# ------------------------
from radiomics import featureextractor as _fe  # ensure pyradiomics is installed

SUV_CAP = 20.0
GAUSS_SIGMA = 1.0
KEEP_COMPONENTS = 3

def _find_first(path: Path) -> Path:
    hits = []
    for ext in ("*.nii.gz","*.nii","*.mha","*.tif","*.tiff"):
        hits += glob.glob(str(path / ext))
    if not hits:
        raise FileNotFoundError(f"No image files found in {path}")
    return Path(hits[0])

def load_pet_image() -> sitk.Image:
    pet_dir = INPUT_DIR / "images" / "pet"
    return sitk.ReadImage(str(_find_first(pet_dir)))

def build_union_mask_from_pet(pet_img: sitk.Image) -> sitk.Image:
    pet = sitk.Cast(pet_img, sitk.sitkFloat32)
    pet = sitk.Clamp(pet, lowerBound=0.0, upperBound=SUV_CAP)
    if GAUSS_SIGMA > 0:
        pet = sitk.SmoothingRecursiveGaussian(pet, GAUSS_SIGMA)

    arr = sitk.GetArrayFromImage(pet)
    suvmax = float(np.max(arr)) if arr.size else 0.0
    thr = 0.40 * max(suvmax, 1e-6)  # 40% of SUVmax
    mask = pet > thr

    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(cc)
    labels = sorted(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l), reverse=True)
    keep = sitk.Image(mask.GetSize(), sitk.sitkUInt8); keep.CopyInformation(mask)
    for lbl in labels[:KEEP_COMPONENTS]:
        keep = keep | sitk.Cast(cc == lbl, sitk.sitkUInt8)
    keep = sitk.BinaryMorphologicalClosing(keep, [1,1,1])
    return sitk.Cast(keep>0, sitk.sitkUInt8)

def make_pet_extractor() -> _fe.RadiomicsFeatureExtractor:
    cfg = dict(
        imageType={"Original": {}},
        setting={
            "resampledPixelSpacing": [3, 3, 3],
            "interpolator": "sitkBSpline",
            "padDistance": 5,
            "binWidth": 0.8,
            "resegmentRange": [0, 20],
            "force2D": False
        },
        featureClass={"firstorder": {}, "shape": {}}
    )
    return _fe.RadiomicsFeatureExtractor(**cfg)

def clean_feats(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(k, str) and "diagnostics" in k.lower():
            continue
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        out[k] = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
    return out

# ------------------------
# Clinical helpers
# ------------------------
CLIN_CATS = [
    "CenterID", "Gender", "Tobacco Consumption", "Alcohol Consumption",
    "Performance Status", "Treatment", "M-stage"
]
CLIN_NUMS = ["Age"]

def load_ehr_json() -> dict:
    with open(INPUT_DIR / "ehr.json", "r") as f:
        return json.load(f)

def apply_cat_maps(ehr: dict, cat_maps: dict) -> np.ndarray:
    codes = []
    for col in CLIN_CATS:
        v = ehr.get(col, "Unknown")
        mapping = cat_maps.get(col, {})
        unk = mapping.get("__unknown__", 0)
        codes.append(int(mapping.get(str(v), mapping.get(v, unk))))
    return np.array(codes, dtype=np.int64)

def apply_age_scaler(ehr: dict, scaler) -> np.ndarray:
    age = float(ehr.get("Age", 0))
    if scaler is not None:
        age = scaler.transform(np.array([[age]], dtype=np.float32))[0,0]
    return np.array([age], dtype=np.float32)

def center_code_from_ehr(ehr: dict, cat_maps: dict) -> int:
    mapping = cat_maps.get("CenterID", {})
    unk = mapping.get("__unknown__", 0)
    v = ehr.get("CenterID", "Unknown")
    return int(mapping.get(str(v), mapping.get(v, unk)))

def standardize_radiomics_per_center(x_radio: np.ndarray, center_code: int, center_stats: dict) -> np.ndarray:
    # expects shapes: mean/std vectors for the radio feature order
    if not center_stats:
        return x_radio
    if str(center_code) in center_stats:
        mean = np.array(center_stats[str(center_code)]["mean"], dtype=np.float32)
        std  = np.array(center_stats[str(center_code)]["std"], dtype=np.float32)
    elif center_code in center_stats:
        mean = np.array(center_stats[center_code]["mean"], dtype=np.float32)
        std  = np.array(center_stats[center_code]["std"], dtype=np.float32)
    else:
        mean = np.array(center_stats.get("global_mean", np.zeros_like(x_radio)), dtype=np.float32)
        std  = np.array(center_stats.get("global_std",  np.ones_like(x_radio)), dtype=np.float32)
    std = np.clip(std, 1e-8, None)
    return (x_radio - mean) / std

# ------------------------
# Resource loading
# ------------------------
def find_resource(name: str) -> Path:
    for base in RESOURCE_CANDIDATES:
        p = base / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find resource {name} in {RESOURCE_CANDIDATES}")

def load_resources():
    model_path = find_resource("ensemble_model.pt")
    prep_path  = find_resource("hecktor_cache_clinical_preprocessors.pkl")

    with open(prep_path, "rb") as f:
        preps = pickle.load(f)
    # expected keys (as saved during training):
    # cat_maps, age_scaler, center_stats, radio_feature_order, categories_meta, n_num_radio
    cat_maps = preps.get("cat_maps", {})
    age_scaler = preps.get("age_scaler", None)
    center_stats = preps.get("center_stats", {})
    radio_feature_order = preps.get("radio_feature_order", None)
    categories_meta = preps.get("categories_meta", None)
    n_num_radio = preps.get("n_num_radio", None)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Build a dummy model to load weights
    if categories_meta is None:
        # fallback: infer number of categories from cat_maps maxima +1
        cats = [max([int(v) for k,v in m.items() if k != "__unknown__"], default=0) + 1 for m in (cat_maps.get(c, {}) for c in CLIN_CATS)]
    else:
        cats = categories_meta
    if n_num_radio is None and radio_feature_order is not None:
        n_num_radio = len(radio_feature_order)

    model = LateFusionSurv(categories=cats, n_num_clin=len(CLIN_NUMS), n_num_radio=n_num_radio).to(device)
    sd = torch.load(model_path, map_location=device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, device, cat_maps, age_scaler, center_stats, radio_feature_order

# ------------------------
# Main
# ------------------------
def run():
    # 1) Load resources
    model, device, cat_maps, age_scaler, center_stats, radio_order = load_resources()

    # 2) Load inputs
    ehr = load_ehr_json()
    pet_img = load_pet_image()
    mask = build_union_mask_from_pet(pet_img)

    # 3) Extract PET radiomics
    extractor = make_pet_extractor()
    feats = clean_feats(extractor.execute(pet_img, mask, label=1))
    # keep only the order used in training
    if radio_order is None:
        # conservative: take PET_* keys sorted
        radio_keys = sorted([k for k in feats.keys() if isinstance(k, str)])
    else:
        radio_keys = radio_order
    x_radio = np.array([float(feats[k]) for k in radio_keys], dtype=np.float32)

    # 4) Clinical encoding
    x_cat  = apply_cat_maps(ehr, cat_maps)              # (7,)
    x_age  = apply_age_scaler(ehr, age_scaler)          # (1,)
    center_code = center_code_from_ehr(ehr, cat_maps)

    # 5) Per-center standardize radiomics
    x_radio_std = standardize_radiomics_per_center(x_radio, center_code, center_stats)

    # 6) Torch tensors (batch=1)
    Xc = torch.tensor(x_cat[None, :], dtype=torch.long, device=device)
    Xn_c = torch.tensor(x_age[None, :], dtype=torch.float32, device=device)
    Xn_r = torch.tensor(x_radio_std[None, :], dtype=torch.float32, device=device)

    # 7) Forward
    with torch.no_grad():
        risk = model(Xc, Xn_c, Xn_r).squeeze().item()

    # 8) Write single-float JSON (anti-concordant risk)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "rfs.json", "w") as f:
        json.dump(float(risk), f, indent=2)

    return 0

if __name__ == "__main__":
    raise SystemExit(run())
