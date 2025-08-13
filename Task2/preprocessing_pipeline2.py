#!/usr/bin/env python3
"""
HECKTOR 2025 Preprocessing Pipeline (robust + CNN-ready)

Order (matches visualize_preprocessing2.py):
  0) Load raw CT/PET/(GT or seg or dummy)
  0.5) Align PET -> CT grid (spacing/origin/direction/size)
  1) Resample all to 1mm iso
  2) Reach target shape via: crop_pad | crop_resize | expand_bbox
  3) Normalize to [0,1]
  4) Early fusion (CT and PET weights configurable; defaults = 1,1)
  5) Optionally save arrays + summary (+ optional PNGs)

Optional outputs per patient (depending on flags):
  <out_dir>/<PID>/{PID}_ct.npy         (float32, normalized [0,1])      [save_modalities]
  <out_dir>/<PID>/{PID}_pet.npy        (float32, normalized [0,1])      [save_modalities]
  <out_dir>/<PID>/{PID}_fused.npy      (float32, [2,Z,Y,X], weighted)   [save_fused]
  <out_dir>/<PID>/{PID}_mask.npy       (uint8, [Z,Y,X])                 [save_mask]
  <out_dir>/<PID>/{PID}_summary.json   (stats)                          [save_summary]

CLI example (single patient):
  python preprocessing_pipeline.py \
    --data-dir /Data/.../Task_2/tester \
    --patient-id CHUM-001 \
    --out-dir ./preprocessed \
    --approach expand_bbox \
    --ct-weight 1 --pet-weight 1 \
    --no-save-all  # dry-run style, compute & return arrays but save nothing

Batch:
  python preprocessing_pipeline.py \
    --data-dir /Data/.../Task_2/tester \
    --all \
    --out-dir ./preprocessed_all
"""

from __future__ import annotations
import os, json, argparse, logging, time, sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import zoom

# non-interactive backend for servers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# project paths (adjust as needed)
sys.path += [
    "/Data/Yujing/HECKTOR2025/Hecktor2025/src",
    "/Data/Yujing/HECKTOR2025/Hecktor2025/outcome_pred/pre_processing",
    "/Data/Yujing/HECKTOR2025/Hecktor2025/src/preprocessing",
]

from connected_components_crop import crop_around_mask, sitk_crop, resample_volume
from normalization import CustomCTNormalization, CustomPETNormalization

log = logging.getLogger("preproc")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# ------------- config -------------

@dataclass
class PreprocConfig:
    target_shape: Tuple[int, int, int] = (176, 144, 176)  # (Z, Y, X)
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    margin_mm: float = 20.0
    approach: str = "expand_bbox"  # crop_pad | crop_resize | expand_bbox
    ct_weight: float = 0.15
    pet_weight: float = 0.85
    norm_search: Optional[List[str]] = None  # locations for normalization_constants.json
    use_gt_mask: bool = True
    enable_segmentation: bool = False
    enable_visualization: bool = False
    dtype_fused: str = "float32"
    dtype_mask: str = "uint8"
    # new granular save controls
    save_modalities: bool = True   # save {PID}_ct.npy and {PID}_pet.npy
    save_fused: bool = True        # save {PID}_fused.npy
    save_mask: bool = True         # save {PID}_mask.npy
    save_summary: bool = True      # save {PID}_summary.json

# ------------- env helpers -------------

_PAT_SUBDIR_GLOBS = ['CHUM*', 'CHUP*', 'CHUS*', 'HGJ*', 'HMR*', 'MDA*', 'USZ*']

def setup_nnunet_env():
    """Only called if segmentation is requested."""
    local_base = "/Data/Yujing/HECKTOR2025/Hecktor2025"
    docker_base = "/opt/algorithm"
    base = docker_base if os.path.exists(docker_base) else local_base
    os.environ.setdefault("nnUNet_results", f"{base}/nnUNet_results_submission")
    os.environ.setdefault("nnUNet_raw", f"{base}/nnUNet_raw")
    os.environ.setdefault("nnUNet_preprocessed", f"{base}/nnUNet_preprocessed")
    log.info(f"nnU-Net env -> results={os.environ['nnUNet_results']} raw={os.environ['nnUNet_raw']} preproc={os.environ['nnUNet_preprocessed']}")

def lazy_import_segmentator():
    setup_nnunet_env()
    from inference import Segmentator  # type: ignore
    return Segmentator

# ------------- PET->CT resampling -------------

def resample_pet_to_ct(pet: sitk.Image, ct: sitk.Image, interpolator=sitk.sitkBSpline) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ct)
    resampler.SetInterpolator(interpolator)
    resampler.SetOutputSpacing(ct.GetSpacing())
    resampler.SetOutputOrigin(ct.GetOrigin())
    resampler.SetOutputDirection(ct.GetDirection())
    resampler.SetSize(ct.GetSize())
    resampler.SetDefaultPixelValue(0)
    aligned = resampler.Execute(pet)
    return aligned

# ------------- robust file discovery -------------

def _glob_first(root: Path, pattern: str) -> Optional[Path]:
    hits = list(root.glob(pattern))
    return hits[0] if hits else None

def locate_patient_dir(data_root: Path, pid: str) -> Optional[Path]:
    cand = data_root / pid
    if cand.is_dir():
        return cand
    ct_flat = list(data_root.glob(f"{pid}*CT*.nii.gz"))
    pt_flat = list(data_root.glob(f"{pid}*PT*.nii.gz"))
    if ct_flat and pt_flat:
        return data_root
    for p in data_root.rglob(pid):
        if p.is_dir():
            return p
    return None

def find_files_anywhere(base: Path, pid: str) -> Tuple[Optional[Path], Optional[Path], Optional[Path]]:
    patterns_ct = [f"{pid}__CT.nii.gz", f"{pid}*CT*.nii.gz", f"{pid}*CT*.mha", f"*{pid}*CT*.nii.gz", f"*{pid}*CT*.mha"]
    patterns_pt = [f"{pid}__PT.nii.gz", f"{pid}*PT*.nii.gz", f"{pid}*PT*.mha", f"*{pid}*PT*.nii.gz", f"*{pid}*PT*.mha"]
    patterns_gt = [f"{pid}*GT*.nii.gz", f"{pid}*seg*.nii.gz", f"{pid}_seg.nii.gz", f"*{pid}*seg*.nii.gz"]

    def search(patterns):
        for pat in patterns:
            hit = _glob_first(base, pat)
            if hit: return hit
        for pat in patterns:
            hits = list(base.rglob(pat))
            if hits: return hits[0]
        return None

    return search(patterns_ct), search(patterns_pt), search(patterns_gt)

def diagnose_not_found(data_root: Path, pid: str):
    sample_patients = []
    for pat in _PAT_SUBDIR_GLOBS:
        sample_patients += [d.name for d in data_root.glob(pat) if d.is_dir()]
    sample_patients = sample_patients[:12]
    msg = [
        f"[{pid}] Could not find CT/PET under {data_root}",
        "Tips:",
        "  • Ensure --data-dir is the dataset root OR the patient folder itself.",
        "  • Expected files like '{pid}__CT.nii.gz' and '{pid}__PT.nii.gz'.",
        "  • If your patient is nested deeper, try pointing --data-dir to its parent.",
    ]
    if sample_patients:
        msg.append(f"  • Example detected patient dirs here: {sample_patients}")
    raise FileNotFoundError("\n".join(msg))

# ------------- small utils -------------

def to_array(img: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(img)  # (Z, Y, X)

def ensure_shape(v: np.ndarray, target: Tuple[int, int, int], mode: str = "constant") -> np.ndarray:
    out = v
    for d in range(3):
        cur, tar = out.shape[d], target[d]
        if cur > tar:
            s = (cur - tar) // 2; e = s + tar
            if d == 0: out = out[s:e, :, :]
            elif d == 1: out = out[:, s:e, :]
            else: out = out[:, :, s:e]
        elif cur < tar:
            pad = tar - cur; pb, pa = pad // 2, pad - pad // 2
            pads = [(0,0), (0,0), (0,0)]
            pads[d] = (pb, pa)
            out = np.pad(out, pads, mode=mode, constant_values=0 if mode=="constant" else None)
    return out

# ------------- approach implementations -------------

def approach_crop_pad(ct: sitk.Image, pet: sitk.Image, mask: sitk.Image,
                      target: Tuple[int,int,int], margin_mm: float):
    cropped_mask, bbox = crop_around_mask(mask, margin_mm=margin_mm)
    c_ct = to_array(sitk_crop(ct, bbox))
    c_pt = to_array(sitk_crop(pet, bbox))
    c_ms = to_array(cropped_mask)
    return ensure_shape(c_ct, target, "constant"), ensure_shape(c_pt, target, "constant"), ensure_shape(c_ms, target, "constant")

def approach_crop_resize(ct: sitk.Image, pet: sitk.Image, mask: sitk.Image,
                         target: Tuple[int,int,int], margin_mm: float):
    cropped_mask, bbox = crop_around_mask(mask, margin_mm=margin_mm)
    c_ct = to_array(sitk_crop(ct, bbox))
    c_pt = to_array(sitk_crop(pet, bbox))
    c_ms = to_array(cropped_mask)
    zf = [target[0]/c_ct.shape[0], target[1]/c_ct.shape[1], target[2]/c_ct.shape[2]]
    r_ct = ensure_shape(zoom(c_ct, zf, order=1), target, "edge")
    r_pt = ensure_shape(zoom(c_pt, zf, order=1), target, "edge")
    r_ms = ensure_shape(zoom(c_ms, zf, order=0), target, "edge")
    return r_ct, r_pt, r_ms

def _expand_bbox_to_target(bbox: List[int], full_zyx: Tuple[int,int,int], target: Tuple[int,int,int]) -> List[int]:
    tbx = bbox[:]
    want_xyz = [target[2], target[1], target[0]]
    vol_xyz = [full_zyx[2], full_zyx[1], full_zyx[0]]
    for i in range(3):  # x,y,z
        cur = tbx[3+i]; need = want_xyz[i] - cur
        if need <= 0: continue
        before = need // 2; after = need - before
        new_min = max(0, tbx[i] - before)
        gained_before = tbx[i] - new_min
        remain = need - gained_before
        max_size = vol_xyz[i] - new_min
        new_size = min(max_size, cur + remain)
        tbx[i] = new_min; tbx[3+i] = new_size
        if tbx[3+i] < want_xyz[i]:
            deficit = want_xyz[i] - tbx[3+i]
            tbx[i] = max(0, tbx[i] - deficit)
            tbx[3+i] = want_xyz[i]
        if tbx[i] + tbx[3+i] > vol_xyz[i]:
            tbx[i] = max(0, vol_xyz[i] - tbx[3+i])
    return tbx

def approach_expand_bbox(ct: sitk.Image, pet: sitk.Image, mask: sitk.Image,
                         target: Tuple[int,int,int], margin_mm: float):
    _, bbox = crop_around_mask(mask, margin_mm=margin_mm)
    full_shape = to_array(ct).shape
    exp_bbox = _expand_bbox_to_target(bbox, full_shape, target)
    a_ct = ensure_shape(to_array(sitk_crop(ct, exp_bbox)), target, "edge")
    a_pt = ensure_shape(to_array(sitk_crop(pet, exp_bbox)), target, "edge")
    a_ms = ensure_shape(to_array(sitk_crop(mask, exp_bbox)), target, "edge")
    return a_ct, a_pt, a_ms

# ------------- normalization & fusion -------------

def load_norm_constants(search_paths: Optional[List[str]]) -> Dict:
    default = {
        "foreground_intensity_properties_per_channel": {
            "0": {"mean": 37.857, "std": 43.913, "custom_clip_min": -200.0, "custom_clip_max": 200.0},
            "1": {"mean": 6.359,  "std": 4.196,  "custom_clip_min": 0.0,    "custom_clip_max": 25.0}
        }
    }
    candidates = (search_paths or []) + [
        "normalization_constants.json",
        str((Path(__file__).resolve().parent / "normalization_constants.json")),
        str((Path(__file__).resolve().parent.parent / "normalization_constants.json")),
        "/opt/algorithm/normalization_constants.json",
    ]
    for p in candidates:
        try:
            pth = Path(p)
            if pth.exists():
                log.info(f"Using normalization constants: {pth}")
                return json.load(open(pth, "r"))
        except Exception:
            pass
    log.warning("No normalization_constants.json found; using defaults.")
    return default

def normalize_ct_pet(ct: np.ndarray, pet: np.ndarray, constants: Dict) -> Tuple[np.ndarray, np.ndarray]:
    ctp = constants["foreground_intensity_properties_per_channel"]["0"]
    ptp = constants["foreground_intensity_properties_per_channel"]["1"]
    return CustomCTNormalization(ctp).run(ct.copy()), CustomPETNormalization(ptp).run(pet.copy())

def fuse(ct01: np.ndarray, pet01: np.ndarray, w_ct: float, w_pet: float) -> np.ndarray:
    return np.stack([ct01 * w_ct, pet01 * w_pet], axis=0)

# ------------- segmentation & fallback -------------

def maybe_segment_mask(pid: str, ct: sitk.Image, pet: sitk.Image, out_dir: Path) -> Optional[sitk.Image]:
    try:
        Segmentator = lazy_import_segmentator()
    except Exception as e:
        log.warning(f"[{pid}] Segmentation unavailable: {e}")
        return None

    seg_path = out_dir / f"{pid}_seg.nii.gz"
    logits_path = out_dir / f"{pid}_logits.nii.gz"
    if seg_path.exists():
        try:
            return sitk.ReadImage(str(seg_path))
        except Exception:
            pass

    try:
        seg = Segmentator(folds=0, dataset_name="Dataset002_pet_ct_noMD", tile_step_size=0.5)
        pred_mask, logits, _ = seg.predict(image_ct=ct, image_pet=pet, preprocess=True, return_logits=True)
        # NOTE: we keep saving segmentation outputs only if out_dir exists (created when saving enabled or viz)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(pred_mask, str(seg_path), True)
            if logits is not None:
                sitk.WriteImage(logits, str(logits_path), True)
            log.info(f"[{pid}] Saved segmentation at {seg_path}")
        except Exception:
            pass
        return pred_mask
    except Exception as e:
        log.warning(f"[{pid}] Segmentation failed: {e}")
        return None

def dummy_mask_like(img: sitk.Image) -> sitk.Image:
    arr = sitk.GetArrayFromImage(img); m = np.zeros_like(arr, dtype=np.uint8)
    zc, yc, xc = [d // 2 for d in arr.shape]
    m[zc-10:zc+10, yc-20:yc+20, xc-20:xc+20] = 1
    M = sitk.GetImageFromArray(m); M.CopyInformation(img); return M

# ------------- visualization (optional) -------------

def create_fused_image_visualization(fused, mask, pid, out_dir: Path, approach: str):
    z_mid = fused.shape[1] // 2; y_mid = fused.shape[2] // 2; x_mid = fused.shape[3] // 2
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Fused Image Visualization - {pid} ({approach})  shape={fused.shape}', fontsize=16)
    im1 = axes[0,0].imshow(fused[0, z_mid], cmap='gray'); axes[0,0].axis('off'); plt.colorbar(im1, ax=axes[0,0])
    im2 = axes[0,1].imshow(fused[0, :, y_mid], cmap='gray'); axes[0,1].axis('off'); plt.colorbar(im2, ax=axes[0,1])
    im3 = axes[0,2].imshow(fused[0, :, :, x_mid], cmap='gray'); axes[0,2].axis('off'); plt.colorbar(im3, ax=axes[0,2])
    im4 = axes[1,0].imshow(fused[1, z_mid], cmap='hot'); axes[1,0].axis('off'); plt.colorbar(im4, ax=axes[1,0])
    im5 = axes[1,1].imshow(fused[1, :, y_mid], cmap='hot'); axes[1,1].axis('off'); plt.colorbar(im5, ax=axes[1,1])
    im6 = axes[1,2].imshow(fused[1, :, :, x_mid], cmap='hot'); axes[1,2].axis('off'); plt.colorbar(im6, ax=axes[1,2])
    for i in range(2):
        for j in range(3):
            if j==0: ms = mask[z_mid]
            elif j==1: ms = mask[:, y_mid]
            else: ms = mask[:, :, x_mid]
            if np.any(ms==1): axes[i,j].contour((ms==1).astype(float), [0.5], colors='red', lw=2)
            if np.any(ms==2): axes[i,j].contour((ms==2).astype(float), [0.5], colors='cyan', lw=2)
    out_png = out_dir / f"{pid}_fused_image_visualization_{approach}.png"
    plt.tight_layout(); plt.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close()
    log.info(f"[{pid}] Visualization saved: {out_png}")

# ------------- main pipeline -------------

def preprocess_patient(data_root: Path, out_dir: Path, patient_id: str, cfg: PreprocConfig):
    """
    Returns (fused_np, mask_np, summary_dict). Saving is controlled by cfg.save_* flags.
    """
    need_any_saves = any([cfg.save_modalities, cfg.save_fused, cfg.save_mask, cfg.save_summary, cfg.enable_visualization])
    if need_any_saves:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Step 0: find & load files robustly
    log.info(f"[{patient_id}] Step 0: locating files")
    pdir = locate_patient_dir(data_root, patient_id)
    if pdir is None:
        ct_p, pt_p, gt_p = find_files_anywhere(data_root, patient_id)
    else:
        ct_p, pt_p, gt_p = find_files_anywhere(pdir, patient_id)

    if ct_p is None or pt_p is None:
        diagnose_not_found(data_root, patient_id)

    ct = sitk.ReadImage(str(ct_p)); pet = sitk.ReadImage(str(pt_p))
    mask: Optional[sitk.Image] = sitk.ReadImage(str(gt_p)) if (gt_p and gt_p.exists()) else None
    log.info(f"[{patient_id}] CT: {ct_p.name}  PET: {pt_p.name}  GT: {gt_p.name if gt_p else 'None'}")

    # Step 0.5: PET->CT alignment
    log.info(f"[{patient_id}] Step 0.5: aligning PET→CT grid")
    pet = resample_pet_to_ct(pet, ct, interpolator=sitk.sitkBSpline)
    if mask is not None and (mask.GetSize()!=ct.GetSize() or mask.GetSpacing()!=ct.GetSpacing()):
        mask = sitk.Resample(mask, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, mask.GetPixelID())

    # Mask source: GT or segmentation or dummy
    if not (cfg.use_gt_mask and mask is not None):
        if cfg.enable_segmentation:
            log.info(f"[{patient_id}] no GT/disabled → running nnUNet segmentation")
            mask = maybe_segment_mask(patient_id, ct, pet, out_dir) or mask
    if mask is None:
        if cfg.enable_segmentation:
            raise RuntimeError(f"[{patient_id}] nnU-Net segmentation failed and no GT mask available")
        else:
            log.warning(f"[{patient_id}] no mask available → using dummy (DEV)")
            mask = dummy_mask_like(ct)

    # Step 1: resample all to target spacing
    log.info(f"[{patient_id}] Step 1: resampling to {cfg.target_spacing}")
    if tuple(ct.GetSpacing()) != cfg.target_spacing:
        ct = resample_volume(ct, cfg.target_spacing, sitk.sitkBSpline)
    if tuple(pet.GetSpacing()) != cfg.target_spacing:
        pet = resample_volume(pet, cfg.target_spacing, sitk.sitkBSpline)
    if tuple(mask.GetSpacing()) != cfg.target_spacing:
        mask = resample_volume(mask, cfg.target_spacing, sitk.sitkNearestNeighbor)

    # Step 2: reach target shape via approach
    log.info(f"[{patient_id}] Step 2: {cfg.approach} → target {cfg.target_shape}")
    mask_arr_full = to_array(mask)
    uniq = np.unique(mask_arr_full[mask_arr_full>0])
    if uniq.size:
        log.info(f"[{patient_id}] tumor labels: {uniq}  voxels={int((mask_arr_full>0).sum())}")

    if cfg.approach == "crop_pad":
        a_ct, a_pt, a_ms = approach_crop_pad(ct, pet, mask, cfg.target_shape, cfg.margin_mm)
    elif cfg.approach == "crop_resize":
        a_ct, a_pt, a_ms = approach_crop_resize(ct, pet, mask, cfg.target_shape, cfg.margin_mm)
    elif cfg.approach == "expand_bbox":
        a_ct, a_pt, a_ms = approach_expand_bbox(ct, pet, mask, cfg.target_shape, cfg.margin_mm)
    else:
        raise ValueError(f"Unknown approach: {cfg.approach}")

    # Step 3: normalize to [0,1]
    log.info(f"[{patient_id}] Step 3: normalization (clip→linear→[0,1])")
    constants = load_norm_constants(cfg.norm_search)
    n_ct, n_pt = normalize_ct_pet(a_ct, a_pt, constants)
    log.info(f"[{patient_id}] CT range [{n_ct.min():.4f},{n_ct.max():.4f}] PET range [{n_pt.min():.4f},{n_pt.max():.4f}]")

    # Step 4: fuse (2, Z, Y, X)
    log.info(f"[{patient_id}] Step 4: fusion (ct={cfg.ct_weight}, pet={cfg.pet_weight})")
    fused = fuse(n_ct, n_pt, cfg.ct_weight, cfg.pet_weight).astype(cfg.dtype_fused)
    a_ms = a_ms.astype(cfg.dtype_mask)

    # Step 5: optional saves
    pid = patient_id
    fused_path = (out_dir / f"{pid}_fused.npy") if need_any_saves else None
    mask_path  = (out_dir / f"{pid}_mask.npy")  if need_any_saves else None
    ct_path    = (out_dir / f"{pid}_ct.npy")    if need_any_saves else None
    pet_path   = (out_dir / f"{pid}_pet.npy")   if need_any_saves else None

    if need_any_saves:
        if cfg.save_fused:
            np.save(fused_path, fused)
        if cfg.save_mask:
            np.save(mask_path, a_ms)
        if cfg.save_modalities:
            np.save(ct_path, n_ct.astype(cfg.dtype_fused))
            np.save(pet_path, n_pt.astype(cfg.dtype_fused))
        log.info(f"[{pid}] saved: fused={bool(cfg.save_fused)} mask={bool(cfg.save_mask)} modalities={bool(cfg.save_modalities)} at {out_dir}")

    if cfg.enable_visualization and need_any_saves:
        try:
            create_fused_image_visualization(fused, a_ms, pid, out_dir, cfg.approach)
        except Exception as e:
            log.warning(f"[{pid}] viz failed: {e}")

    # summary dict (always created to return; written only if cfg.save_summary)
    final_labels = np.unique(a_ms)

    normalization_stats = {
        "ct_before_normalization": {
            "min": float(a_ct.min()), "max": float(a_ct.max()),
            "mean": float(a_ct.mean()), "std": float(a_ct.std()),
            "percentile_5": float(np.percentile(a_ct, 5)),
            "percentile_25": float(np.percentile(a_ct, 25)),
            "percentile_50": float(np.percentile(a_ct, 50)),
            "percentile_75": float(np.percentile(a_ct, 75)),
            "percentile_95": float(np.percentile(a_ct, 95)),
            "units": "HU"
        },
        "ct_after_normalization": {
            "min": float(n_ct.min()), "max": float(n_ct.max()),
            "mean": float(n_ct.mean()), "std": float(n_ct.std()),
            "percentile_5": float(np.percentile(n_ct, 5)),
            "percentile_25": float(np.percentile(n_ct, 25)),
            "percentile_50": float(np.percentile(n_ct, 50)),
            "percentile_75": float(np.percentile(n_ct, 75)),
            "percentile_95": float(np.percentile(n_ct, 95)),
            "units": "normalized [0,1]",
            "in_target_range": str((n_ct.min() >= 0.0) and (n_ct.max() <= 1.0))
        },
        "pet_before_normalization": {
            "min": float(a_pt.min()), "max": float(a_pt.max()),
            "mean": float(a_pt.mean()), "std": float(a_pt.std()),
            "percentile_5": float(np.percentile(a_pt, 5)),
            "percentile_25": float(np.percentile(a_pt, 25)),
            "percentile_50": float(np.percentile(a_pt, 50)),
            "percentile_75": float(np.percentile(a_pt, 75)),
            "percentile_95": float(np.percentile(a_pt, 95)),
            "units": "SUV"
        },
        "pet_after_normalization": {
            "min": float(n_pt.min()), "max": float(n_pt.max()),
            "mean": float(n_pt.mean()), "std": float(n_pt.std()),
            "percentile_5": float(np.percentile(n_pt, 5)),
            "percentile_25": float(np.percentile(n_pt, 25)),
            "percentile_50": float(np.percentile(n_pt, 50)),
            "percentile_75": float(np.percentile(n_pt, 75)),
            "percentile_95": float(np.percentile(n_pt, 95)),
            "units": "normalized [0,1]",
            "in_target_range": str((n_pt.min() >= 0.0) and (n_pt.max() <= 1.0))
        },
    }

    summary = {
        "patient_id": pid,
        "final_shape": list(map(int, fused.shape)),
        "mask_shape": list(map(int, a_ms.shape)),
        "approach": cfg.approach,
        "target_shape_zyx": list(cfg.target_shape),
        "target_spacing_xyz_mm": list(cfg.target_spacing),
        "fusion_weights": {"ct": cfg.ct_weight, "pet": cfg.pet_weight},
        "used_gt_mask": bool(cfg.use_gt_mask and (mask is not None)),
        "segmentation_enabled": bool(cfg.enable_segmentation),
        "visualization_enabled": bool(cfg.enable_visualization),
        "norm_source": "json_or_default",
        "dtypes": {"fused": cfg.dtype_fused, "mask": cfg.dtype_mask},
        "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "final_mask_labels": list(map(int, final_labels)),
        "normalization_statistics": normalization_stats,
        "tumor_analysis": {
            "total_tumor_voxels": int(np.sum(a_ms > 0)),
            "tumor_labels_found": [int(l) for l in final_labels if l > 0],
            "label_breakdown": {
                f"label_{int(label)}": {
                    "voxel_count": int(np.sum(a_ms == label)),
                    "label_name": "GTVp" if label == 1 else "GTVn" if label == 2 else f"Label_{label}"
                } for label in final_labels if label > 0
            }
        },
        "paths": {
            "fused": str(fused_path) if (need_any_saves and cfg.save_fused) else "",
            "mask":  str(mask_path)  if (need_any_saves and cfg.save_mask)  else "",
            "ct_norm": str(ct_path)  if (need_any_saves and cfg.save_modalities) else "",
            "pet_norm": str(pet_path) if (need_any_saves and cfg.save_modalities) else "",
        }
    }

    if need_any_saves and cfg.save_summary:
        with open(out_dir / f"{pid}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    log.info(f"[{pid}] ✓ done")
    return fused, a_ms, summary

# ------------- batch helpers -------------

def auto_discover_patients(data_root: Path) -> List[str]:
    pids = [p.name for pat in _PAT_SUBDIR_GLOBS for p in data_root.glob(pat) if p.is_dir()]
    flat = [p for p in data_root.glob("*__CT.nii.gz")]
    pids += [p.name.split("__CT.nii.gz")[0] for p in flat if p.name.endswith("__CT.nii.gz")]
    pids = sorted(list({*pids}))
    return pids

def preprocess_many(data_root: Path, out_root: Path, patient_ids: List[str], cfg: PreprocConfig):
    if any([cfg.save_modalities, cfg.save_fused, cfg.save_mask, cfg.save_summary, cfg.enable_visualization]):
        out_root.mkdir(parents=True, exist_ok=True)
    for pid in patient_ids:
        try:
            out_dir = out_root / pid
            preprocess_patient(data_root, out_dir, pid, cfg)
        except Exception as e:
            log.error(f"[{pid}] FAILED: {e}")

# ------------- CLI -------------

def parse_args():
    ap = argparse.ArgumentParser(description="Robust HECKTOR PET/CT preprocessing")
    ap.add_argument("--data-dir", type=str, required=True, help="Dataset root OR patient folder")
    ap.add_argument("--out-dir", type=str, default="./preprocessed")
    ap.add_argument("--patient-id", type=str)
    ap.add_argument("--patients-file", type=str)
    ap.add_argument("--all", action="store_true")

    ap.add_argument("--approach", type=str, default="expand_bbox",
                    choices=["crop_pad", "crop_resize", "expand_bbox"])
    ap.add_argument("--margin-mm", type=float, default=20.0)
    ap.add_argument("--spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0], metavar=("SZ","SY","SX"))
    ap.add_argument("--target", type=int, nargs=3, default=[176, 144, 176], metavar=("Z","Y","X"))
    ap.add_argument("--ct-weight", type=float, default=1.0)
    ap.add_argument("--pet-weight", type=float, default=1.0)
    ap.add_argument("--norm-json", type=str, nargs="*", default=[])
    ap.add_argument("--enable-segmentation", action="store_true")
    ap.add_argument("--enable-visualization", action="store_true")
    ap.add_argument("--no-gt-mask", action="store_true")

    # new granular save controls
    ap.add_argument("--no-save-modalities", action="store_true", help="Do not save ct.npy/pet.npy")
    ap.add_argument("--no-save-fused", action="store_true", help="Do not save fused.npy")
    ap.add_argument("--no-save-mask", action="store_true", help="Do not save mask.npy")
    ap.add_argument("--no-save-summary", action="store_true", help="Do not save summary.json")
    ap.add_argument("--no-save-all", action="store_true", help="Disable saving fused/mask/modalities/summary (visualization also disabled)")

    return ap.parse_args()

def main():
    args = parse_args()
    data_root = Path(args.data_dir)
    out_root = Path(args.out_dir)

    # resolve save flags
    save_modalities = not args.no_save_modalities
    save_fused = not args.no_save_fused
    save_mask = not args.no_save_mask
    save_summary = not args.no_save_summary
    enable_visualization = args.enable_visualization

    if args.no_save_all:
        save_modalities = False
        save_fused = False
        save_mask = False
        save_summary = False
        enable_visualization = False

    cfg = PreprocConfig(
        target_shape=tuple(args.target),
        target_spacing=tuple(args.spacing),
        margin_mm=args.margin_mm,
        approach=args.approach,
        ct_weight=args.ct_weight,
        pet_weight=args.pet_weight,
        norm_search=args.norm_json if args.norm_json else None,
        use_gt_mask=not args.no_gt_mask,
        enable_segmentation=args.enable_segmentation,
        enable_visualization=enable_visualization,
        save_modalities=save_modalities,
        save_fused=save_fused,
        save_mask=save_mask,
        save_summary=save_summary
    )

    # collect PIDs
    if args.patient_id:
        pids = [args.patient_id]
    elif args.patients_file:
        pids = [ln.strip() for ln in open(args.patients_file) if ln.strip()]
    elif args.all:
        pids = auto_discover_patients(data_root)
        if not pids:
            raise RuntimeError("No patients discovered with --all. Provide --patient-id or --patients-file.")
    else:
        raise RuntimeError("Specify one of --patient-id, --patients-file, or --all")

    if len(pids) == 1:
        pid = pids[0]
        out_dir = out_root if out_root.name != "" else Path("./preprocessed")
        preprocess_patient(data_root, out_dir, pid, cfg)
    else:
        preprocess_many(data_root, out_root, pids, cfg)

if __name__ == "__main__":
    main()

# python /Data/Yujing/HECKTOR2025/Hecktor2025/outcome_pred/pre_processing/preprocessing_pipeline2.py \
#   --data-dir "/media/yujing/800129L/Head_and_Neck/HECKTOR_Challenge/HECKTOR 2025 Task 2 Training/Task 2" \
#   --patient-id CHUM-001 \
#   --out-dir ./preprocessed/CHUM-001 \
#   --approach expand_bbox \
#   --ct-weight 1 --pet-weight 1 \
#   --no-save-all
