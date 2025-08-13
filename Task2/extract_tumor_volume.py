#!/usr/bin/env python3
"""
Extract GTVp/GTVn volumes for all patients using the preprocessing pipeline,
without saving any NPY artifacts. Results are appended to a CSV as we go.

Columns:
  PatientID, GTVp_vox, GTVn_vox, GTV_total_vox,
  GTVp_mm3, GTVn_mm3, GTV_total_mm3,
  GTVp_mL,  GTVn_mL,  GTV_total_mL

Notes:
- Volume calculation uses the voxel volume derived from the resampled spacing
  (default 1.0 mm iso; override via --spacing).
- Parallel processing is optional via --jobs (default: auto). Set --jobs 1 for sequential.
"""

from __future__ import annotations
import os, sys, csv, argparse, logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

# Make sure we can import preprocessing_pipeline sitting next to this script
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from preprocessing_pipeline2 import (
    preprocess_patient, PreprocConfig, auto_discover_patients
)

from tqdm import tqdm
import numpy as np

log = logging.getLogger("extract_vols")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

def write_header_if_needed(csv_path: Path):
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "PatientID",
                "GTVp_vox", "GTVn_vox", "GTV_total_vox",
                "GTVp_mm3", "GTVn_mm3", "GTV_total_mm3",
                "GTVp_mL",  "GTVn_mL",  "GTV_total_mL"
            ])

def append_row(csv_path: Path, row: List[Any]):
    with csv_path.open("a", newline="") as f:
        w = csv.writer(f)
        w.writerow(row)
        f.flush()

def process_one_patient(pid: str,
                        data_root: Path,
                        approach: str,
                        target_shape: Tuple[int,int,int],
                        spacing_xyz: Tuple[float,float,float],
                        margin_mm: float,
                        norm_json: Optional[List[str]]
                        ) -> Tuple[str, Dict[str, float]]:
    """
    Run preprocessing in memory (no saves) and return the volume stats.
    Automatically detects if GT masks are available and enables nnU-Net segmentation if needed.
    """
    
    # First, check if GT masks are available
    from preprocessing_pipeline2 import locate_patient_dir, find_files_anywhere
    
    pdir = locate_patient_dir(data_root, pid)
    if pdir is None:
        ct_p, pt_p, gt_p = find_files_anywhere(data_root, pid)
    else:
        ct_p, pt_p, gt_p = find_files_anywhere(pdir, pid)
    
    # Determine if we have GT masks
    has_gt_mask = gt_p is not None and gt_p.exists()
    
    # Build a "no-save" config with automatic segmentation when GT not available
    cfg = PreprocConfig(
        target_shape=tuple(target_shape),
        target_spacing=tuple(spacing_xyz),
        margin_mm=margin_mm,
        approach=approach,
        ct_weight=1.0,
        pet_weight=1.0,
        norm_search=norm_json if norm_json else None,
        use_gt_mask=has_gt_mask,  # Use GT if available
        enable_segmentation=not has_gt_mask,  # Enable nnU-Net if no GT
        enable_visualization=False,
        save_modalities=False,
        save_fused=False,
        save_mask=False,
        save_summary=False
    )
    
    if has_gt_mask:
        log.info(f"[{pid}] Using GT mask: {gt_p.name}")
    else:
        log.info(f"[{pid}] No GT mask found, will use nnU-Net segmentation")

    # out_dir isn't used because we disabled all saves
    out_dir = Path("/tmp/ignore_preproc_out")
    _, a_ms, _ = preprocess_patient(data_root, out_dir, pid, cfg)

    # voxel counts
    gtvp_vox = int((a_ms == 1).sum())
    gtvn_vox = int((a_ms == 2).sum())
    gtv_total_vox = int((a_ms > 0).sum())

    # voxel volume in mm^3 from spacing
    vz = float(spacing_xyz[0]); vy = float(spacing_xyz[1]); vx = float(spacing_xyz[2])
    mm3_per_voxel = vz * vy * vx

    # mm^3
    gtvp_mm3 = gtvp_vox * mm3_per_voxel
    gtvn_mm3 = gtvn_vox * mm3_per_voxel
    gtv_total_mm3 = gtv_total_vox * mm3_per_voxel

    # mL (1 mL = 1000 mm^3)
    gtvp_mL = gtvp_mm3 / 1000.0
    gtvn_mL = gtvn_mm3 / 1000.0
    gtv_total_mL = gtv_total_mm3 / 1000.0

    return pid, {
        "GTVp_vox": gtvp_vox,
        "GTVn_vox": gtvn_vox,
        "GTV_total_vox": gtv_total_vox,
        "GTVp_mm3": gtvp_mm3,
        "GTVn_mm3": gtvn_mm3,
        "GTV_total_mm3": gtv_total_mm3,
        "GTVp_mL": gtvp_mL,
        "GTVn_mL": gtvn_mL,
        "GTV_total_mL": gtv_total_mL,
    }

def main():
    ap = argparse.ArgumentParser(description="Extract GTVp/GTVn volumes (mm^3/mL) without saving NPYs.")
    ap.add_argument("--data-dir", type=str, required=True, help="Dataset root of Task 2")
    ap.add_argument("--out-csv", type=str, default="./tumor_volumes.csv", help="Path to CSV to append results")
    ap.add_argument("--patient-id", type=str, help="Single patient ID")
    ap.add_argument("--patients-file", type=str, help="Text file with one PatientID per line")
    ap.add_argument("--all", action="store_true", help="Auto-discover all patients under --data-dir")

    # match preproc knobs (keep consistent with pipeline)
    ap.add_argument("--approach", type=str, default="expand_bbox",
                    choices=["crop_pad", "crop_resize", "expand_bbox"])
    ap.add_argument("--margin-mm", type=float, default=20.0)
    ap.add_argument("--spacing", type=float, nargs=3, default=[1.0, 1.0, 1.0], metavar=("SZ","SY","SX"))
    ap.add_argument("--target", type=int, nargs=3, default=[176, 144, 176], metavar=("Z","Y","X"))
    ap.add_argument("--norm-json", type=str, nargs="*", default=[])

    ap.add_argument("--jobs", type=int, default=0, help="Parallel workers (0=auto, 1=sequential)")
    args = ap.parse_args()

    data_root = Path(args.data_dir)
    csv_path = Path(args.out_csv)
    spacing_xyz = tuple(map(float, args.spacing))
    target_shape = tuple(map(int, args.target))

    # resolve patient list
    if args.patient_id:
        pids = [args.patient_id]
    elif args.patients_file:
        pids = [ln.strip() for ln in open(args.patients_file) if ln.strip()]
    elif args.all:
        pids = auto_discover_patients(data_root)
        if not pids:
            raise RuntimeError("No patients discovered. Provide --patient-id or --patients-file.")
    else:
        raise RuntimeError("Specify one of --patient-id, --patients-file, or --all")

    # CSV header
    write_header_if_needed(csv_path)

    # workers
    if args.jobs <= 0:
        maxw = max(1, os.cpu_count() - 1 if os.cpu_count() else 1)
    else:
        maxw = max(1, args.jobs)

    # Process (parallel or sequential) with tqdm; append row as each finishes
    if maxw == 1:
        pbar = tqdm(pids, desc="Processing", unit="pt")
        for pid in pbar:
            try:
                pid_out, stats = process_one_patient(
                    pid=pid,
                    data_root=data_root,
                    approach=args.approach,
                    target_shape=target_shape,
                    spacing_xyz=spacing_xyz,
                    margin_mm=args.margin_mm,
                    norm_json=args.norm_json
                )
                append_row(csv_path, [
                    pid_out,
                    stats["GTVp_vox"], stats["GTVn_vox"], stats["GTV_total_vox"],
                    f"{stats['GTVp_mm3']:.6f}", f"{stats['GTVn_mm3']:.6f}", f"{stats['GTV_total_mm3']:.6f}",
                    f"{stats['GTVp_mL']:.6f}",  f"{stats['GTVn_mL']:.6f}",  f"{stats['GTV_total_mL']:.6f}",
                ])
            except Exception as e:
                log.error(f"[{pid}] failed: {e}")
    else:
        with ProcessPoolExecutor(max_workers=maxw) as ex:
            futs = {
                ex.submit(
                    process_one_patient,
                    pid,
                    data_root,
                    args.approach,
                    target_shape,
                    spacing_xyz,
                    args.margin_mm,
                    args.norm_json
                ): pid for pid in pids
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Processing ({maxw} workers)", unit="pt"):
                pid = futs[fut]
                try:
                    pid_out, stats = fut.result()
                    append_row(csv_path, [
                        pid_out,
                        stats["GTVp_vox"], stats["GTVn_vox"], stats["GTV_total_vox"],
                        f"{stats['GTVp_mm3']:.6f}", f"{stats['GTVn_mm3']:.6f}", f"{stats['GTV_total_mm3']:.6f}",
                        f"{stats['GTVp_mL']:.6f}",  f"{stats['GTVn_mL']:.6f}",  f"{stats['GTV_total_mL']:.6f}",
                    ])
                except Exception as e:
                    log.error(f"[{pid}] failed: {e}")

    log.info(f"Done. CSV at: {csv_path}")

if __name__ == "__main__":
    main()

# python /Data/Yujing/HECKTOR2025/clin_only_submission/resources/preprocessing/extract_tumor_volumes.py \
#   --data-dir "/media/yujing/800129L/Head_and_Neck/HECKTOR_Challenge/HECKTOR 2025 Task 2 Training/Task 2" \
#   --all \
#   --out-csv ./tumor_volumes.csv \
#   --jobs 8 \
#   --spacing 1 1 1 \
#   --approach expand_bbox --margin-mm 20 --target 176 144 176

# python /Data/Yujing/HECKTOR2025/clin_only_submission/resources/preprocessing/extract_tumor_volumes.py \
#   --data-dir "/media/yujing/800129L/Head_and_Neck/HECKTOR_Challenge/HECKTOR 2025 Task 2 Training/Task 2" \
#   --all \
#   --out-csv ./tumor_volumes_sanity.csv \
#   --jobs 8 \
#   --spacing 1 1 1 \
#   --approach expand_bbox --margin-mm 20 --target 176 144 176

# run for one patient (with seg in that input folder already)
# python /Data/Yujing/HECKTOR2025/clin_only_submission/resources/preprocessing/extract_tumor_volumes.py \
#   --data-dir "/media/yujing/800129L/Head_and_Neck/HECKTOR_Challenge/HECKTOR 2025 Task 2 Training/Task 2" \
#   --patient-id CHUM-001 \
#   --out-csv ./vol_single.csv \
#   --spacing 1 1 1 \
#   --approach expand_bbox --margin-mm 20 --target 176 144 176 \
#   --jobs 1

# python /Data/Yujing/HECKTOR2025/clin_only_submission/resources/preprocessing/extract_tumor_volumes.py \
#   --data-dir "/media/yujing/800129L/Head_and_Neck/HECKTOR_Challenge/HECKTOR 2025 Task 2 Training/test_clinical_only" \
#   --patient-id CHUM-001 \
#   --out-csv ./vol_single.csv \
#   --spacing 1 1 1 \
#   --approach expand_bbox --margin-mm 20 --target 176 144 176 \
#   --jobs 1
