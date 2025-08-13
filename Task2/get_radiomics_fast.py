# save as pet_radiomics.py
# usage: python pet_radiomics.py /path/to/patients
import os, sys, glob, numpy as np, pandas as pd, SimpleITK as sitk
from radiomics import featureextractor
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

# ---------- CONSTANTS ----------
METHOD = "perc40"        # fixed as requested
SUV_CAP = 20.0
GAUSS_SIGMA = 1.0
KEEP_COMPONENTS = 3
OUT_CSV = "radiomics_pet_union.csv"
N_WORKERS_DEFAULT = 6    # default parallel workers
# -------------------------------

def find_one(pattern):
    hits = glob.glob(pattern)
    if not hits:
        raise FileNotFoundError(f"No match for {pattern}")
    return hits[0]

def build_union_mask_from_pet(pet_img):
    """Build union (tumor ∪ nodes) mask directly in PET space using 40% SUVmax threshold."""
    pet = sitk.Cast(pet_img, sitk.sitkFloat32)
    pet = sitk.Clamp(pet, lowerBound=0.0, upperBound=SUV_CAP)
    if GAUSS_SIGMA > 0:
        pet = sitk.SmoothingRecursiveGaussian(pet, GAUSS_SIGMA)

    arr = sitk.GetArrayFromImage(pet)
    suvmax = float(np.max(arr)) if arr.size else 0.0
    thr = 0.40 * max(suvmax, 1e-6)  # perc40 with small floor

    mask = pet > thr

    # Keep up to N largest components
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(cc)
    labels_sorted = sorted(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l), reverse=True)
    keep = sitk.Image(mask.GetSize(), sitk.sitkUInt8); keep.CopyInformation(mask)
    for lbl in labels_sorted[:KEEP_COMPONENTS]:
        keep = keep | sitk.Cast(cc == lbl, sitk.sitkUInt8)

    # Light closing; ensure binary
    keep = sitk.BinaryMorphologicalClosing(keep, [1,1,1])
    return sitk.Cast(keep > 0, sitk.sitkUInt8)  # PET space

def clean_feats(d):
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

def make_pet_extractor():
    # PET radiomics-only, faster: Original image, firstorder + shape
    PET_CFG = dict(
        imageType={"Original": {}},
        setting={
            "resampledPixelSpacing": [3, 3, 3],   # coarser for speed
            "interpolator": "sitkBSpline",
            "padDistance": 5,
            "binWidth": 0.8,
            "resegmentRange": [0, 20],
            "force2D": False
        },
        featureClass={
            "firstorder": {},   # radiomics
            "shape": {}         # radiomics
        }
    )
    return featureextractor.RadiomicsFeatureExtractor(**PET_CFG)

def process_case(root, case):
    # Each worker uses a single CPU thread internally; we parallelize across cases
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        cdir = os.path.join(root, case)
        pet_path = find_one(os.path.join(cdir, "*__PT.nii.gz"))
        pet_img  = sitk.ReadImage(pet_path)

        # Build or reuse PET-space mask on disk for reproducibility
        pet_mask_path = os.path.join(cdir, "mask_gtv_all_inPET.nii.gz")
        if os.path.exists(pet_mask_path):
            mask_pet = sitk.ReadImage(pet_mask_path)
        else:
            mask_pet = build_union_mask_from_pet(pet_img)
            sitk.WriteImage(mask_pet, pet_mask_path, useCompression=True)

        # PET radiomics extraction (firstorder + shape)
        ext_pet = make_pet_extractor()
        feats = clean_feats(ext_pet.execute(pet_img, mask_pet, label=1))

        row = {"case_id": case}
        row.update({f"PET_{k}": v for k, v in feats.items()})
        return case, row, None
    except Exception as e:
        return case, None, str(e)

def main():
    if len(sys.argv) != 2:
        print("Usage: python pet_radiomics.py /path/to/patients")
        sys.exit(1)

    root = os.path.abspath(sys.argv[1])
    cases = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

    rows, errs = [], []
    n_workers = N_WORKERS_DEFAULT

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(process_case, root, c): c for c in cases}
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

    out_path = os.path.join(os.getcwd(), OUT_CSV)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} with shape {df.shape} | workers={n_workers} | PET firstorder+shape | method={METHOD}")
    if errs:
        print(f"{len(errs)} cases failed")

if __name__ == "__main__":
    main()
