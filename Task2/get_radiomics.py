# save as get_radiomics.py
# usage: python get_radiomics.py /path/to/patients [perc40|suv2p5]
import os, sys, glob, numpy as np, pandas as pd, SimpleITK as sitk
from radiomics import featureextractor
import multiprocessing as mp

# ---------- ARGS & SETTINGS ----------
METHOD = (sys.argv[2].lower() if len(sys.argv) > 2 else "perc40")  # "perc40" or "suv2p5"
SUV_CAP = 20.0
GAUSS_SIGMA = 1.0
KEEP_COMPONENTS = 3
OUT_CSV = "radiomics_ctpet_union.csv"

# Use all CPU threads for SimpleITK
N_THREADS = max(1, mp.cpu_count() - 1)
sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(N_THREADS)
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(N_THREADS)

# --- PyRadiomics configs (radiomics-only, faster) ---
CT_CFG = dict(
    imageType={"Original": {}},
    setting={
        "resampledPixelSpacing":[2,2,2],     # a bit coarser for speed
        "interpolator":"sitkBSpline",
        "padDistance":5,
        "binWidth":35,                        # wider bins -> faster
        "resegmentRange":[-200,300],
        "force2D":False
    },
    featureClass={
        "firstorder":{},                      # radiomics
        "shape":{}                            # radiomics
    }
)

PET_CFG = dict(
    imageType={"Original": {}},
    setting={
        "resampledPixelSpacing":[3,3,3],      # coarser PET -> faster
        "interpolator":"sitkBSpline",
        "padDistance":5,
        "binWidth":0.8,
        "resegmentRange":[0,20],
        "force2D":False
    },
    featureClass={
        "firstorder":{},                      # radiomics
        "shape":{}                            # radiomics
    }
)
# ------------------------------------

def find_one(pattern):
    hits = glob.glob(pattern)
    if not hits:
        raise FileNotFoundError(f"No match for {pattern}")
    return hits[0]

def resample_to_ref(moving_img, reference_img, nn=True):
    f = sitk.ResampleImageFilter()
    f.SetReferenceImage(reference_img)
    f.SetInterpolator(sitk.sitkNearestNeighbor if nn else sitk.sitkBSpline)
    f.SetTransform(sitk.Transform())
    return f.Execute(moving_img)

def build_union_mask_from_pet(pet_img):
    """Threshold PET to make a union (tumor ∪ nodes) mask in PET space."""
    pet = sitk.Cast(pet_img, sitk.sitkFloat32)
    pet = sitk.Clamp(pet, lowerBound=0.0, upperBound=SUV_CAP)
    if GAUSS_SIGMA > 0:
        pet = sitk.SmoothingRecursiveGaussian(pet, GAUSS_SIGMA)

    arr = sitk.GetArrayFromImage(pet)
    suvmax = float(np.max(arr)) if arr.size else 0.0
    thr = 2.5 if METHOD == "suv2p5" else 0.40 * max(suvmax, 1e-6)

    mask = pet > thr
    # keep largest components
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(cc)
    labels_sorted = sorted(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l), reverse=True)
    keep = sitk.Image(mask.GetSize(), sitk.sitkUInt8); keep.CopyInformation(mask)
    for lbl in labels_sorted[:KEEP_COMPONENTS]:
        keep = keep | sitk.Cast(cc == lbl, sitk.sitkUInt8)
    keep = sitk.BinaryMorphologicalClosing(keep, [1,1,1])
    return sitk.Cast(keep > 0, sitk.sitkUInt8)   # PET space binary {0,1}

def clean_feats(d):
    out={}
    for k,v in d.items():
        if isinstance(k,str) and "diagnostics" in k.lower():
            continue
        # coerce numpy scalars
        try:
            import numpy as _np
            if isinstance(v, (_np.floating, _np.integer)):
                v = v.item()
        except Exception:
            pass
        out[k]=v
    return out

def main(root):
    ext_ct  = featureextractor.RadiomicsFeatureExtractor(**CT_CFG)
    ext_pet = featureextractor.RadiomicsFeatureExtractor(**PET_CFG)

    rows=[]
    cases = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

    for case in cases:
        cdir = os.path.join(root, case)
        try:
            ct_path  = find_one(os.path.join(cdir, "*__CT.nii.gz"))
            pet_path = find_one(os.path.join(cdir, "*__PT.nii.gz"))
            ct_img   = sitk.ReadImage(ct_path)
            pet_img  = sitk.ReadImage(pet_path)

            # Build or reuse union mask (save only CT-space mask on disk)
            union_ct_path = os.path.join(cdir, "mask_gtv_all.nii.gz")
            if os.path.exists(union_ct_path):
                mask_ct = sitk.ReadImage(union_ct_path)
            else:
                mask_pet = build_union_mask_from_pet(pet_img)   # PET space
                mask_ct  = resample_to_ref(mask_pet, ct_img, nn=True)
                sitk.WriteImage(mask_ct, union_ct_path, useCompression=True)

            # ---- Extract CT radiomics (mask already in CT space) ----
            f_ct = clean_feats(ext_ct.execute(ct_path, union_ct_path, label=1))

            # ---- Extract PET radiomics: resample mask to PET space in-memory ----
            mask_pet_for_pet = resample_to_ref(mask_ct, pet_img, nn=True)
            f_pet = clean_feats(ext_pet.execute(pet_img, mask_pet_for_pet, label=1))

            # Combine into one row
            f_ct  = {f"CT_{k}":v for k,v in f_ct.items()}
            f_pet = {f"PET_{k}":v for k,v in f_pet.items()}
            row = {"case_id": case}; row.update(f_ct); row.update(f_pet)

            # sanitize inf/NaN
            for k,v in list(row.items()):
                if isinstance(v, float) and (np.isinf(v) or np.isnan(v)):
                    row[k] = np.nan

            rows.append(row)
            print(f"[ok] {case}")

        except Exception as e:
            print(f"[err] {case}: {e}")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[["case_id"] + [c for c in df.columns if c!="case_id"]]
    out_path = os.path.join(os.getcwd(), OUT_CSV)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} with shape {df.shape} | METHOD={METHOD} | THREADS={N_THREADS}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python get_radiomics.py /path/to/patients [perc40|suv2p5]")
        sys.exit(1)
    main(os.path.abspath(sys.argv[1]))



##/Data/task_2/task_2/Task_2