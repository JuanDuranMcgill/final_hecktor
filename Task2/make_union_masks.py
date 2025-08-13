# save as make_union_masks.py
# run: python make_union_masks.py /path/to/folder_with_patients
import os, sys, glob, numpy as np, SimpleITK as sitk

# SETTINGS
METHOD = "perc40"      # "perc40" = 40% of SUVmax, "suv2p5" = SUV >= 2.5
SUV_CAP = 20.0         # clamp PET to [0, 20]
GAUSS_SIGMA = 1.0      # smooth PET before thresholding
KEEP_COMPONENTS = 3    # keep largest N foci

def find_one(pattern):
    hits = glob.glob(pattern)
    if not hits:
        raise FileNotFoundError(f"No match for {pattern}")
    return hits[0]

def build_union_mask_from_pet(pet_img):
    pet = sitk.Cast(pet_img, sitk.sitkFloat32)
    pet = sitk.Clamp(pet, lowerBound=0.0, upperBound=SUV_CAP)
    if GAUSS_SIGMA > 0:
        pet = sitk.SmoothingRecursiveGaussian(pet, GAUSS_SIGMA)
    arr = sitk.GetArrayFromImage(pet)
    suvmax = float(np.max(arr)) if arr.size else 0.0
    thr = 2.5 if METHOD.lower() == "suv2p5" else 0.40 * max(suvmax, 1e-6)
    mask = pet > thr
    cc = sitk.ConnectedComponent(mask)
    stats = sitk.LabelShapeStatisticsImageFilter(); stats.Execute(cc)
    labels_sorted = sorted(stats.GetLabels(), key=lambda l: stats.GetPhysicalSize(l), reverse=True)
    keep = sitk.Image(mask.GetSize(), sitk.sitkUInt8); keep.CopyInformation(mask)
    for lbl in labels_sorted[:KEEP_COMPONENTS]:
        keep = keep | sitk.Cast(cc == lbl, sitk.sitkUInt8)
    keep = sitk.BinaryMorphologicalClosing(keep, [1,1,1])
    return sitk.Cast(keep > 0, sitk.sitkUInt8)

def resample_to_ct(moving_img, ct_img):
    f = sitk.ResampleImageFilter()
    f.SetReferenceImage(ct_img)
    f.SetInterpolator(sitk.sitkNearestNeighbor)
    f.SetTransform(sitk.Transform())
    return f.Execute(moving_img)

def main(root):
    case_dirs = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    for case in case_dirs:
        cdir = os.path.join(root, case)
        try:
            ct_path  = find_one(os.path.join(cdir, "*__CT.nii.gz"))
            pet_path = find_one(os.path.join(cdir, "*__PT.nii.gz"))
            ct_img  = sitk.ReadImage(ct_path)
            pet_img = sitk.ReadImage(pet_path)
            mask_pet = build_union_mask_from_pet(pet_img)
            mask_ct  = resample_to_ct(mask_pet, ct_img)
            out_ct   = os.path.join(cdir, "mask_gtv_all.nii.gz")
            sitk.WriteImage(mask_ct, out_ct, useCompression=True)
            print(f"[ok] {case}: wrote mask_gtv_all.nii.gz")
        except Exception as e:
            print(f"[err] {case}: {e}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python make_union_masks.py /path/to/folder_with_patients")
        sys.exit(1)
    main(sys.argv[1])
