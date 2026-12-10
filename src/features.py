"""Per-scan volumetric features (input to Step 4 baseline and Step 8 longitudinal model).

For each scan, in native space:
  brain_ml      HD-BET brain mask volume
  csf/gm/wm_ml  3-class Gaussian mixture on N4 intensities inside the brain mask
                (lowest-mean class = CSF, highest = WM); no partial-volume modelling
  vent_csf_ml   CSF-class voxels inside the template lateral-ventricle labels (dilated
                3 mm), mapped to the scan with the brain affine. A proxy, not a
                ventricle segmentation.
  head_scale    determinant of the head affine (subject / template volume), per scan
Head-size normalisation uses ONE scale per subject: the median head_scale over that
subject's scans (skull size does not change over 2 years; the median ignores the rare
failed head registration, e.g. +71% and +20% in two scans whose brain alignment was fine).
*_norm = volume / subject_head_scale (template-equivalent mL).

    python -m src.features
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import SimpleITK as sitk
from sklearn.mixture import GaussianMixture

from src.config import MASK_DIR, MNI_ASEG, MNI_LABELS, N4_DIR, PROCESSED, REG_DIR, SEED
from src.data import build_scan_index

VENT_DILATE_MM = 3
GMM_SAMPLE = 200_000


def _vent_roi() -> sitk.Image:
    labels = pd.read_csv(MNI_LABELS, sep="\t").set_index("name")["index"]
    aseg = sitk.ReadImage(str(MNI_ASEG))
    roi = sitk.Cast((aseg == int(labels["Left-Lateral-Ventricle"]))
                    | (aseg == int(labels["Right-Lateral-Ventricle"])), sitk.sitkUInt8)
    r = [int(round(VENT_DILATE_MM / s)) for s in roi.GetSpacing()]
    return sitk.BinaryDilate(roi, r)


def features_one(scan_id: str) -> dict:
    head = sitk.ReadImage(str(N4_DIR / f"{scan_id}.nii.gz"), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(MASK_DIR / f"{scan_id}_bet.nii.gz"), sitk.sitkUInt8)
    mask.CopyInformation(head)
    head_tx = sitk.ReadTransform(str(REG_DIR / f"{scan_id}_head.tfm"))
    brain_tx = sitk.ReadTransform(str(REG_DIR / f"{scan_id}_brain.tfm"))
    det = float(np.linalg.det(np.array(sitk.AffineTransform(head_tx).GetMatrix()
                                       ).reshape(3, 3)))
    vox_ml = float(np.prod(head.GetSpacing())) / 1000.0

    img = sitk.GetArrayFromImage(head)
    m = sitk.GetArrayFromImage(mask) > 0
    x = img[m].reshape(-1, 1)
    rng = np.random.default_rng(SEED)
    sample = x[rng.choice(len(x), min(GMM_SAMPLE, len(x)), replace=False)]
    gmm = GaussianMixture(3, random_state=SEED).fit(sample)
    order = np.argsort(gmm.means_.ravel())                   # CSF < GM < WM
    lab = np.empty(len(x), dtype=np.int8)
    lab[:] = np.argsort(order)[gmm.predict(x)]                # 0 = CSF, 1 = GM, 2 = WM
    csf = np.zeros_like(m)
    csf[m] = lab == 0

    # template ventricle ROI onto the scan grid: resample needs scan -> template points
    roi = sitk.Resample(_vent_roi(), head, brain_tx.GetInverse(), sitk.sitkNearestNeighbor, 0)
    roi = sitk.GetArrayFromImage(roi) > 0

    out = {"scan_id": scan_id, "head_scale": det,
           "brain_ml": m.sum() * vox_ml,
           "csf_ml": (lab == 0).sum() * vox_ml,
           "gm_ml": (lab == 1).sum() * vox_ml,
           "wm_ml": (lab == 2).sum() * vox_ml,
           "vent_csf_ml": (csf & roi).sum() * vox_ml,
           "gmm_means": ";".join(f"{v:.1f}" for v in np.sort(gmm.means_.ravel()))}
    out["csf_frac"] = out["csf_ml"] / out["brain_ml"]
    return out


def main() -> None:
    idx = build_scan_index()
    with ProcessPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(features_one, idx.scan_id, chunksize=4))
    df = idx.merge(pd.DataFrame(rows), on="scan_id")
    df["subject_head_scale"] = df.groupby("subject_id")["head_scale"].transform("median")
    df["head_scale_dev_pct"] = 100 * (df["head_scale"] / df["subject_head_scale"] - 1)
    df["head_reg_flag"] = df["head_scale_dev_pct"].abs() > 10
    for k in ("brain_ml", "csf_ml", "gm_ml", "wm_ml", "vent_csf_ml"):
        df[k.replace("_ml", "_norm")] = df[k] / df["subject_head_scale"]
    print("head registration flags (>10% from subject median):",
          df.loc[df.head_reg_flag, ["scan_id", "head_scale_dev_pct"]].round(1).values.tolist())
    df.to_csv(PROCESSED / "scan_features.csv", index=False)
    cols = ["brain_norm", "csf_norm", "vent_csf_norm", "csf_frac", "subject_head_scale"]
    print(df.groupby("group")[cols].describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
