"""Step 3: preprocessing. Run the stages in order; each skips scans already done.

    python -m src.preprocess n4          # reorient + N4 bias correction (CPU, parallel)
    python -m src.preprocess bet         # HD-BET brain masks (GPU)
    python -m src.preprocess register    # affine to MNI152, normalise, slices, volumes
    python -m src.preprocess qc          # QC figures

Add --limit N to any stage to try it on the first N scans.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from src.config import (ROOT, MASK_DIR, MNI_ASEG, MNI_BRAIN, MNI_BRAIN_MASK, MNI_DIR, MNI_LABELS, MNI_T1,
                        N4_DIR, N_SLICES_PER_PLANE, PROCESSED, RAW, REG_DIR, SEED,
                        SLICE_DIR)
from src.data import build_scan_index

ORIENT = "LPS"          # ITK code; verified against nibabel in the run log
N4_SHRINK = 4
N4_ITERS = [50, 50, 50, 50]
REG_MASK_DILATE_MM = 25  # template brain mask grown to include the skull (tested)
CLIP_PCT = (0.5, 99.5)   # intensity normalisation inside the brain mask


# ---------- stage 1: reorient + N4 ----------

def n4_one(scan_id: str, path: str) -> dict:
    out = N4_DIR / f"{scan_id}.nii.gz"
    if out.exists():
        return {"scan_id": scan_id, "skipped": True}
    t0 = time.time()
    img = sitk.DICOMOrient(sitk.ReadImage(str(RAW / path), sitk.sitkFloat32), ORIENT)
    head = sitk.OtsuThreshold(img, 0, 1, 200)            # 1 = above Otsu threshold
    head = sitk.BinaryMorphologicalClosing(head, [3, 3, 2])
    small = sitk.Shrink(img, [N4_SHRINK] * 3)
    small_mask = sitk.Shrink(head, [N4_SHRINK] * 3)
    n4 = sitk.N4BiasFieldCorrectionImageFilter()
    n4.SetMaximumNumberOfIterations(N4_ITERS)
    n4.Execute(small, small_mask)
    log_bias = n4.GetLogBiasFieldAsImage(img)
    corrected = img / sitk.Exp(log_bias)
    tmp = out.with_name(f"{scan_id}.part.nii.gz")
    sitk.WriteImage(corrected, str(tmp))
    tmp.replace(out)
    # copies, not views: views of temporary images crash once the image is freed
    bias = sitk.GetArrayFromImage(sitk.Exp(log_bias))[sitk.GetArrayFromImage(head) > 0]
    return {"scan_id": scan_id, "skipped": False, "n4_seconds": round(time.time() - t0, 1),
            "bias_p05": float(np.percentile(bias, 5)),
            "bias_p95": float(np.percentile(bias, 95))}


# ---------- stage 2: HD-BET ----------

def run_bet(scans: pd.DataFrame, batch: int = 100) -> None:
    """HD-BET in batches (resumable). TTA disabled: on 3 test scans Dice with TTA was 0.998
    and volumes +0.15%, at about 1/4 of the run time on a GTX 1650.
    Progress with ETA is appended to logs/hdbet_progress.log."""
    todo = [s for s in scans["scan_id"] if not (MASK_DIR / f"{s}_bet.nii.gz").exists()]
    if not todo:
        print("All masks present."); return
    log = ROOT / "logs" / "hdbet_progress.log"
    log.parent.mkdir(exist_ok=True)
    exe = shutil.which("hd-bet", path=str(Path(sys.prefix) / "Scripts")) or "hd-bet"
    stage_in, stage_out = PROCESSED / "_bet_in", PROCESSED / "_bet_out"
    t0, done, total = time.time(), 0, len(todo)

    def note(msg):
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        with open(log, "a") as f:
            f.write(line + chr(10))

    note(f"HD-BET start: {total} scans to do, batches of {batch}")
    for start in range(0, total, batch):
        chunk = todo[start:start + batch]
        for d in (stage_in, stage_out):
            shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        for s in chunk:
            shutil.copy(N4_DIR / f"{s}.nii.gz", stage_in / f"{s}.nii.gz")
        cmd = [exe, "-i", str(stage_in), "-o", str(stage_out), "-device", "cuda",
               "--save_bet_mask", "--no_bet_image", "--disable_tta"]
        with open(log.with_suffix(".stdout.log"), "a") as out:
            # one BLAS/OpenMP thread per worker: with 20 cores, each nnU-Net worker
            # otherwise starts 20 OpenBLAS threads and memory allocation fails
            env = os.environ | {k: "1" for k in ("OPENBLAS_NUM_THREADS",
                                                "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
            last = -1
            while proc.poll() is None:
                time.sleep(30)
                n = done + len(list(stage_out.glob("*_bet.nii.gz")))
                if n != last:
                    el = time.time() - t0
                    eta = el / n * (total - n) if n else float("nan")
                    note(f"{n}/{total} masks  elapsed {el/60:.0f} min  ETA {eta/60:.0f} min")
                    last = n
        if proc.returncode != 0:
            raise RuntimeError(f"HD-BET failed (exit {proc.returncode}); see {log}")
        for s in chunk:
            m = stage_out / f"{s}_bet.nii.gz"
            if not m.exists():
                raise FileNotFoundError(f"HD-BET produced no mask for {s}")
            shutil.move(str(m), MASK_DIR / m.name)
        done += len(chunk)
        note(f"batch saved: {done}/{total} masks in brainmask/")
    shutil.rmtree(stage_in, ignore_errors=True); shutil.rmtree(stage_out, ignore_errors=True)
    note(f"HD-BET finished in {(time.time() - t0)/3600:.1f} h")


# ---------- stage 3: registration, normalisation, slices ----------

def slice_positions() -> dict:
    """Template-grid indices of the fixed slices, taken from the template's aseg labels.
    Coronal: evenly spaced over the 10th-90th percentile of hippocampus voxels along A-P.
    Axial: evenly spaced over the 10th-90th percentile of lateral-ventricle voxels along I-S."""
    labels = pd.read_csv(MNI_LABELS, sep="\t").set_index("name")["index"]
    aseg = sitk.GetArrayFromImage(sitk.ReadImage(str(MNI_ASEG)))      # [k, j, i]
    hip = np.isin(aseg, labels[["Left-Hippocampus", "Right-Hippocampus"]].values)
    ven = np.isin(aseg, labels[["Left-Lateral-Ventricle", "Right-Lateral-Ventricle"]].values)
    j = np.nonzero(hip)[1]
    k = np.nonzero(ven)[0]
    lin = lambda v: np.unique(np.round(np.linspace(*np.percentile(v, [10, 90]),
                                                   N_SLICES_PER_PLANE)).astype(int))
    return {"coronal_j": lin(j).tolist(), "axial_k": lin(k).tolist(),
            "hippocampus_label_ids": labels[["Left-Hippocampus", "Right-Hippocampus"]].tolist(),
            "ventricle_label_ids": labels[["Left-Lateral-Ventricle",
                                           "Right-Lateral-Ventricle"]].tolist()}


def _template():
    """Full-head template, its brain-only version, and the two registration masks."""
    fixed = sitk.ReadImage(str(MNI_T1), sitk.sitkFloat32)
    fixed_brain = sitk.ReadImage(str(MNI_BRAIN), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(MNI_BRAIN_MASK), sitk.sitkUInt8)
    r = [int(round(REG_MASK_DILATE_MM / s)) for s in mask.GetSpacing()]
    return fixed, fixed_brain, sitk.BinaryDilate(mask, r), mask


def _run(fixed, moving, tx, mask, shrink, sigma):
    """One Mattes-MI registration stage, optimising `tx` in place. Returns final metric."""
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(64)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.2, SEED)
    R.SetMetricFixedMask(mask)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300, 0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(shrink)
    R.SetSmoothingSigmasPerLevel(sigma)
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx, inPlace=True)
    R.Execute(fixed, moving)
    return R.GetMetricValue()


def _as(kind, tx):
    """Copy centre/matrix/translation of `tx` into a new transform of type `kind`."""
    out = kind() if kind is not sitk.AffineTransform else sitk.AffineTransform(3)
    out.SetCenter(tx.GetCenter()); out.SetMatrix(tx.GetMatrix())
    out.SetTranslation(tx.GetTranslation())
    return out


def register(fixed, fixed_brain, head_mask, brain_mask, head, brain, init=None):
    """Two affines, both mapping template points to subject points.
    1) head -> full-head template inside the brain mask grown by 25 mm (includes skull):
       rigid -> similarity -> affine at 8/4/2 mm. Its determinant is the head-size scale.
    2) brain -> brain template inside the template brain mask, starting from (1),
       affine at 4/2/1 mm. Used for resampling, so the fixed slices hit the same anatomy."""
    coarse = ([8, 4, 2], [4, 2, 1])
    if init is None:
        rig = sitk.Euler3DTransform(sitk.CenteredTransformInitializer(
            fixed, head, sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY))
        _run(fixed, head, rig, head_mask, *coarse)
        sim = _as(sitk.Similarity3DTransform, rig)
        _run(fixed, head, sim, head_mask, *coarse)
        head_aff = _as(sitk.AffineTransform, sim)
    else:            # repair: start from a good head affine of the same subject
        head_aff = _as(sitk.AffineTransform, init)
    head_metric = _run(fixed, head, head_aff, head_mask, *coarse)
    brain_aff = _as(sitk.AffineTransform, head_aff)
    brain_metric = _run(fixed_brain, brain, brain_aff, brain_mask, [4, 2, 1], [2, 1, 0])
    return head_aff, brain_aff, head_metric, brain_metric


def register_one(scan_id: str, positions: dict, init_from: str | None = None) -> dict:
    out_vol = MNI_DIR / f"{scan_id}.npy"
    out_sl = SLICE_DIR / f"{scan_id}.npz"
    if init_from is None and out_vol.exists() and out_sl.exists():
        return {"scan_id": scan_id, "skipped": True}
    t0 = time.time()
    fixed, fixed_brain, head_mask, tbrain_mask = _template()
    head = sitk.ReadImage(str(N4_DIR / f"{scan_id}.nii.gz"), sitk.sitkFloat32)
    mask = sitk.ReadImage(str(MASK_DIR / f"{scan_id}_bet.nii.gz"), sitk.sitkUInt8)
    mask.CopyInformation(head)   # HD-BET keeps the grid; guard against header round-off
    brain = sitk.Mask(head, mask)
    init = None if init_from is None else sitk.AffineTransform(
        sitk.ReadTransform(str(REG_DIR / f"{init_from}_head.tfm")))
    head_tx, tx, head_metric, metric = register(fixed, fixed_brain, head_mask, tbrain_mask,
                                                head, brain, init)
    sitk.WriteTransform(head_tx, str(REG_DIR / f"{scan_id}_head.tfm"))
    sitk.WriteTransform(tx, str(REG_DIR / f"{scan_id}_brain.tfm"))
    det = float(np.linalg.det(np.array(head_tx.GetMatrix()).reshape(3, 3)))

    m = sitk.GetArrayFromImage(mask) > 0
    voxel_ml = float(np.prod(head.GetSpacing())) / 1000.0
    brain_ml = float(m.sum() * voxel_ml)

    vol = sitk.GetArrayFromImage(sitk.Resample(brain, fixed, tx, sitk.sitkLinear, 0.0))
    mvol = sitk.GetArrayFromImage(sitk.Resample(sitk.Cast(mask, sitk.sitkFloat32), fixed, tx,
                                                sitk.sitkLinear, 0.0)) >= 0.5
    lo, hi = np.percentile(vol[mvol], CLIP_PCT)
    vol = np.where(mvol, np.clip((vol - lo) / (hi - lo), 0, 1), 0).astype(np.float16)
    # registration QC: correlation with the template brain inside the template mask
    tmask = sitk.GetArrayFromImage(sitk.ReadImage(str(MNI_BRAIN_MASK))) > 0
    tbrain = sitk.GetArrayFromImage(sitk.ReadImage(str(MNI_BRAIN), sitk.sitkFloat32))
    ncc = float(np.corrcoef(vol[tmask].astype(np.float32), tbrain[tmask])[0, 1])
    dice = float(2 * (mvol & tmask).sum() / (mvol.sum() + tmask.sum()))
    np.save(out_vol, vol)                                         # [k, j, i] template grid
    np.savez_compressed(out_sl,
                        coronal=vol[:, positions["coronal_j"], :].transpose(1, 0, 2),
                        axial=vol[positions["axial_k"], :, :],
                        coronal_j=positions["coronal_j"], axial_k=positions["axial_k"])
    return {"scan_id": scan_id, "skipped": False, "init_from": init_from or "",
            "reg_seconds": round(time.time() - t0, 1),
            "mi_head": float(head_metric), "mi_brain": float(metric), "affine_det": det, "brain_ml_native": brain_ml,
            "brain_ml_scaled": brain_ml / det, "ncc_template": ncc,
            "dice_template_mask": dice, "norm_lo": float(lo), "norm_hi": float(hi)}


def repair(st: pd.DataFrame, dev_limit=10.0, dice_limit=0.93) -> None:
    """Re-register scans whose head scale is > dev_limit % from the subject median or whose
    brain-mask Dice with the template is < dice_limit, starting from the head affine of
    the same subject's scan with the median scale. Accept only if Dice >= 0.94 and the
    scale is within 5% of the subject median; otherwise keep the original and report."""
    st = st.copy()
    st["subject_id"] = st.scan_id.str[:10]
    med = st.groupby("subject_id").affine_det.transform("median")
    st["dev"] = 100 * (st.affine_det / med - 1)
    bad = st[(st.dev.abs() > dev_limit) | (st.dice_template_mask < dice_limit)]
    pos = slice_positions()
    rows = []
    for r in bad.itertuples():
        sib = st[(st.subject_id == r.subject_id) & (st.dev.abs() <= 2)
                 & (st.dice_template_mask >= 0.94)]
        if sib.empty:
            print(f"{r.scan_id}: no good sibling scan; left as is"); continue
        ref = sib.iloc[(sib.affine_det - med[r.Index]).abs().argmin()].scan_id
        backup = {f: f.read_bytes() for f in (MNI_DIR / f"{r.scan_id}.npy",
                                               SLICE_DIR / f"{r.scan_id}.npz",
                                               REG_DIR / f"{r.scan_id}_head.tfm",
                                               REG_DIR / f"{r.scan_id}_brain.tfm")}
        new = register_one(r.scan_id, pos, init_from=ref)
        ok = new["dice_template_mask"] >= 0.94 and \
            abs(100 * (new["affine_det"] / med[r.Index] - 1)) <= 5
        print(f"{r.scan_id}: before det {r.affine_det:.3f} (dev {r.dev:+.1f}%) "
              f"Dice {r.dice_template_mask:.3f} | after (init {ref}) det "
              f"{new['affine_det']:.3f} Dice {new['dice_template_mask']:.3f} -> "
              f"{'ACCEPTED' if ok else 'REJECTED, original kept'}")
        if ok:
            rows.append(new)
        else:
            for f, b in backup.items():
                f.write_bytes(b)
    if rows:
        new = pd.DataFrame(rows)
        f = PROCESSED / "register_stats.csv"
        old = pd.read_csv(f)
        pd.concat([old[~old.scan_id.isin(new.scan_id)], new]).to_csv(f, index=False)


def _map(fn, args, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, *a) for a in args]
        for i, f in enumerate(futs, 1):
            r = f.result()
            if i % 25 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} done", flush=True)
            yield r


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["n4", "bet", "register", "repair", "qc"])
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for d in (N4_DIR, MASK_DIR, REG_DIR, MNI_DIR, SLICE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    scans = build_scan_index()
    if args.limit:
        scans = scans.head(args.limit)

    if args.stage == "n4":
        rows = list(_map(n4_one, zip(scans.scan_id, scans.path), args.workers))
        new = pd.DataFrame([r for r in rows if not r["skipped"]])
        if len(new):
            f = PROCESSED / "n4_stats.csv"
            old = pd.read_csv(f) if f.exists() else pd.DataFrame()
            pd.concat([old, new]).drop_duplicates("scan_id", keep="last").to_csv(f, index=False)
            print(new.describe().round(3).to_string())
    elif args.stage == "bet":
        run_bet(scans)
    elif args.stage == "register":
        has_mask = scans.scan_id.map(lambda s: (MASK_DIR / f"{s}_bet.nii.gz").exists())
        if not has_mask.all():
            print(f"{(~has_mask).sum()} scans have no brain mask yet; registering the "
                  f"{has_mask.sum()} that do.")
        scans = scans[has_mask]
        pos = slice_positions()
        (PROCESSED / "slice_positions.json").write_text(json.dumps(pos, indent=2))
        print("slice positions:", pos)
        rows = list(_map(register_one, [(s, pos) for s in scans.scan_id], args.workers))
        new = pd.DataFrame([r for r in rows if not r["skipped"]])
        if len(new):
            f = PROCESSED / "register_stats.csv"
            old = pd.read_csv(f) if f.exists() else pd.DataFrame()
            pd.concat([old, new]).drop_duplicates("scan_id", keep="last").to_csv(f, index=False)
            print(new.describe().round(3).to_string())
    elif args.stage == "repair":
        repair(pd.read_csv(PROCESSED / "register_stats.csv"))
    else:
        from src.preprocess_qc import main as qc_main
        qc_main()


if __name__ == "__main__":
    main()
