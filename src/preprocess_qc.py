"""Step 3 QC figures.

Public:  figures/step3_slice_positions.png (template only, no participant data)
         figures/step3_preprocessing_qc.png (per-scan QC metrics, group level)
Private: figures/private/step3_pipeline_examples.png, step3_worst_registrations.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

from src.config import (FIGURES, FIGURES_PRIVATE, MASK_DIR, MNI_ASEG, MNI_BRAIN, MNI_DIR,
                        MNI_LABELS, N4_DIR, PROCESSED, RAW, SEED)
from src.data import baseline_scans, build_scan_index
from src.plotting import AQUA, BLUE, INK_2, ORANGE, set_style


def _off(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_slice_positions(pos: dict) -> None:
    t = sitk.GetArrayFromImage(sitk.ReadImage(str(MNI_BRAIN), sitk.sitkFloat32))   # [k,j,i]
    aseg = sitk.GetArrayFromImage(sitk.ReadImage(str(MNI_ASEG)))
    hip = np.isin(aseg, pos["hippocampus_label_ids"])
    ven = np.isin(aseg, pos["ventricle_label_ids"])
    mid_i = t.shape[2] // 2
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    # sagittal: rows k (I-S), columns j (P-A); flip so superior is up
    sag = np.flipud(t[:, :, mid_i])
    axes[0].imshow(sag, cmap="gray")
    for j in pos["coronal_j"]:
        axes[0].axvline(j, color=ORANGE, lw=1)
    for k in pos["axial_k"]:
        axes[0].axhline(t.shape[0] - 1 - k, color=BLUE, lw=1)
    axes[0].set_title("Sagittal: coronal slices (orange),\naxial slices (blue)", fontsize=10)
    jc = pos["coronal_j"][len(pos["coronal_j"]) // 2]
    axes[1].imshow(np.flipud(t[:, jc, :]), cmap="gray")
    axes[1].contour(np.flipud(hip[:, jc, :]), levels=[0.5], colors=[ORANGE], linewidths=1.2)
    axes[1].set_title("Middle coronal slice,\nhippocampus outlined", fontsize=10)
    kc = pos["axial_k"][len(pos["axial_k"]) // 2]
    axes[2].imshow(np.flipud(t[kc, :, :]), cmap="gray")
    axes[2].contour(np.flipud(ven[kc, :, :]), levels=[0.5], colors=[BLUE], linewidths=1.2)
    axes[2].set_title("Middle axial slice,\nlateral ventricles outlined", fontsize=10)
    for ax in axes:
        _off(ax)
    fig.suptitle("Fixed slice positions on the MNI152 2009c template (aseg labels)",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGURES / "step3_slice_positions.png"); plt.close(fig)


def plot_metrics(st: pd.DataFrame) -> None:
    cols = [("ncc_template", "Correlation with template brain"),
            ("dice_template_mask", "Dice: brain mask vs template mask"),
            ("affine_det", "Affine scale (subject / template volume)"),
            ("brain_ml_scaled", "Brain volume, head-size scaled (mL)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, (c, label) in zip(axes.flat, cols):
        bins = np.linspace(st[c].min(), st[c].max(), 36)
        for g, col in (("AD", ORANGE), ("HC", BLUE)):
            ax.hist(st.loc[st.group == g, c], bins=bins, color=col, alpha=0.85,
                    histtype="step", linewidth=2, label=f"{g} ({(st.group == g).sum()} scans)")
        ax.set_xlabel(label); ax.set_ylabel("Scans"); ax.set_title(label, fontsize=10)
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Preprocessing QC metrics per scan", x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGURES / "step3_preprocessing_qc.png"); plt.close(fig)


def _raw_coronal(path, frac=0.5):
    img = sitk.DICOMOrient(sitk.ReadImage(str(path), sitk.sitkFloat32), "LPS")
    a = sitk.GetArrayFromImage(img)               # [k(S..), j(P..), i(L..)] for LPS
    return a, img.GetSpacing()


def plot_examples(rows: pd.DataFrame, pos: dict, out, title: str) -> None:
    jc = pos["coronal_j"][len(pos["coronal_j"]) // 2]
    kc = pos["axial_k"][len(pos["axial_k"]) // 2]
    fig, axes = plt.subplots(len(rows), 5, figsize=(14, 2.9 * len(rows)), squeeze=False)
    heads = ["raw (native)", "N4 corrected", "HD-BET mask", "MNI coronal (hippocampus)",
             "MNI axial (ventricles)"]
    for r, ax_row in zip(rows.itertuples(), axes):
        raw = sitk.GetArrayFromImage(sitk.DICOMOrient(
            sitk.ReadImage(str(RAW / r.path), sitk.sitkFloat32), "LPS"))
        n4 = sitk.GetArrayFromImage(sitk.ReadImage(str(N4_DIR / f"{r.scan_id}.nii.gz")))
        mask = sitk.GetArrayFromImage(sitk.ReadImage(str(MASK_DIR / f"{r.scan_id}_bet.nii.gz")))
        vol = np.load(MNI_DIR / f"{r.scan_id}.npy").astype(np.float32)
        j = raw.shape[1] // 2
        sp = sitk.ReadImage(str(N4_DIR / f"{r.scan_id}.nii.gz")).GetSpacing()
        asp = sp[2] / sp[0]
        for ax, im, a in ((ax_row[0], raw[:, j, :], asp), (ax_row[1], n4[:, j, :], asp)):
            ax.imshow(np.flipud(im), cmap="gray", aspect=a,
                      vmax=np.percentile(im, 99.5))
        ax_row[2].imshow(np.flipud(n4[:, j, :]), cmap="gray", aspect=asp,
                         vmax=np.percentile(n4[:, j, :], 99.5))
        ax_row[2].contour(np.flipud(mask[:, j, :]), levels=[0.5], colors=[AQUA],
                          linewidths=1)
        ax_row[3].imshow(np.flipud(vol[:, jc, :]), cmap="gray", vmin=0, vmax=1)
        ax_row[4].imshow(np.flipud(vol[kc, :, :]), cmap="gray", vmin=0, vmax=1)
        for c, ax in enumerate(ax_row):
            _off(ax)
            ax.set_title(f"{r.scan_id}\n{heads[c]}" if c == 0 else heads[c], fontsize=8)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> None:
    set_style()
    pos = json.loads((PROCESSED / "slice_positions.json").read_text())
    plot_slice_positions(pos)
    idx = build_scan_index()
    st = pd.read_csv(PROCESSED / "register_stats.csv").merge(idx, on="scan_id")
    n4 = pd.read_csv(PROCESSED / "n4_stats.csv")
    plot_metrics(st)
    base = baseline_scans(idx)
    base = base[base.scan_id.isin(st.scan_id)]
    rng = np.random.default_rng(SEED)
    pick = pd.concat([base[base.group == g].iloc[
        rng.choice((base.group == g).sum(), min(2, (base.group == g).sum()), replace=False)]
        for g in ("AD", "HC")])
    plot_examples(pick, pos, FIGURES_PRIVATE / "step3_pipeline_examples.png",
                  "Preprocessing: random baseline scans (2 AD, 2 HC)")
    worst = st.nsmallest(4, "ncc_template")
    plot_examples(worst, pos, FIGURES_PRIVATE / "step3_worst_registrations.png",
                  "Preprocessing: 4 scans with lowest template correlation")
    summary = {
        "n_scans": len(st),
        "n4_bias_p05_p95_median": [round(n4.bias_p05.median(), 3),
                                   round(n4.bias_p95.median(), 3)],
        "ncc_template": st.ncc_template.describe().round(3).to_dict(),
        "dice_template_mask": st.dice_template_mask.describe().round(3).to_dict(),
        "affine_det": st.affine_det.describe().round(3).to_dict(),
        "brain_ml_native_by_group": st.groupby("group").brain_ml_native.describe().round(0
                                                                ).to_dict(orient="index"),
        "lowest_ncc": st.nsmallest(5, "ncc_template")[["ncc_template", "dice_template_mask"]
                                                      ].round(3).values.tolist(),
        "slice_positions": {k: pos[k] for k in ("coronal_j", "axial_k")},
    }
    from src.config import RESULTS
    (RESULTS / "public" / "step3_preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print("\nLowest template correlation (local only):")
    print(worst[["scan_id", "ncc_template", "dice_template_mask", "affine_det"]].to_string(
        index=False))
