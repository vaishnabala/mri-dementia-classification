"""Step 9: Grad-CAM on the rigorous models (repeat 0, one model per fold).

Each subject's baseline-scan slices are explained by the fold model that had the
subject in its *test* set. All images share the MNI template grid, so attention can be
measured against template anatomy:
  share of CAM mass inside the hippocampus labels (coronal slices),
  inside the lateral-ventricle labels (axial slices), inside the brain mask,
  and outside the brain (background),
each compared with the area share (what uniform attention would give): enrichment = mass
share / area share (> 1 means more attention than chance).

Public figure: group-average CAMs drawn on the MNI template (no participant images).
Private figure: individual overlays for correct and incorrect subjects.

    python -m src.explain
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

from src.cnn import _to_square, load_slices, make_model, to_input
from src.config import (CNN, FIGURES, FIGURES_PRIVATE, MNI_ASEG, MNI_BRAIN, MNI_BRAIN_MASK,
                        MODELS, PROCESSED, RESULTS, SEED)
from src.data import baseline_scans, build_scan_index
from src.plotting import INK_2, set_style
from src.utils import get_device

TAG = "rigorous"


def template_slices(pos: dict, size: int):
    """Template image, brain mask, hippocampus and ventricle masks at the fixed slices,
    transformed exactly like the CNN inputs (flipud, pad to square, resize)."""
    rd = lambda f: sitk.GetArrayFromImage(sitk.ReadImage(str(f), sitk.sitkFloat32))
    t, m, a = rd(MNI_BRAIN), rd(MNI_BRAIN_MASK), rd(MNI_ASEG)
    hip = np.isin(a, pos["hippocampus_label_ids"]).astype(np.float32)
    ven = np.isin(a, pos["ventricle_label_ids"]).astype(np.float32)
    out = {}
    for plane, key in (("coronal", "coronal_j"), ("axial", "axial_k")):
        take = (lambda v, i: v[:, i, :]) if plane == "coronal" else (lambda v, i: v[i])
        out[plane] = {name: np.stack([_to_square(np.flipud(take(v, i)), size)
                                      for i in pos[key]])
                      for name, v in (("t1", t / t.max()), ("brain", m), ("hip", hip),
                                      ("vent", ven))}
        for k in ("brain", "hip", "vent"):
            out[plane][k] = out[plane][k] > 0.5
    return out


def attention_stats(cam: np.ndarray, roi: np.ndarray, brain: np.ndarray) -> dict:
    tot = cam.sum() + 1e-12
    return {"roi_mass": float(cam[roi].sum() / tot), "roi_area": float(roi.mean()),
            "brain_mass": float(cam[brain].sum() / tot), "brain_area": float(brain.mean()),
            "background_mass": float(cam[~brain].sum() / tot)}


def public_summary(df: pd.DataFrame, summ: pd.DataFrame) -> dict:
    """Group-level attention summary (no subject identifiers)."""
    cols = ["roi_mass", "roi_area", "roi_enrichment", "brain_mass", "brain_area",
            "brain_enrichment", "background_mass"]
    overall = df.groupby("plane")[cols].mean().round(3).to_dict(orient="index")
    for plane, g in df.groupby("plane"):
        overall[plane]["share_subjects_roi_enrichment_gt1"] = round(
            float((g.roi_enrichment > 1).mean()), 3)
    return {"by_plane": overall,
            "by_plane_and_outcome": {f"{a}|{b}": {f"{c[0]}_{c[1]}": v for c, v in r.items()}
                                     for (a, b), r in summ.iterrows()},
            "n_subjects": int(df.subject_id.nunique()),
            "outcome_counts": df.drop_duplicates("subject_id").outcome.value_counts().to_dict(),
            "cam_resolution": f"layer4 feature map {CNN['image_size'] // 32}x"
                              f"{CNN['image_size'] // 32} upsampled to the input size",
            "roi_by_plane": {"coronal": "hippocampus", "axial": "lateral ventricles"}}


def main() -> None:
    set_style()
    device = get_device()
    size = CNN["image_size"]
    pos = json.loads((PROCESSED / "slice_positions.json").read_text())
    tpl = template_slices(pos, size)
    pred = pd.read_csv(RESULTS / f"{TAG}_subject_predictions.csv")
    pred = pred[pred["repeat"] == 0].set_index("subject_id")
    scans = baseline_scans(build_scan_index())
    images, table = load_slices(scans, size)

    rows, cams = [], {}
    for fold in range(5):
        wfile = next(MODELS.glob(f"{TAG}_seed*_fold{fold}.pt"))
        test = json.loads(wfile.with_name(wfile.stem + "_test_subjects.json").read_text())
        model = make_model().to(device)
        model.load_state_dict(torch.load(wfile, map_location=device, weights_only=True))
        model.eval()
        cam_fn = GradCAM(model=model, target_layers=[model.layer4[-1]])
        for s in test:
            idx = np.flatnonzero(table.subject_id == s)
            x = to_input(images[idx].float().unsqueeze(1).to(device))
            # explain the predicted class: AD logit for predicted AD, -logit for HC
            is_ad_pred = pred.loc[s, "prob"] >= 0.5
            g = cam_fn(input_tensor=x,
                       targets=[BinaryClassifierOutputTarget(int(is_ad_pred))] * len(idx))
            cams[s] = {"plane": table.plane.values[idx], "slice": table.slice.values[idx],
                       "cam": g, "img": images[idx].float().numpy()}
            y, p = int(pred.loc[s, "y"]), float(pred.loc[s, "prob"])
            outcome = {(1, True): "TP", (0, False): "TN", (1, False): "FN",
                       (0, True): "FP"}[(y, bool(is_ad_pred))]
            for plane, roi in (("coronal", "hip"), ("axial", "vent")):
                sel = cams[s]["plane"] == plane
                c = g[sel]
                k = cams[s]["slice"][sel]
                st = attention_stats(c, tpl[plane][roi][k], tpl[plane]["brain"][k])
                rows.append({"subject_id": s, "y": y, "prob": p, "outcome": outcome,
                             "plane": plane, "roi": roi, **st})
    df = pd.DataFrame(rows)
    df["roi_enrichment"] = df.roi_mass / df.roi_area
    df["brain_enrichment"] = df.brain_mass / df.brain_area
    df.to_csv(RESULTS / "step9_gradcam_attention.csv", index=False)        # local only
    summ = df.groupby(["plane", "outcome"])[["roi_mass", "roi_area", "roi_enrichment",
                                             "brain_mass", "background_mass"]].agg(
        ["mean", "count"]).round(3)
    res = public_summary(df, summ)
    (RESULTS / "public" / "step9_gradcam.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # public: group-average CAM on the template (middle slice of each plane)
    groups = {"Correct (TP + TN)": df[df.outcome.isin(["TP", "TN"])].subject_id.unique(),
              "Incorrect (FN + FP)": df[df.outcome.isin(["FN", "FP"])].subject_id.unique()}
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for r, (gname, subs) in enumerate(groups.items()):
        for c, (plane, roi) in enumerate((("coronal", "hip"), ("axial", "vent"))):
            ax = axes[r, c]
            k = len(pos["coronal_j"] if plane == "coronal" else pos["axial_k"]) // 2
            ax.imshow(tpl[plane]["t1"][k], cmap="gray")
            if len(subs):
                m = np.mean([cams[s]["cam"][(cams[s]["plane"] == plane)
                                            & (cams[s]["slice"] == k)][0] for s in subs], 0)
                ax.imshow(np.ma.masked_less(m, 0.05), cmap="inferno", alpha=0.55, vmin=0,
                          vmax=1)
            ax.contour(tpl[plane][roi][k], levels=[0.5], colors="cyan", linewidths=1)
            ax.set_title(f"{gname}, n = {len(subs)}\n{plane} slice; cyan = "
                         f"{'hippocampus' if roi == 'hip' else 'lateral ventricles'}",
                         fontsize=9)
            ax.axis("off")
    fig.suptitle("Mean Grad-CAM attention of the rigorous CNN, drawn on the MNI template",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGURES / "step9_gradcam_group.png"); plt.close(fig)

    # private: individual overlays (2 TP, 2 TN, up to 4 misclassified)
    rng = np.random.default_rng(SEED)
    one = df.drop_duplicates("subject_id").set_index("subject_id")
    pick = []
    for o, n in (("TP", 2), ("TN", 2), ("FN", 2), ("FP", 2)):
        cand = one.index[one.outcome == o].tolist()
        pick += [(s, o) for s in rng.permutation(cand)[:n]]
    if pick:
        fig, axes = plt.subplots(len(pick), 2, figsize=(7, 3.4 * len(pick)), squeeze=False)
        for (s, o), row in zip(pick, axes):
            for ax, plane in zip(row, ("coronal", "axial")):
                k = len(pos["coronal_j"]) // 2
                sel = np.flatnonzero((cams[s]["plane"] == plane) & (cams[s]["slice"] == k))[0]
                ax.imshow(cams[s]["img"][sel], cmap="gray")
                ax.imshow(np.ma.masked_less(cams[s]["cam"][sel], 0.05), cmap="inferno",
                          alpha=0.5, vmin=0, vmax=1)
                ax.set_title(f"{s} {o} p(AD) = {one.loc[s, 'prob']:.2f}\n{plane}", fontsize=8)
                ax.axis("off")
        fig.tight_layout(); fig.savefig(FIGURES_PRIVATE / "step9_gradcam_individuals.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
