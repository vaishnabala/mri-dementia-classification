"""Streamlit app: results, leakage comparison, atrophy, Grad-CAM viewer.

    streamlit run app/app.py

Research demo only. Public pages read group-level results from results/public/ and
figures/. The Grad-CAM viewer needs the local (private) processed data and model weights
and shows nothing if they are absent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import FIGURES, MODELS, RESULTS, SLICE_DIR  # noqa: E402

PUB = RESULTS / "public"
DISCLAIMER = ("**Research demo, not for diagnosis.** Models were trained on 69 people from "
              "one site (MIRIAD) with established mild-to-moderate Alzheimer's disease. They "
              "have not been validated for clinical use and must not be used to make "
              "decisions about any person.")

st.set_page_config(page_title="MRI leakage study (MIRIAD)", layout="wide")
st.title("Subject-level leakage in MRI-based Alzheimer's classification")
st.warning(DISCLAIMER)


def load(name):
    f = PUB / name
    return json.loads(f.read_text()) if f.exists() else None


def fig(name, caption=None):
    f = FIGURES / name
    if f.exists():
        st.image(str(f), caption=caption, width="stretch")
    else:
        st.info(f"{name} not generated yet.")


page = st.sidebar.radio("Page", ["Summary", "Leakage comparison", "Atrophy over time",
                                 "Grad-CAM viewer", "Data & methods"])

if page in ("Summary", "Leakage comparison"):
    comp = PUB / "step7_comparison.csv"
    if comp.exists():
        c = pd.read_csv(comp)
        tab = pd.DataFrame({
            "Model / evaluation level": c.model,
            "AUC": c.auc.round(3),
            "95% CI": [f"{a:.3f}-{b:.3f}" for a, b in zip(c.ci_low, c.ci_high)],
            "AUC per CV repeat": [f"{m:.3f} ± {s:.3f}" if pd.notna(m) else ""
                                  for m, s in zip(c.auc_per_repeat_mean, c.auc_per_repeat_sd)],
            "Brier": c.brier.round(3),
            "Sensitivity": c.sensitivity.round(3), "Specificity": c.specificity.round(3),
            "Balanced acc.": c.balanced_accuracy.round(3), "n": c.n_units})
        st.subheader("Performance (out-of-fold)")
        st.dataframe(tab, hide_index=True, width="stretch")
        st.caption("CIs: stratified bootstrap over people (whole people resampled for slice- "
                   "and scan-level rows). Brier score: mean squared error of the predicted "
                   "probability; lower is better. Rigorous rows average probabilities over "
                   "3 CV repeats; the per-repeat AUC is the single-model estimate.")
    else:
        st.info("Results not generated yet. Run python -m src.compare.")
    perm = load("steps5_7_permutation.json")
    if perm and "p_value" in perm:
        st.write(f"Permutation test (labels shuffled across subjects, "
                 f"{len(perm['perm_aucs'])} permutations): mean null AUC "
                 f"{np.mean(perm['perm_aucs']):.3f}; p = {perm['p_value']:.3f}.")
    if page == "Leakage comparison":
        fig("step7_leakage_comparison.png")

elif page == "Atrophy over time":
    fig("step8_group_atrophy.png")
    d = load("step8_longitudinal.json")
    if d:
        r = d["lme_percent_per_year"]
        st.subheader("Annual change in brain tissue volume (mixed-effects model)")
        st.dataframe(pd.DataFrame(r).T.round(3), width="stretch")
        st.subheader("Same-day scan-rescan reliability")
        st.dataframe(pd.DataFrame(d["reliability_same_day"]).T.round(4),
                     width="stretch")
        st.subheader("Sample size per arm (25% slowing of atrophy, 80% power; rates from up to 2 years of scans)")
        st.json(d["sample_size_per_arm_25pct_80power"])

elif page == "Grad-CAM viewer":
    fig("step9_gradcam_group.png", "Group-average attention drawn on the MNI template")
    preds = RESULTS / "rigorous_subject_predictions.csv"
    weights = sorted(MODELS.glob("rigorous_seed*_fold*.pt"))
    if not (preds.exists() and weights and SLICE_DIR.exists()):
        st.info("Individual viewer needs the local processed data and model weights "
                "(not distributed).")
    else:
        import torch
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

        from src.cnn import _to_square, make_model, to_input
        from src.config import CNN
        from src.data import baseline_scans, build_scan_index

        p = pd.read_csv(preds)
        p = p[p["repeat"] == 0].set_index("subject_id")
        subj = st.selectbox("Subject (out-of-fold prediction)", sorted(p.index))
        plane = st.radio("Plane", ["coronal", "axial"], horizontal=True)
        k = st.slider("Slice", 0, 7, 4)
        fold = next(i for i, w in enumerate(weights)
                    if subj in json.loads(w.with_name(w.stem + "_test_subjects.json")
                                          .read_text()))
        scan = baseline_scans(build_scan_index()).set_index("subject_id").loc[subj, "scan_id"]
        img = np.load(SLICE_DIR / f"{scan}.npz")[plane][k].astype(np.float32)
        x = torch.from_numpy(_to_square(np.flipud(img), CNN["image_size"]))[None, None]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = make_model().to(dev)
        model.load_state_dict(torch.load(weights[fold], map_location=dev, weights_only=True))
        model.eval()
        xin = to_input(x.to(dev))
        with torch.no_grad():
            prob = torch.sigmoid(model(xin)).item()
        cam = GradCAM(model=model, target_layers=[model.layer4[-1]])(
            input_tensor=xin, targets=[BinaryClassifierOutputTarget(int(prob >= 0.5))])[0]
        import matplotlib.pyplot as plt
        f, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(x[0, 0], cmap="gray"); ax[0].set_title("Input slice"); ax[0].axis("off")
        ax[1].imshow(x[0, 0], cmap="gray")
        ax[1].imshow(np.ma.masked_less(cam, 0.05), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        ax[1].set_title("Grad-CAM"); ax[1].axis("off")
        st.pyplot(f)
        st.write(f"True group: **{'AD' if p.loc[subj, 'y'] else 'Control'}**; slice "
                 f"p(AD) = {prob:.2f}; subject-level out-of-fold p(AD) = "
                 f"{p.loc[subj, 'prob']:.2f} (fold model that never saw this subject).")

else:
    st.markdown("""
**Data.** MIRIAD (Malone et al., 2013, *NeuroImage* 70:33-36): 69 people (46 mild-moderate
AD, 23 controls), 708 T1 MRI scans over up to 2 years, one centre. Data are not
distributed with this project.

**Acknowledgement.** Data used in the preparation of this article were obtained from the MIRIAD database (http://miriad.drc.ion.ucl.ac.uk). The MIRIAD investigators did not participate in analysis or writing of this report. The MIRIAD dataset is made available through the support of the UK Alzheimer's Society (Grant RF116). The original data collection was funded through an unrestricted educational grant from GlaxoSmithKline (Grant 6GKC).

**Reference.** Malone IB, Cash D, Ridgway GR, Macmanus DG, Ourselin S, Fox NC, Schott JM. MIRIAD-Public release of a multiple time point Alzheimer's MR imaging dataset. Neuroimage. 2012 Dec 28;70C:33-36 doi:10.1016/j.neuroimage.2012.12.044.

**Pipeline.** N4 bias correction → HD-BET brain extraction → affine registration to
MNI152 → intensity normalisation → fixed coronal (hippocampus) and axial (ventricle) slices
→ ResNet18 (ImageNet weights).

**Leakage.** The naive pipelines split slices or scans at random, so the same person is in
training and test. The rigorous pipeline splits by person (StratifiedGroupKFold), uses
person-level inner validation for early stopping, and averages predictions per person.
""")
    fig("step3_slice_positions.png")
