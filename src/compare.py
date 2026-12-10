"""Step 7: leakage comparison table and figure.

Every row is recomputed from saved out-of-fold predictions so all models get the same
treatment:
  AUC with a 95% CI from a stratified bootstrap over subjects (cluster bootstrap when the
  rows are slices or scans, because rows of one person are not independent);
  Brier score (mean squared error of the probability; lower is better) - shows
  over-confidence that AUC hides once AUC is near its ceiling;
  for subject-level rows, a paired bootstrap of the AUC difference against the rigorous
  CNN and against the volumetric baseline (same 69 people resampled in both).
Rigorous rows use probabilities averaged over CV repeats; the per-repeat mean AUC is also
reported, because the repeat average is a small ensemble.

    python -m src.compare
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.cnn import aggregate
from src.config import FIGURES, N_BOOTSTRAP, RESULTS, SEED
from src.metrics import summarise
from src.plotting import BLUE, INK_2, ORANGE, set_style

PUB = RESULTS / "public"


def _naive(protocol: str, level: str):
    f = RESULTS / f"{protocol}_slice_predictions.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    if level == "slice":
        return t[["subject_id", "y", "prob"]]
    return aggregate(t[["scan_id", "subject_id", "y"]], t.prob.values, level)


def _rigorous(protocol: str, col: str):
    f = RESULTS / f"{protocol}_subject_predictions.csv"
    if not f.exists():
        return None, None
    t = pd.read_csv(f)
    per_rep = [roc_auc_score(g.y, g[col]) for _, g in t.groupby("repeat")]
    mean = t.groupby(["subject_id", "y"], as_index=False)[col].mean().rename(
        columns={col: "prob"})
    return mean, per_rep


def _baseline():
    f = RESULTS / "step4_baseline_predictions.csv"
    if not f.exists():
        return None
    return pd.read_csv(f).rename(columns={"oof_prob": "prob"})[["subject_id", "y", "prob"]]


# label, kind, level, loader
ROWS = [
    ("Volumetric baseline (2 volumes + age + sex)", "reference", "subject", _baseline),
    ("Naive CNN, slice split: slice-level", "naive", "slice", lambda: _naive("naive_slice", "slice")),
    ("Naive CNN, slice split: subject-level", "naive", "subject",
     lambda: _naive("naive_slice", "subject")),
    ("Naive CNN, scan split: scan-level", "naive", "scan", lambda: _naive("naive_scan", "scan")),
    ("Naive CNN, scan split: subject-level", "naive", "subject",
     lambda: _naive("naive_scan", "subject")),
    ("Rigorous CNN, subject split: all scans", "rigorous", "subject",
     lambda: _rigorous("rigorous", "prob")),
    ("Rigorous CNN, subject split: baseline scan only", "rigorous", "subject",
     lambda: _rigorous("rigorous", "prob_baseline_scan")),
    ("Rigorous CNN trained on baseline scans only", "rigorous", "subject",
     lambda: _rigorous("rigorous_base", "prob")),
]
REF_RIGOROUS = "Rigorous CNN, subject split: all scans"
REF_BASELINE = "Volumetric baseline (2 volumes + age + sex)"


def paired_auc_diff(a: pd.DataFrame, b: pd.DataFrame, n_boot=N_BOOTSTRAP, seed=SEED):
    """AUC(a) - AUC(b) on the same subjects; stratified bootstrap over subjects."""
    m = a.merge(b, on=["subject_id", "y"], suffixes=("_a", "_b"))
    y, pa, pb = m.y.values, m.prob_a.values, m.prob_b.values
    d0 = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    ds = np.empty(n_boot)
    for i in range(n_boot):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        ds[i] = roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))   # two-sided bootstrap p
    return float(d0), float(lo), float(hi), float(p)


def main() -> None:
    set_style()
    rows, preds = [], {}
    for label, kind, level, load in ROWS:
        out = load()
        d, per_rep = out if isinstance(out, tuple) else (out, None)
        if d is None:
            continue
        preds[label] = d
        groups = d.subject_id.values if level in ("slice", "scan") else None
        s = summarise(d.y.values, d.prob.values, groups=groups)
        rows.append({"model": label, "kind": kind, "level": level, "n_units": s["n"],
                     "auc": s["auc"], "ci_low": s["auc_ci_low"], "ci_high": s["auc_ci_high"],
                     "auc_per_repeat_mean": np.mean(per_rep) if per_rep else np.nan,
                     "auc_per_repeat_sd": np.std(per_rep, ddof=1) if per_rep else np.nan,
                     "brier": float(np.mean((d.prob.values - d.y.values) ** 2)),
                     "sensitivity": s["sensitivity"], "specificity": s["specificity"],
                     "balanced_accuracy": s["balanced_accuracy"]})
    df = pd.DataFrame(rows)

    for ref, name in ((REF_RIGOROUS, "vs_rigorous"), (REF_BASELINE, "vs_baseline")):
        if ref not in preds:
            continue
        for i, r in df.iterrows():
            if r.level == "subject" and r.model != ref:
                d0, lo, hi, p = paired_auc_diff(preds[r.model], preds[ref])
                df.loc[i, [f"auc_diff_{name}", f"diff_{name}_ci_low", f"diff_{name}_ci_high",
                           f"diff_{name}_p"]] = [d0, lo, hi, p]
    df.round(4).to_csv(PUB / "step7_comparison.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 0.55 * len(df) + 1.8),
                                  gridspec_kw={"width_ratios": [3, 1.3]}, sharey=True)
    colours = {"naive": ORANGE, "rigorous": BLUE, "reference": INK_2}
    for i, r in enumerate(df.itertuples()):
        yv = len(df) - 1 - i
        c = colours[r.kind]
        ax.plot([r.ci_low, r.ci_high], [yv, yv], color=c, lw=2)
        ax.plot(r.auc, yv, "o", color=c, ms=8, mec="white", mew=1.5)
        ax.text(1.005, yv, f"{r.auc:.3f}", va="center", fontsize=9, color=INK_2)
        ax2.barh(yv, r.brier, color=c, height=0.55)
        ax2.text(r.brier + 0.003, yv, f"{r.brier:.3f}", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(range(len(df))[::-1], df.model, fontsize=9)
    ax.set_xlim(min(0.75, df.ci_low.min() - 0.02), 1.0)
    ax.set_xlabel("AUC (dot), 95% CI from bootstrap over people (line); chance = 0.5, "
                  "off scale")
    ax.set_title("Orange: naive splits (same person in train and test). Blue: split by "
                 "person. Grey: volumetric baseline.", fontsize=9, loc="left")
    ax2.set_xlabel("Brier score (lower = better calibrated)")
    ax2.set_xlim(0, max(0.2, df.brier.max() * 1.3))
    ax2.set_title("Confidence error", fontsize=9, loc="left")
    fig.suptitle("Subject-level leakage: same model, same data, only the split differs",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(FIGURES / "step7_leakage_comparison.png"); plt.close(fig)


if __name__ == "__main__":
    main()
