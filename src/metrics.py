"""Subject-level evaluation shared by every model (baseline, naive CNN, rigorous CNN)."""
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from src.config import N_BOOTSTRAP, SEED


def bootstrap_auc_ci(y, p, n_boot: int = N_BOOTSTRAP, seed: int = SEED, alpha: float = 0.05,
                     groups=None):
    """Percentile CI for AUC, stratified by class so every replicate has both classes.

    groups=None: rows are subjects; rows are resampled.
    groups given (e.g. subject id per slice or scan): cluster bootstrap. Whole subjects are
    resampled within class and all their rows kept, because rows of one subject are not
    independent. Bootstrapping slices directly would give falsely narrow intervals.
    """
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(y))
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    g_label = np.array([y[r[0]] for r in rows_of])
    if any(len(np.unique(y[r])) > 1 for r in rows_of):
        raise ValueError("a group has mixed labels")
    pos, neg = np.flatnonzero(g_label == 1), np.flatnonzero(g_label == 0)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        gs = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        idx = np.concatenate([rows_of[g] for g in gs])
        aucs[b] = roc_auc_score(y[idx], p[idx])
    lo, hi = np.percentile(aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(roc_auc_score(y, p)), float(lo), float(hi)


def threshold_metrics(y, p, threshold: float = 0.5) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, (np.asarray(p) >= threshold).astype(int),
                                      labels=[0, 1]).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return {"threshold": threshold, "sensitivity": float(sens), "specificity": float(spec),
            "balanced_accuracy": float((sens + spec) / 2),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def summarise(y, p, threshold: float = 0.5, groups=None) -> dict:
    """groups: subject id per row when rows are slices or scans (cluster bootstrap)."""
    auc, lo, hi = bootstrap_auc_ci(y, p, groups=groups)
    out = {"n": int(len(y)), "n_pos": int(np.sum(y)), "auc": auc, "auc_ci_low": lo,
           "auc_ci_high": hi, **threshold_metrics(y, p, threshold)}
    out["ci_resampling_unit"] = "subject (cluster)" if groups is not None else "row"
    return out
