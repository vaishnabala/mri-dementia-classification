"""Step 4: volumetric + demographic baseline. One row per subject (baseline scan).

Features (pre-specified, no tuning): head-size-normalised parenchymal volume (GM + WM),
head-size-normalised ventricular CSF proxy, age, sex. MMSE and CDR are never used:
they are part of how the diagnosis is made (label leakage).
Model: standardise -> L2 logistic regression (C = 1). Evaluation: 20 x repeated stratified
5-fold CV at subject level; AUC with 95% stratified bootstrap CI on the out-of-fold
probabilities averaged over repeats.

    python -m src.baseline
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import LABEL_DEFINING_COLUMNS, N_FOLDS, PROCESSED, RESULTS, SEED
from src.data import baseline_scans
from src.metrics import summarise

N_REPEATS = 20
FEATURES = ["parenchyma_norm", "vent_csf_norm", "age", "sex_male"]


def load_baseline_table() -> pd.DataFrame:
    f = pd.read_csv(PROCESSED / "scan_features.csv")
    f["parenchyma_norm"] = f["gm_norm"] + f["wm_norm"]
    f["sex_male"] = (f["sex"] == "M").astype(int)
    f["y"] = (f["group"] == "AD").astype(int)
    b = baseline_scans(f)
    assert b["subject_id"].is_unique and len(b) == 69
    assert not set(FEATURES) & set(LABEL_DEFINING_COLUMNS)
    return b


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def cross_validate(X: np.ndarray, y: np.ndarray):
    """Out-of-fold probabilities for each repeat; returns (n_repeats x n) array."""
    cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    oof = np.full((N_REPEATS, len(y)), np.nan)
    for i, (tr, te) in enumerate(cv.split(X, y)):
        oof[i // N_FOLDS, te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def main() -> None:
    b = load_baseline_table()
    y = b["y"].to_numpy()
    results = {}
    for name, cols in {"all_features": FEATURES,
                       "volumes_only": FEATURES[:2],
                       "age_sex_only": FEATURES[2:]}.items():
        oof = cross_validate(b[cols].to_numpy(float), y)
        per_repeat = [roc_auc_score(y, r) for r in oof]
        res = summarise(y, oof.mean(axis=0))
        res["auc_per_repeat_mean"] = float(np.mean(per_repeat))
        res["auc_per_repeat_sd"] = float(np.std(per_repeat))
        results[name] = res
        if name == "all_features":
            b["oof_prob"] = oof.mean(axis=0)
    full = model().fit(b[FEATURES].to_numpy(float), y)
    results["odds_ratio_per_sd_full_fit"] = dict(zip(
        FEATURES, np.exp(full[-1].coef_.ravel()).round(3).tolist()))
    results["univariate_auc"] = {c: float(roc_auc_score(y, b[c])) for c in FEATURES}
    results["feature_means_by_group"] = b.groupby("group")[FEATURES].mean().round(3).to_dict(
        orient="index")
    (RESULTS / "public" / "step4_baseline.json").write_text(json.dumps(results, indent=2))
    b[["subject_id", "group", "y", "oof_prob"] + FEATURES].to_csv(
        RESULTS / "step4_baseline_predictions.csv", index=False)       # local only
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
