"""Step 8: longitudinal atrophy on MIRIAD.

Outcome per scan: head-size-normalised parenchymal volume (GM + WM) = brain tissue.
Time: years since the subject's first scan (from age at scan; no dates available).

1. Reliability from same-day repeat scans (MR_1 vs MR_2 at visits 1, 3, 6):
   within-subject SD, coefficient of variation, repeatability coefficient, ICC(3,1).
2. Linear mixed-effects model (statsmodels MixedLM, REML), MR_1 scans only:
     100*log(volume) ~ time * group + age_baseline_c + sex + (1 + time | subject)
   On the log scale, time slopes are approximately % change per year.
   Also fitted on mL for annual mL change.
3. Sample size per arm for a 1-year trial to detect a 25% reduction in the AD atrophy
   rate (80% power, two-sided alpha 0.05), from per-subject OLS slopes:
     n = 2 * (z_a/2 + z_b)^2 * sd^2 / (0.25 * mean)^2
   for (a) total AD rate and (b) AD rate in excess of the control mean.
   95% CI by subject bootstrap. Follows the usual design calculation (e.g. Fox et al. 2000).

    python -m src.longitudinal
"""
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from src.config import FIGURES, FIGURES_PRIVATE, N_BOOTSTRAP, PROCESSED, RESULTS, SEED
from src.plotting import BLUE, INK_2, ORANGE, set_style

OUTCOME = "parenchyma_norm"


def load() -> pd.DataFrame:
    f = pd.read_csv(PROCESSED / "scan_features.csv")
    f["parenchyma_norm"] = f["gm_norm"] + f["wm_norm"]
    f["bpf"] = (f["gm_ml"] + f["wm_ml"]) / f["brain_ml"]
    f["ad"] = (f["group"] == "AD").astype(int)
    f["male"] = (f["sex"] == "M").astype(int)
    first = f.groupby("subject_id")["age"].transform("min")
    f["age_baseline_c"] = first - first.mean()
    f["time"] = f["years_from_first_scan"]
    return f


def reliability(f: pd.DataFrame, col: str) -> dict:
    w = f.pivot_table(index=["subject_id", "visit"], columns="repeat", values=col).dropna()
    a, b = w[1].to_numpy(), w[2].to_numpy()
    d = a - b
    wsd = np.sqrt(np.mean(d ** 2) / 2)                      # within-subject SD
    m = (a + b) / 2
    n, k = len(a), 2
    ms_between = k * np.var(m, ddof=1)
    ms_within = np.sum((a - m) ** 2 + (b - m) ** 2) / (n * (k - 1))
    icc = (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)
    return {"n_pairs": int(n), "within_subject_sd": float(wsd),
            "cv_percent": float(100 * wsd / np.mean(m)),
            "repeatability_coefficient": float(2.77 * wsd),
            "mean_abs_percent_diff": float(np.mean(np.abs(d) / m) * 100),
            "icc_3_1": float(icc)}


def fit_lme(d: pd.DataFrame, y: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm(f"{y} ~ time * ad + age_baseline_c + male", d,
                         groups=d["subject_id"], re_formula="~time")
        return md.fit(reml=True, method=["lbfgs", "powell"])


def rates(res) -> dict:
    """Annual change for HC (time) and AD (time + time:ad), with 95% CI."""
    fe, cov = res.fe_params, res.cov_params()
    out = {}
    for name, vec in {"HC": {"time": 1}, "AD": {"time": 1, "time:ad": 1},
                      "AD_minus_HC": {"time:ad": 1}}.items():
        c = pd.Series(0.0, index=fe.index)
        for k, v in vec.items():
            c[k] = v
        est = float(c @ fe)
        se = float(np.sqrt(c @ cov.loc[fe.index, fe.index] @ c))
        out[name] = {"estimate": est, "ci_low": est - 1.96 * se, "ci_high": est + 1.96 * se,
                     "p": float(2 * stats.norm.sf(abs(est / se)))}
    return out


def subject_slopes(d: pd.DataFrame, y: str) -> pd.DataFrame:
    rows = []
    for s, g in d.groupby("subject_id"):
        if g["time"].nunique() >= 3 and g["time"].max() >= 0.5:
            slope = np.polyfit(g["time"], g[y], 1)[0]
            rows.append({"subject_id": s, "ad": g["ad"].iloc[0], "slope": slope,
                         "follow_up": g["time"].max()})
    return pd.DataFrame(rows)


def sample_size(ad_rates: np.ndarray, hc_mean: float | None, effect=0.25, alpha=0.05,
                power=0.8) -> float:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    mu = np.mean(ad_rates) - (hc_mean if hc_mean is not None else 0.0)
    return float(2 * z ** 2 * np.var(ad_rates, ddof=1) / (effect * mu) ** 2)


def spaghetti(d: pd.DataFrame, res_ml, out) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for s, g in d.groupby("subject_id"):
        c = ORANGE if g["ad"].iloc[0] else BLUE
        ax.plot(g["time"], g[OUTCOME], color=c, lw=0.8, alpha=0.35)
    t = np.linspace(0, 2, 20)
    fe = res_ml.fe_params
    for ad, c, lab in ((0, BLUE, "Controls (model mean)"), (1, ORANGE, "AD (model mean)")):
        yhat = fe["Intercept"] + fe["ad"] * ad + (fe["time"] + fe["time:ad"] * ad) * t \
            + fe["male"] * d["male"].mean()
        ax.plot(t, yhat, color=c, lw=3, label=lab)
    ax.set_xlabel("Years since first scan")
    ax.set_ylabel("Brain tissue volume, head-size normalised (mL)")
    ax.set_title("Brain tissue volume over time: each thin line is one person "
                 f"(AD n = {d[d.ad == 1].subject_id.nunique()}, "
                 f"controls n = {d[d.ad == 0].subject_id.nunique()})", fontsize=10)
    ax.legend(loc="lower left")
    fig.suptitle("Longitudinal brain atrophy in MIRIAD", x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def rate_plot(sl: pd.DataFrame, out) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    rng = np.random.default_rng(SEED)
    for ad, c, lab in ((0, BLUE, "Controls"), (1, ORANGE, "AD")):
        v = sl.loc[sl.ad == ad, "slope"]
        ax.scatter(v, ad + rng.uniform(-0.12, 0.12, len(v)), s=22, color=c, alpha=0.8,
                   edgecolor="white", linewidth=0.5)
        ax.plot([v.mean()] * 2, [ad - 0.25, ad + 0.25], color=INK_2, lw=2)
    ax.axvline(0, color=INK_2, lw=0.8, ls=":")
    ax.set_yticks([0, 1], ["Controls", "AD"])
    ax.set_xlabel("Annual change in brain tissue volume (% per year)")
    ax.set_title("Per-person atrophy rates (bar = group mean)", fontsize=10)
    fig.suptitle("Annual atrophy rate by group", x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def group_plot(d: pd.DataFrame, res_log, out) -> None:
    """Public figure, group level only: mean % change from baseline per visit (95% CI)
    and the mixed-model mean trajectories. No individual trajectories."""
    base = d.sort_values("time").groupby("subject_id")[OUTCOME].transform("first")
    d = d.assign(pct=100 * (d[OUTCOME] / base - 1))
    fe = res_log.fe_params
    fig, ax = plt.subplots(figsize=(8, 5))
    for ad, c, lab in ((0, BLUE, "Controls"), (1, ORANGE, "AD")):
        g = d[d.ad == ad].groupby("visit").agg(t=("time", "mean"), m=("pct", "mean"),
                                               sd=("pct", "std"), n=("pct", "size"))
        g = g[g.n >= 5]
        ci = 1.96 * g.sd / np.sqrt(g.n)
        ax.errorbar(g.t, g.m, yerr=ci, fmt="o", color=c, ms=6, capsize=3, lw=1.5,
                    label=f"{lab}: visit mean ± 95% CI")
        t = np.linspace(0, 2, 20)
        ax.plot(t, (fe["time"] + fe["time:ad"] * ad) * t, color=c, lw=2, alpha=0.8,
                label=f"{lab}: mixed-model slope")
    ax.axhline(0, color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("Years since first scan")
    ax.set_ylabel("Change in brain tissue volume from first scan (%)")
    ax.set_title("Group means only; visits with fewer than 5 people omitted", fontsize=10)
    ax.legend(loc="lower left", fontsize=9)
    fig.suptitle("Brain tissue loss over two years: AD vs controls", x=0.02, ha="left",
                 fontsize=12)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> None:
    set_style()
    f = load()
    out = {"outcome": "head-size-normalised parenchymal volume (GM+WM, mL)"}
    out["reliability_same_day"] = {c: reliability(f, c) for c in
                                   ("brain_ml", "parenchyma_norm", "bpf", "vent_csf_norm")}
    d = f[f["repeat"] == 1].copy()
    d["log100"] = 100 * np.log(d[OUTCOME])
    res_log, res_ml = fit_lme(d, "log100"), fit_lme(d, OUTCOME)
    out["lme_percent_per_year"] = rates(res_log)
    out["lme_ml_per_year"] = rates(res_ml)
    out["lme_summary_percent"] = str(res_log.summary())
    out["n_subjects"] = int(d.subject_id.nunique())
    out["n_scans"] = int(len(d))

    sl = subject_slopes(d, "log100")
    ad, hc = sl.loc[sl.ad == 1, "slope"].to_numpy(), sl.loc[sl.ad == 0, "slope"].to_numpy()
    out["subject_slopes_percent_per_year"] = {
        "AD": {"n": int(len(ad)), "mean": float(ad.mean()), "sd": float(ad.std(ddof=1))},
        "HC": {"n": int(len(hc)), "mean": float(hc.mean()), "sd": float(hc.std(ddof=1))}}
    rng = np.random.default_rng(SEED)
    boot_tot, boot_exc = [], []
    for _ in range(N_BOOTSTRAP):
        a, h = rng.choice(ad, len(ad)), rng.choice(hc, len(hc))
        boot_tot.append(sample_size(a, None)); boot_exc.append(sample_size(a, h.mean()))
    out["sample_size_per_arm_25pct_80power"] = {
        "total_atrophy": {"n": sample_size(ad, None),
                          "ci": np.percentile(boot_tot, [2.5, 97.5]).tolist()},
        "excess_over_controls": {"n": sample_size(ad, hc.mean()),
                                 "ci": np.percentile(boot_exc, [2.5, 97.5]).tolist()}}
    spaghetti(d, res_ml, FIGURES_PRIVATE / "step8_spaghetti.png")        # individual lines
    rate_plot(sl, FIGURES_PRIVATE / "step8_atrophy_rates.png")           # individual dots
    group_plot(d, res_log, FIGURES / "step8_group_atrophy.png")          # public
    (RESULTS / "public" / "step8_longitudinal.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "lme_summary_percent"}, indent=2))
    print(out["lme_summary_percent"])


if __name__ == "__main__":
    main()
