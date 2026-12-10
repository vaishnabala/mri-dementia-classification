"""Step 10: SQLite store for subjects, visits, scans, features, QC, predictions, results.

The database contains participant-level data, so it lives in data/processed/ (git-ignored).

    python -m src.db build      # (re)create schema and load everything available
    python -m src.db queries    # run the example queries
"""
import argparse
import json
import sqlite3

import pandas as pd

from src.config import PROCESSED, RESULTS
from src.data import build_scan_index, load_clinical

DB = PROCESSED / "miriad.sqlite"

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE subjects (
    subject_id    TEXT PRIMARY KEY,
    grp           TEXT NOT NULL CHECK (grp IN ('AD', 'HC')),
    sex           TEXT NOT NULL CHECK (sex IN ('M', 'F')),
    baseline_age  REAL NOT NULL,
    n_scans       INTEGER NOT NULL,
    n_visits      INTEGER NOT NULL
);
CREATE TABLE scans (
    scan_id               TEXT PRIMARY KEY,
    subject_id            TEXT NOT NULL REFERENCES subjects(subject_id),
    visit                 INTEGER NOT NULL,
    repeat_no             INTEGER NOT NULL CHECK (repeat_no IN (1, 2)),
    age                   REAL NOT NULL,
    years_from_first_scan REAL NOT NULL,
    is_baseline           INTEGER NOT NULL,
    UNIQUE (subject_id, visit, repeat_no)
);
CREATE TABLE clinical_visits (
    subject_id  TEXT NOT NULL REFERENCES subjects(subject_id),
    visit       INTEGER NOT NULL,
    mmse        REAL,
    cdr_global  REAL,
    cdr_sumbox  REAL,
    PRIMARY KEY (subject_id, visit)
);
CREATE TABLE features (
    scan_id         TEXT PRIMARY KEY REFERENCES scans(scan_id),
    head_scale      REAL, brain_ml REAL, csf_ml REAL, gm_ml REAL, wm_ml REAL,
    vent_csf_ml     REAL, parenchyma_norm REAL, vent_csf_norm REAL, csf_frac REAL
);
CREATE TABLE qc (
    scan_id            TEXT PRIMARY KEY REFERENCES scans(scan_id),
    ncc_template       REAL, dice_template_mask REAL, affine_det REAL,
    n4_bias_p05        REAL, n4_bias_p95 REAL
);
CREATE TABLE predictions (
    model       TEXT NOT NULL,
    repeat_no   INTEGER NOT NULL,
    subject_id  TEXT NOT NULL REFERENCES subjects(subject_id),
    y           INTEGER NOT NULL,
    prob        REAL,
    PRIMARY KEY (model, repeat_no, subject_id)
);
CREATE TABLE results (
    experiment  TEXT NOT NULL,
    metric      TEXT NOT NULL,
    value       REAL,
    PRIMARY KEY (experiment, metric)
);
CREATE INDEX idx_scans_subject ON scans(subject_id);
CREATE VIEW scan_overview AS
    SELECT s.scan_id, s.subject_id, sub.grp, sub.sex, s.visit, s.repeat_no, s.age,
           s.years_from_first_scan, f.parenchyma_norm, f.vent_csf_norm, q.ncc_template
    FROM scans s JOIN subjects sub USING (subject_id)
    LEFT JOIN features f USING (scan_id) LEFT JOIN qc q USING (scan_id);
"""

QUERIES = {
    "Subjects and scans per group":
        "SELECT grp, COUNT(*) AS subjects, SUM(n_scans) AS scans, "
        "ROUND(AVG(baseline_age), 1) AS mean_baseline_age FROM subjects GROUP BY grp",
    "Mean normalised brain tissue by visit and group (MR_1 scans)":
        "SELECT grp, visit, COUNT(*) AS n, ROUND(AVG(years_from_first_scan), 2) AS years, "
        "ROUND(AVG(parenchyma_norm), 1) AS tissue_ml FROM scan_overview "
        "WHERE repeat_no = 1 AND parenchyma_norm IS NOT NULL "
        "GROUP BY grp, visit ORDER BY grp, visit",
    "Baseline MMSE vs ventricular CSF proxy, by group":
        "SELECT o.grp, COUNT(*) AS n, ROUND(AVG(c.mmse), 1) AS mmse, "
        "ROUND(AVG(o.vent_csf_norm), 1) AS vent_csf_ml FROM scan_overview o "
        "JOIN scans s USING (scan_id) JOIN clinical_visits c "
        "ON c.subject_id = o.subject_id AND c.visit = o.visit "
        "WHERE s.is_baseline = 1 GROUP BY o.grp",
    "Leakage comparison (AUC by experiment)":
        "SELECT experiment, ROUND(value, 3) AS auc FROM results WHERE metric = 'auc' "
        "ORDER BY value DESC",
    "Five scans with the weakest template correlation":
        "SELECT scan_id, ROUND(ncc_template, 3) AS ncc FROM qc "
        "ORDER BY ncc_template LIMIT 5",
}


def build() -> None:
    idx = build_scan_index()
    first = idx.sort_values(["visit", "repeat"]).drop_duplicates("subject_id")
    subjects = idx.groupby("subject_id").agg(grp=("group", "first"), sex=("sex", "first"),
                                             n_scans=("scan_id", "size"),
                                             n_visits=("visit", "nunique")).reset_index()
    subjects["baseline_age"] = subjects.subject_id.map(first.set_index("subject_id")["age"])
    scans = idx.rename(columns={"repeat": "repeat_no"})[
        ["scan_id", "subject_id", "visit", "repeat_no", "age", "years_from_first_scan"]]
    scans["is_baseline"] = scans.scan_id.isin(first.scan_id).astype(int)
    clin = load_clinical().rename(columns={"MMSE": "mmse", "rating": "cdr_global",
                                           "sumbox": "cdr_sumbox"})[
        ["subject_id", "visit", "mmse", "cdr_global", "cdr_sumbox"]]
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    subjects[["subject_id", "grp", "sex", "baseline_age", "n_scans", "n_visits"]].to_sql(
        "subjects", con, if_exists="append", index=False)
    scans.to_sql("scans", con, if_exists="append", index=False)
    clin.to_sql("clinical_visits", con, if_exists="append", index=False)
    f = PROCESSED / "scan_features.csv"
    if f.exists():
        x = pd.read_csv(f)
        x["parenchyma_norm"] = x.gm_norm + x.wm_norm
        x[["scan_id", "head_scale", "brain_ml", "csf_ml", "gm_ml", "wm_ml", "vent_csf_ml",
           "parenchyma_norm", "vent_csf_norm", "csf_frac"]].to_sql(
            "features", con, if_exists="append", index=False)
    r, n = PROCESSED / "register_stats.csv", PROCESSED / "n4_stats.csv"
    if r.exists() and n.exists():
        q = pd.read_csv(r)[["scan_id", "ncc_template", "dice_template_mask", "affine_det"]]
        q = q.merge(pd.read_csv(n)[["scan_id", "bias_p05", "bias_p95"]].rename(
            columns={"bias_p05": "n4_bias_p05", "bias_p95": "n4_bias_p95"}), how="left")
        q.to_sql("qc", con, if_exists="append", index=False)
    for model, file in (("rigorous", "rigorous_subject_predictions.csv"),
                        ("rigorous_base", "rigorous_base_subject_predictions.csv")):
        if (RESULTS / file).exists():
            p = pd.read_csv(RESULTS / file).rename(columns={"repeat": "repeat_no"})
            p.assign(model=model)[["model", "repeat_no", "subject_id", "y", "prob"]].to_sql(
                "predictions", con, if_exists="append", index=False)
    rows = []
    for exp, file, key in (("baseline_logreg", "step4_baseline.json", "all_features"),
                           ("naive_slice", "steps5_7_naive_slice.json", "slice"),
                           ("naive_slice_subject", "steps5_7_naive_slice.json", "subject"),
                           ("naive_scan", "steps5_7_naive_scan.json", "scan"),
                           ("naive_scan_subject", "steps5_7_naive_scan.json", "subject"),
                           ("rigorous", "steps5_7_rigorous.json", "subject_all_scans"),
                           ("rigorous_base", "steps5_7_rigorous_base.json",
                            "subject_all_scans")):
        fp = RESULTS / "public" / file
        if fp.exists():
            d = json.loads(fp.read_text())[key]
            rows += [(exp, m, d[m]) for m in ("auc", "auc_ci_low", "auc_ci_high",
                                               "sensitivity", "specificity",
                                               "balanced_accuracy")]
    con.executemany("INSERT INTO results VALUES (?, ?, ?)", rows)
    con.commit()
    for t in ("subjects", "scans", "clinical_visits", "features", "qc", "predictions",
              "results"):
        print(f"{t}: {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} rows")
    con.close()


def queries() -> None:
    con = sqlite3.connect(DB)
    for title, sql in QUERIES.items():
        print(f"\n-- {title}\n{sql}")
        print(pd.read_sql(sql, con).to_string(index=False))
    con.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=["build", "queries"])
    a = p.parse_args()
    build() if a.action == "build" else queries()
