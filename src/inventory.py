"""Step 1: inventory of images and clinical sheet. Prints a report; saves a scan manifest.

    python -m src.inventory
"""
import json
from collections import Counter

import nibabel as nib
import pandas as pd

from src.config import CLINICAL_CSV, PROCESSED, RAW, RESULTS, ensure_dirs
from src.data import (CLIN_LABEL_RE, baseline_scans, build_scan_index, index_scans,
                      load_clinical, load_subject_table)


def _jsonable(o):
    """Make numpy / tuple keys and values JSON-safe."""
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    return o


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def header_metadata(scans: pd.DataFrame) -> pd.DataFrame:
    """Header-only read (fast): fields that might carry age, dates or protocol."""
    out = []
    for p in scans["path"]:
        h = nib.load(str(RAW / p)).header
        out.append({
            "descrip": h["descrip"].tobytes().rstrip(b"\0").decode(errors="replace"),
            "aux_file": h["aux_file"].tobytes().rstrip(b"\0").decode(errors="replace"),
            "db_name": h["db_name"].tobytes().rstrip(b"\0").decode(errors="replace")
            if "db_name" in h else "",
            "shape": tuple(int(x) for x in h.get_data_shape()),
            "zooms": tuple(round(float(z), 4) for z in h.get_zooms()),
            "dtype": str(h.get_data_dtype()),
            "sizeof_hdr": int(h["sizeof_hdr"]),
        })
    return pd.DataFrame(out, index=scans.index)


def main() -> None:
    ensure_dirs()
    scans, problems = index_scans()
    report = {}

    section("Images")
    subj = scans.drop_duplicates("subject_id")
    report["n_files"] = len(scans)
    report["n_subjects"] = subj["subject_id"].nunique()
    report["subjects_by_group"] = subj["group"].value_counts().to_dict()
    report["subjects_by_group_sex"] = {f"{g}_{s}": int(n) for (g, s), n in
                                       subj.groupby(["group", "sex"]).size().items()}
    sex_flip = scans.groupby("subject_id")[["group", "sex"]].nunique().max(axis=None)
    report["group_or_sex_inconsistent_within_subject"] = bool(sex_flip > 1)
    per_subj = scans.groupby("subject_id").agg(
        scans=("scan_id", "size"), visits=("visit", "nunique"),
        repeats=("repeat", lambda r: int((r == 2).sum())),
        first_visit=("visit", "min"), last_visit=("visit", "max"))
    per_subj["group"] = subj.set_index("subject_id")["group"]
    for col in ("scans", "visits", "repeats"):
        report[f"{col}_per_subject"] = per_subj.groupby("group")[col].describe()[
            ["min", "50%", "mean", "max"]].round(2).to_dict(orient="index")
    report["visit_numbers_present"] = dict(sorted(Counter(
        scans.drop_duplicates(["subject_id", "visit"])["visit"]).items()))
    report["repeat_scans_by_visit"] = dict(sorted(Counter(
        scans.loc[scans["repeat"] == 2, "visit"]).items()))
    report["visits_with_repeat_but_no_scan_1"] = int(
        (scans.groupby(["subject_id", "visit"])["repeat"].min() > 1).sum())
    missing_v = {s: sorted(set(range(1, g.max() + 1)) - set(g))
                 for s, g in scans.groupby("subject_id")["visit"]}
    report["subjects_with_gaps_in_visit_numbers"] = {
        s: v for s, v in missing_v.items() if v}
    report["subjects_not_starting_at_visit_1"] = per_subj.index[
        per_subj["first_visit"] != 1].tolist()
    report["file_name_problems"] = problems
    for k in list(report)[:20]:
        print(f"{k}: {report[k]}")

    section("NIfTI headers (header only)")
    meta = header_metadata(scans)
    scans = scans.join(meta)
    for col in ("shape", "zooms", "dtype", "descrip", "aux_file", "db_name"):
        vc = meta[col].astype(str).value_counts()
        report[f"header_{col}"] = vc.head(8).to_dict()
        print(f"{col}: {len(vc)} distinct; top: {vc.head(5).to_dict()}")

    section("Clinical sheet")
    clin = load_clinical()
    print(f"file: {CLINICAL_CSV.name}; rows={len(clin)}; columns={list(clin.columns)}")
    print(clin.describe(include="all").T.to_string())
    print("\nnon-null counts:\n" + clin.notna().sum().to_string())
    bad = clin.loc[~clin["Label"].str.match(CLIN_LABEL_RE.pattern), "Label"]
    report["clinical_rows"] = len(clin)
    report["clinical_unparsed_labels"] = bad.tolist()
    report["clinical_id_column_values"] = clin["id"].value_counts().to_dict()
    report["clinical_subject_matches_label"] = bool(
        (clin["Subject"] == clin["subject_id"]).all())
    report["clinical_duplicate_subject_visit"] = int(
        clin.duplicated(["subject_id", "visit"]).sum())
    report["clinical_subjects"] = clin["subject_id"].nunique()
    report["clinical_rows_per_subject"] = clin.groupby("subject_id").size(
        ).describe()[["min", "50%", "mean", "max"]].round(2).to_dict()
    report["clinical_visit_numbers"] = dict(sorted(Counter(clin["visit"].dropna()).items()))
    cdr_rows = clin[clin[["sumbox", "rating"]].notna().any(axis=1)]
    report["clinical_rows_with_cdr"] = len(cdr_rows)
    report["clinical_cdr_visits"] = dict(sorted(Counter(cdr_rows["visit"]).items()))
    report["clinical_rating_values"] = clin["rating"].value_counts(dropna=False).to_dict()

    section("Images vs clinical sheet")
    img_s, cli_s = set(scans["subject_id"]), set(clin["subject_id"])
    report["subjects_only_in_images"] = sorted(img_s - cli_s)
    report["subjects_only_in_clinical"] = sorted(cli_s - img_s)
    sex_img = scans.drop_duplicates("subject_id").set_index("subject_id")["sex"]
    sex_cli = clin.drop_duplicates("subject_id").set_index("subject_id")["Gender"].map(
        {"male": "M", "female": "F"})
    both = sex_img.index.intersection(sex_cli.index)
    report["sex_mismatch_subjects"] = sorted(
        both[sex_img[both] != sex_cli[both]].tolist())
    report["clinical_gender_inconsistent_within_subject"] = sorted(
        clin.groupby("subject_id")["Gender"].nunique().loc[lambda s: s > 1].index)
    img_v = set(map(tuple, scans[["subject_id", "visit"]].drop_duplicates().values))
    cli_v = set((s, int(v)) for s, v in clin[["subject_id", "visit"]].dropna().values)
    report["clinical_visits_without_image"] = sorted(cli_v - img_v)
    report["image_visits_without_clinical_row"] = len(img_v - cli_v)
    report["image_visits_total"] = len(img_v)
    mmse_visits = Counter(v for _, v in cli_v)
    report["clinical_visit_numbers_check"] = dict(sorted(mmse_visits.items()))
    for k in list(report)[list(report).index("clinical_rows"):]:
        print(f"{k}: {report[k]}")

    section("Scan and subject exports (age at scan)")
    idx = build_scan_index()       # raises on any file/table mismatch
    report["scan_table_matches_images"] = True
    subj_t = load_subject_table()
    report["subject_table_hand_values"] = subj_t["Hand"].value_counts(dropna=False).to_dict()
    report["subject_table_yob_non_missing"] = int(subj_t["YOB"].notna().sum())
    report["subject_table_mr_sessions_match_files"] = bool(
        (subj_t.set_index("Subject")["MR Sessions"]
         == scans.groupby("subject_id").size()).all())
    report["subject_table_clinical_assessments_match_sheet"] = bool(
        (subj_t.set_index("Subject")["ClinicalAssessment"]
         == clin.groupby("subject_id").size()).all())
    visits = idx.drop_duplicates(["subject_id", "visit"])
    report["same_day_repeat_age_differs"] = int(
        (idx.groupby(["subject_id", "visit"])["age"].nunique() > 1).sum())
    report["age_not_increasing_between_visits"] = int(
        (visits.groupby("subject_id")["age"].diff() <= 0).sum())
    report["years_from_first_scan_by_visit"] = visits.groupby("visit")[
        "years_from_first_scan"].agg(["count", "mean", "min", "max"]).round(3).to_dict(
        orient="index")
    report["follow_up_years"] = visits.groupby("subject_id")[
        "years_from_first_scan"].max().describe()[["min", "50%", "mean", "max"]].round(2).to_dict()
    base = baseline_scans(idx)
    report["baseline_age_by_group"] = base.groupby("group")["age"].describe()[
        ["count", "mean", "std", "min", "max"]].round(1).to_dict(orient="index")
    report["baseline_not_visit_1"] = base.loc[base["visit"] != 1, ["subject_id", "visit"]
                                              ].to_dict("records")
    for k in list(report)[list(report).index("scan_table_matches_images"):]:
        print(f"{k}: {report[k]}")

    scans = scans.merge(idx[["scan_id", "age", "years_from_first_scan"]], on="scan_id")
    scans.drop(columns=["descrip", "aux_file", "db_name"]).to_csv(
        PROCESSED / "scan_manifest.csv", index=False)
    (RESULTS / "step1_inventory.json").write_text(json.dumps(_jsonable(report), indent=2))
    print(f"\nSaved {PROCESSED / 'scan_manifest.csv'} and results/step1_inventory.json")


if __name__ == "__main__":
    main()
