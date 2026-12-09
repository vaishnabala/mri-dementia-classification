"""Index MIRIAD scans from their file names and load the clinical sheet."""
import re
from pathlib import Path

import pandas as pd

from src.config import CLINICAL_CSV, RAW

# README scheme: miriad_PPP_GR_G_VV_MR_S
SCAN_RE = re.compile(r"^miriad_(\d{3})_(AD|HC)_([MF])_(\d{2})_MR_([12])$")
SUBJECT_RE = re.compile(r"^miriad_(\d{3})_(AD|HC)_([MF])$")
CLIN_LABEL_RE = re.compile(r"^miriad_(\d{3})_(\d+)_MMSE$")


def index_scans(raw: Path = RAW) -> tuple[pd.DataFrame, list[str]]:
    """One row per .nii file, parsed from its name. Returns (table, problems)."""
    rows, problems = [], []
    for f in sorted(raw.glob("miriad_*/*/*.nii*")):
        stem = f.name.split(".nii")[0]
        m = SCAN_RE.match(stem)
        if not m:
            problems.append(f"unparsed file name: {f.relative_to(raw)}")
            continue
        subj_dir, scan_dir = f.parent.parent.name, f.parent.name
        if scan_dir != stem or not stem.startswith(subj_dir + "_"):
            problems.append(f"folder/file name mismatch: {f.relative_to(raw)}")
        rows.append({
            "scan_id": stem, "subject_id": f"miriad_{m[1]}", "group": m[2],
            "sex": m[3], "visit": int(m[4]), "repeat": int(m[5]),
            "path": str(f.relative_to(raw).as_posix()), "bytes": f.stat().st_size,
        })
    for d in sorted(p for p in raw.glob("miriad_*") if p.is_dir()):
        if not SUBJECT_RE.match(d.name):
            problems.append(f"unparsed subject folder: {d.name}")
    df = pd.DataFrame(rows)
    if df["scan_id"].duplicated().any():
        problems.append("duplicate scan ids")
    return df, problems


def load_clinical(path: Path = CLINICAL_CSV) -> pd.DataFrame:
    """Clinical sheet with visit number parsed from `Label` (miriad_PPP_V_MMSE)."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    parsed = df["Label"].str.extract(CLIN_LABEL_RE.pattern)
    df["subject_id"] = "miriad_" + parsed[0]
    df["visit"] = pd.to_numeric(parsed[1], errors="coerce").astype("Int64")
    return df


CLINICAL_DIR = RAW / "clinical"
SCAN_TABLE_COLS = ["MR ID", "Date", "Subject", "Group", "M/F", "Age", "Scanner", "Scans"]
SUBJECT_TABLE_COLS = ["Subject", "M/F", "Hand", "YOB", "ClinicalAssessment", "MR Sessions"]
MR_ID_RE = re.compile(r"^(miriad_\d{3})_(\d+)_MR_([12])$")


def _find_table(columns: list[str], clinical_dir: Path) -> Path:
    """The export files have timestamp names, so identify them by their header.
    Several exports are byte-identical copies or per-group subsets; take the one
    with the most rows (the full table)."""
    hits = []
    for f in sorted(clinical_dir.glob("*.csv")):
        head = pd.read_csv(f, nrows=0).columns.str.strip().tolist()
        if head == columns:
            hits.append((sum(1 for _ in open(f, encoding="utf-8")), f))
    if not hits:
        raise FileNotFoundError(f"No CSV with columns {columns} in {clinical_dir}")
    return max(hits)[1]


def load_scan_table(clinical_dir: Path = CLINICAL_DIR) -> pd.DataFrame:
    """Per-scan export: age at scan (years, 2 decimals). Date and Scanner are empty."""
    df = pd.read_csv(_find_table(SCAN_TABLE_COLS, clinical_dir))
    parsed = df["MR ID"].str.extract(MR_ID_RE.pattern)
    if parsed.isna().any().any():
        raise ValueError("Unparsed MR ID values in scan table")
    df["subject_id"] = parsed[0]
    df["visit"] = parsed[1].astype(int)
    df["repeat"] = parsed[2].astype(int)
    df["group_sheet"] = df["Group"].map({"AD": "AD", "Control": "HC"})
    return df.rename(columns={"Age": "age"})


def load_subject_table(clinical_dir: Path = CLINICAL_DIR) -> pd.DataFrame:
    """Per-subject export: Hand is 'U' for all and YOB is empty."""
    return pd.read_csv(_find_table(SUBJECT_TABLE_COLS, clinical_dir))


def build_scan_index(raw: Path = RAW) -> pd.DataFrame:
    """Image files joined to age at scan; adds years since the subject's first scan.
    Raises if files and the scan table disagree on any scan, group or sex."""
    scans, problems = index_scans(raw)
    if problems:
        raise ValueError(f"File name problems: {problems}")
    table = load_scan_table(raw / "clinical")
    key = ["subject_id", "visit", "repeat"]
    df = scans.merge(table[key + ["age", "group_sheet", "M/F"]], on=key,
                     how="outer", validate="one_to_one", indicator=True)
    if (df["_merge"] != "both").any():
        raise ValueError("Image files and scan table do not match one-to-one")
    if (df["group"] != df["group_sheet"]).any() or (df["sex"] != df["M/F"]).any():
        raise ValueError("Group or sex differs between file names and scan table")
    df = df.drop(columns=["_merge", "group_sheet", "M/F"])
    df["years_from_first_scan"] = (
        df["age"] - df.groupby("subject_id")["age"].transform("min")).round(2)
    return df.sort_values(["subject_id", "visit", "repeat"]).reset_index(drop=True)


def baseline_scans(df: pd.DataFrame) -> pd.DataFrame:
    """One scan per subject: earliest visit, first scan of that visit (MR_1).
    For one subject this is visit 3, because it has no visit 1 or 2 scan."""
    return (df.sort_values(["subject_id", "visit", "repeat"])
              .drop_duplicates("subject_id").reset_index(drop=True))
