"""Step 2: data quality of all 708 T1 volumes.

Per scan: shape, voxel size, orientation, header codes, intensity statistics.
Flags odd scans by rule and by robust outlier score. Montages showing
participants' images go to figures/private/ (never committed); the public
figure shows only intensity statistics.

    python -m src.qc
"""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

from src.config import FIGURES, FIGURES_PRIVATE, PROCESSED, RAW, RESULTS, SEED, ensure_dirs
from src.data import baseline_scans, build_scan_index
from src.plotting import AXIS, BLUE, INK_2, ORANGE, set_style

EXPECTED_SHAPE = (256, 256, 124)
EXPECTED_ZOOMS = (0.9375, 0.9375, 1.5)
ROBUST_Z_LIMIT = 5.0     # |robust z| above this on any intensity statistic => flag


def scan_stats(path: str) -> dict:
    img = nib.load(str(RAW / path))
    h = img.header
    data = np.asarray(img.dataobj, dtype=np.float32)   # applies scl_slope/inter if set
    finite = np.isfinite(data)
    nz = data[finite & (data != 0)]
    p = np.percentile(nz, [1, 50, 99, 99.9]) if nz.size else [np.nan] * 4
    # Rough head mask: voxels above 10% of the 99.9th percentile (excludes air noise).
    head = data[finite & (data > 0.1 * p[3])]
    hp = np.percentile(head, [50, 99]) if head.size else [np.nan] * 2
    return {
        "path": path,
        "shape": tuple(int(x) for x in data.shape),
        "zooms": tuple(round(float(z), 4) for z in h.get_zooms()[:3]),
        "orientation": "".join(nib.aff2axcodes(img.affine)),
        "qform_code": int(h["qform_code"]), "sform_code": int(h["sform_code"]),
        "det_affine": round(float(np.linalg.det(img.affine[:3, :3])), 4),
        "scl_slope": float(h["scl_slope"]) if np.isfinite(h["scl_slope"]) else np.nan,
        "descrip": h["descrip"].tobytes().rstrip(b"\0").decode(errors="replace"),
        "n_nonfinite": int((~finite).sum()),
        "min": float(np.nanmin(data)), "max": float(np.nanmax(data)),
        "n_negative": int((data < 0).sum()),
        "frac_zero": float((data == 0).mean()),
        "p01": p[0], "p50": p[1], "p99": p[2], "p999": p[3],
        "head_frac": float(head.size / data.size),
        "head_p50": float(hp[0]), "head_p99": float(hp[1]),
        "mean_nz": float(nz.mean()) if nz.size else np.nan,
        "std_nz": float(nz.std()) if nz.size else np.nan,
    }


def robust_z(x: pd.Series) -> pd.Series:
    mad = (x - x.median()).abs().median()
    return (x - x.median()) / (1.4826 * mad) if mad > 0 else x * 0


def flag(df: pd.DataFrame) -> pd.DataFrame:
    reasons = [[] for _ in range(len(df))]
    for i, r in enumerate(df.itertuples()):
        if r.shape != EXPECTED_SHAPE:
            reasons[i].append(f"shape {r.shape}")
        if r.zooms != EXPECTED_ZOOMS:
            reasons[i].append(f"voxel size {r.zooms}")
        if r.orientation != df["orientation"].mode()[0]:
            reasons[i].append(f"orientation {r.orientation}")
        if r.n_nonfinite:
            reasons[i].append(f"{r.n_nonfinite} non-finite voxels")
        if r.n_negative:
            reasons[i].append(f"{r.n_negative} negative voxels")
    for col in ("head_p50", "head_p99", "head_frac", "p999", "std_nz", "frac_zero"):
        z = robust_z(df[col])
        for i in np.flatnonzero(z.abs() > ROBUST_Z_LIMIT):
            reasons[i].append(f"{col} robust z = {z.iloc[i]:+.1f}")
    return df.assign(flags=["; ".join(r) for r in reasons], n_flags=[len(r) for r in reasons])


def mid_slices(path: str) -> list[tuple[np.ndarray, float]]:
    """Axial, coronal, sagittal centre slices in RAS orientation, scaled to p99.5,
    each with the display aspect (row mm / column mm) so anatomy is not distorted."""
    img = nib.as_closest_canonical(nib.load(str(RAW / path)))
    v = np.asarray(img.dataobj, dtype=np.float32)
    v = np.clip(v / np.percentile(v[v > 0], 99.5), 0, 1)
    zx, zy, zz = img.header.get_zooms()[:3]
    cx, cy, cz = (s // 2 for s in v.shape)
    # after rot90 the rows are the second index, the columns the first
    return [(np.rot90(v[:, :, cz]), zy / zx), (np.rot90(v[:, cy, :]), zz / zx),
            (np.rot90(v[cx, :, :]), zz / zy)]


def montage(rows: pd.DataFrame, title: str, out) -> None:
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.5, 2.6 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows.itertuples()):
        for ax, (sl, asp), name in zip(ax_row, mid_slices(r.path),
                                       ("axial", "coronal", "sagittal")):
            ax.imshow(sl, cmap="gray", aspect=asp)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"{r.scan_id}\n{name}" if name == "axial" else name, fontsize=8)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out); plt.close(fig)


def plot_intensity(df: pd.DataFrame, out) -> None:
    """Public figure: per-scan intensity inside a rough head mask, no image content."""
    cols = (("head_p50", "Median intensity in head"), ("head_p99", "99th percentile in head"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex="col", sharey="row")
    for i, (g, c) in enumerate((("AD", ORANGE), ("HC", BLUE))):
        sub = df[df.group == g]
        for j, (col, label) in enumerate(cols):
            ax = axes[i, j]
            bins = np.linspace(df[col].min(), df[col].max(), 36)
            ax.hist(sub[col], bins=bins, color=c, edgecolor="white", linewidth=0.8)
            for v in df.loc[df.n_flags > 0, col]:
                ax.axvline(v, color=INK_2, lw=1, ls=":")
            ax.set_title(f"{label}: {g} ({len(sub)} scans, "
                         f"{sub.subject_id.nunique()} subjects)", fontsize=10)
            ax.set_ylabel("Scans" if j == 0 else "")
            if i == 1:
                ax.set_xlabel(f"{label} (raw scanner units)")
    fig.suptitle("Raw T1 intensity varies between scans (dotted: flagged scan)",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> None:
    ensure_dirs(); set_style()
    idx = build_scan_index()
    with ProcessPoolExecutor(max_workers=8) as ex:
        stats = pd.DataFrame(list(ex.map(scan_stats, idx["path"], chunksize=8)))
    df = flag(idx.merge(stats, on="path"))
    df.to_csv(PROCESSED / "qc_scan_stats.csv", index=False)

    summary = {
        "n_scans": len(df),
        "shape": df["shape"].astype(str).value_counts().to_dict(),
        "zooms": df["zooms"].astype(str).value_counts().to_dict(),
        "orientation": df["orientation"].value_counts().to_dict(),
        "qform_code": df["qform_code"].value_counts().to_dict(),
        "sform_code": df["sform_code"].value_counts().to_dict(),
        "det_affine": df["det_affine"].value_counts().to_dict(),
        "scl_slope": df["scl_slope"].value_counts(dropna=False).to_dict(),
        "any_nonfinite": int((df.n_nonfinite > 0).sum()),
        "any_negative": int((df.n_negative > 0).sum()),
        "intensity_by_group": df.groupby("group")[["head_p50", "head_p99", "max", "head_frac"]
                                                  ].median().round(3).to_dict(orient="index"),
        "intensity_range": df[["head_p50", "head_p99", "p999", "max"]].describe(
            ).round(1).to_dict(),
        "n_flagged": int((df.n_flags > 0).sum()),
    }
    summary = json.loads(json.dumps(summary, default=lambda o: o.item()))
    (RESULTS / "public").mkdir(exist_ok=True)
    (RESULTS / "public" / "step2_qc_summary.json").write_text(json.dumps(summary, indent=2))
    flagged = df[df.n_flags > 0][["scan_id", "group", "flags"]]
    flagged.to_csv(RESULTS / "step2_flagged_scans.csv", index=False)

    plot_intensity(df, FIGURES / "step2_intensity_qc.png")
    base = baseline_scans(idx)
    rng = np.random.default_rng(SEED)
    pick = pd.concat([base[base.group == g].iloc[rng.choice((base.group == g).sum(), 2,
                                                            replace=False)]
                      for g in ("AD", "HC")])
    montage(pick, "Visual QC: random baseline scans (2 AD, 2 HC)",
            FIGURES_PRIVATE / "step2_qc_random_baseline.png")
    # flagged scans plus any scan with a non-empty header description (Step 1 found one
    # scan whose header carries a TR/TE string; all others are empty)
    odd = df[(df.n_flags > 0) | (df["descrip"].fillna("").str.len() > 0)]
    montage(odd, "Visual QC: flagged or unusual scans",
            FIGURES_PRIVATE / "step2_qc_flagged.png")
    # most extreme intensity scans, to check they are not corrupt
    z = robust_z(df["head_p99"])
    ext = df.loc[[z.idxmin(), z.idxmax()]]
    montage(ext, "Visual QC: lowest and highest head intensity",
            FIGURES_PRIVATE / "step2_qc_intensity_extremes.png")

    print(json.dumps(summary, indent=2))
    print(f"\nFlagged scans ({len(flagged)}):\n{flagged.to_string(index=False)}")


if __name__ == "__main__":
    main()
