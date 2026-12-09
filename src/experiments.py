"""Steps 5-7: naive vs rigorous CNN evaluation (same model, same hyperparameters).

Protocols (outer 5-fold CV in all cases; inner validation = 20% of training units):
  naive_slice     random split of slices: slices of one scan/subject on both sides
  naive_scan      split by scan: other scans (incl. same-day repeats) of a subject leak
  rigorous        StratifiedGroupKFold by subject, repeated; trains on all scans of
                  training subjects; inner validation also split by subject
  rigorous_base   as rigorous, but trains on the baseline scan of each training subject
  permutation     rigorous (1 repeat) with group labels shuffled across subjects

    python -m src.experiments naive_slice
    python -m src.experiments rigorous --repeats 3
    python -m src.experiments permutation --n-perm 19
    (add --size N to change the input size; default from config.CNN)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.cnn import aggregate, load_slices, train_and_predict
from src.config import CNN, MODELS, N_FOLDS, RESULTS, ROOT, SEED
from src.data import baseline_scans, build_scan_index
from src.metrics import summarise
from src.utils import get_device, seed_everything

LOG = ROOT / "logs" / "experiments.log"


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + chr(10))


def _inner_split(units, labels, groups, seed):
    """Inner train/val split at the same unit as the outer split (groups=None -> plain)."""
    if groups is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        tr, va = next(cv.split(units, labels))
    else:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        tr, va = next(cv.split(units, labels, groups))
    return units[tr], units[va]


def naive(images, table, y, unit: str, seed: int, device):
    """unit='slice' or 'scan'. Returns slice-level OOF probabilities."""
    oof = np.full(len(table), np.nan)
    if unit == "slice":
        units, lab, grp = np.arange(len(table)), y, None
        cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
        folds = cv.split(units, lab)
    else:
        scan_ids = table["scan_id"].to_numpy()
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        folds = cv.split(np.arange(len(table)), y, scan_ids)
        units, lab, grp = np.arange(len(table)), y, scan_ids
    for f, (tr, te) in enumerate(folds):
        tr_i, va_i = _inner_split(units[tr], lab[tr], None if grp is None else grp[tr],
                                  seed + f)
        shared = len(set(table.subject_id.iloc[tr]) & set(table.subject_id.iloc[te]))
        log(f"  naive_{unit} fold {f}: train {len(tr_i)} val {len(va_i)} test {len(te)} "
            f"slices; subjects in both train and test: {shared}")
        p, info = train_and_predict(images, y, tr_i, va_i, te, seed + f, device, log)
        oof[te] = p
        log(f"  fold {f} done: {info}")
    return oof


def rigorous(images, table, y, seed: int, device, baseline_only=False, labels_by_subject=None,
             save_models=False, tag="rigorous"):
    """Subject-level CV. Returns subject-level table with OOF probabilities
    (all test scans averaged, and baseline test scan only)."""
    subj = table.drop_duplicates("subject_id")[["subject_id", "y"]].reset_index(drop=True)
    if labels_by_subject is not None:
        subj["y"] = subj.subject_id.map(labels_by_subject)
        y = table.subject_id.map(labels_by_subject).to_numpy()
    base_scans = set(table.loc[table.is_baseline, "scan_id"])
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    subj_prob, base_prob = {}, {}
    for f, (tr_s, te_s) in enumerate(cv.split(subj, subj.y, subj.subject_id)):
        tr_subj, te_subj = subj.subject_id.iloc[tr_s].to_numpy(), set(subj.subject_id.iloc[te_s])
        inner_tr, inner_va = _inner_split(tr_subj, subj.y.iloc[tr_s].to_numpy(), tr_subj,
                                          seed + f)
        inner_tr, inner_va = set(inner_tr), set(inner_va)
        assert not (inner_tr & inner_va) and not (inner_tr & te_subj) and not (inner_va & te_subj)
        in_tr = table.subject_id.isin(inner_tr)
        if baseline_only:
            in_tr &= table.is_baseline
        tr_i = np.flatnonzero(in_tr)
        va_i = np.flatnonzero(table.subject_id.isin(inner_va))
        te_i = np.flatnonzero(table.subject_id.isin(te_subj))
        log(f"  {tag} fold {f}: subjects train {len(inner_tr)} val {len(inner_va)} "
            f"test {len(te_subj)}; slices train {len(tr_i)} val {len(va_i)} test {len(te_i)}")
        out = train_and_predict(images, y, tr_i, va_i, te_i, seed + f, device, log,
                                return_model=save_models)
        p, info = out[0], out[1]
        if save_models:
            torch.save(out[2].state_dict(), MODELS / f"{tag}_seed{seed}_fold{f}.pt")
            (MODELS / f"{tag}_seed{seed}_fold{f}_test_subjects.json").write_text(
                json.dumps(sorted(te_subj)))
        t = table.iloc[te_i].assign(prob=p)
        scan = t.groupby(["scan_id", "subject_id"])["prob"].mean().reset_index()
        subj_prob.update(scan.groupby("subject_id")["prob"].mean().to_dict())
        base_prob.update(scan[scan.scan_id.isin(base_scans)].set_index("subject_id")
                         ["prob"].to_dict())
        log(f"  fold {f} done: {info}")
    subj["prob"] = subj.subject_id.map(subj_prob)
    subj["prob_baseline_scan"] = subj.subject_id.map(base_prob)
    return subj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("protocol", choices=["naive_slice", "naive_scan", "rigorous",
                                        "rigorous_base", "permutation", "smoke"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--size", type=int, default=CNN["image_size"],
                   help="input image size in pixels (same for every protocol)")
    args = p.parse_args()
    CNN["image_size"] = args.size
    seed_everything(SEED)
    device = get_device()
    scans = build_scan_index()
    base = set(baseline_scans(scans).scan_id)
    if args.protocol == "smoke":   # only scans already preprocessed
        from src.config import SLICE_DIR
        scans = scans[scans.scan_id.map(lambda s: (SLICE_DIR / f"{s}.npz").exists())]
    images, table = load_slices(scans, CNN["image_size"])
    table["is_baseline"] = table.scan_id.isin(base)
    y = table.y.to_numpy()
    log(f"{args.protocol}: {len(scans)} scans, {table.subject_id.nunique()} subjects, "
        f"{len(table)} slices, device {device}, settings {CNN}")
    out = RESULTS / "public"
    res = {"protocol": args.protocol, "settings": CNN}

    if args.protocol == "smoke":          # timing check on 1 fold, 2 epochs
        CNN["max_epochs"] = 2
        idx = np.random.default_rng(SEED).permutation(len(table))
        n = len(idx) // 5
        _, info = train_and_predict(images, y, idx[2 * n:], idx[n:2 * n], idx[:n], SEED,
                                    device, log)
        log(f"smoke: {info}")
        return

    if args.protocol.startswith("naive"):
        unit = args.protocol.split("_")[1]
        oof = naive(images, table, y, unit, SEED, device)
        res["slice"] = summarise(y, oof, groups=table.subject_id.values)
        sc = aggregate(table, oof, "scan")
        res["scan"] = summarise(sc.y.values, sc.prob.values, groups=sc.subject_id.values)
        sub = aggregate(table, oof, "subject")
        res["subject"] = summarise(sub.y.values, sub.prob.values)
        table.assign(prob=oof).to_csv(RESULTS / f"{args.protocol}_slice_predictions.csv",
                                      index=False)
    elif args.protocol in ("rigorous", "rigorous_base"):
        runs = []
        for r in range(args.repeats):
            s = rigorous(images, table, y, SEED + 100 * r, device,
                         baseline_only=args.protocol == "rigorous_base",
                         save_models=(r == 0), tag=args.protocol)
            s["repeat"] = r
            runs.append(s)
            log(f"{args.protocol} repeat {r}: subject AUC {roc_auc_score(s.y, s.prob):.3f}")
        allr = pd.concat(runs)
        allr.to_csv(RESULTS / f"{args.protocol}_subject_predictions.csv", index=False)
        mean = allr.groupby(["subject_id", "y"], as_index=False)[
            ["prob", "prob_baseline_scan"]].mean()
        res["subject_all_scans"] = summarise(mean.y.values, mean.prob.values)
        res["subject_baseline_scan"] = summarise(mean.y.values, mean.prob_baseline_scan.values)
        res["auc_per_repeat"] = [float(roc_auc_score(g.y, g.prob))
                                 for _, g in allr.groupby("repeat")]
    else:  # permutation
        subj = table.drop_duplicates("subject_id")[["subject_id", "y"]]
        obs_f = RESULTS / "public" / "steps5_7_rigorous.json"
        perm_aucs = []
        for k in range(args.n_perm):
            rng = np.random.default_rng(SEED + 1000 + k)
            lab = dict(zip(subj.subject_id, rng.permutation(subj.y.values)))
            s = rigorous(images, table, y, SEED, device, labels_by_subject=lab,
                         tag=f"perm{k}")
            perm_aucs.append(float(roc_auc_score(s.y, s.prob)))
            log(f"permutation {k}: AUC {perm_aucs[-1]:.3f}")
            res["perm_aucs"] = perm_aucs
            if obs_f.exists():
                obs = json.loads(obs_f.read_text())["auc_per_repeat"][0]
                res["observed_auc_repeat0"] = obs
                res["p_value"] = (1 + sum(a >= obs for a in perm_aucs)) / (1 + len(perm_aucs))
            (out / "steps5_7_permutation.json").write_text(json.dumps(res, indent=2))
    (out / f"steps5_7_{args.protocol}.json").write_text(json.dumps(res, indent=2,
                                                                  default=float))
    log(json.dumps({k: v for k, v in res.items() if k != "settings"}, default=float))


if __name__ == "__main__":
    main()
