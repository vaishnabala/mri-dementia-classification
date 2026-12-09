"""Shared CNN code for Steps 5-7: slice dataset, GPU augmentation, ResNet18, training.

The naive and rigorous pipelines call `train_and_predict` with identical settings; only
the train/validation/test index sets differ. Subject-level metrics come from averaging
slice probabilities per scan, then per subject.
"""
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.config import CNN, SLICE_DIR

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------- data ----------

def _to_square(img: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad to square (centred) then resize, keeping the 1 mm isotropic aspect."""
    h, w = img.shape
    s = max(h, w)
    out = np.zeros((s, s), dtype=np.float32)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    t = torch.from_numpy(out)[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def load_slices(scans: pd.DataFrame, size: int = CNN["image_size"]):
    """Returns (images [N,size,size] float16 tensor, slice table). Rows: one per slice.
    Slices are flipped so superior/anterior is at the top, matching the QC figures."""
    imgs, rows = [], []
    for r in scans.itertuples():
        z = np.load(SLICE_DIR / f"{r.scan_id}.npz")
        for plane in ("coronal", "axial"):
            for k, sl in enumerate(z[plane]):
                imgs.append(_to_square(np.flipud(sl.astype(np.float32)), size))
                rows.append({"scan_id": r.scan_id, "subject_id": r.subject_id,
                             "y": int(r.group == "AD"), "plane": plane, "slice": k,
                             "visit": r.visit, "repeat": r.repeat})
    return torch.from_numpy(np.stack(imgs)).half(), pd.DataFrame(rows)


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Batch augmentation on GPU: random affine (rotation, shift, scale), L-R flip,
    brightness/contrast and gamma jitter. Training batches only."""
    n, dev = x.shape[0], x.device
    u = lambda lo, hi: torch.rand(n, generator=g, device=dev) * (hi - lo) + lo
    ang = u(-CNN["aug_rot_deg"], CNN["aug_rot_deg"]) * math.pi / 180
    sc = u(*CNN["aug_scale"])
    tx, ty = u(-CNN["aug_shift"], CNN["aug_shift"]) * 2, u(-CNN["aug_shift"], CNN["aug_shift"]) * 2
    flip = torch.where(torch.rand(n, generator=g, device=dev) < 0.5, -1.0, 1.0) \
        if CNN["aug_flip_lr"] else torch.ones(n, device=dev)
    theta = torch.stack([torch.stack([flip * torch.cos(ang) / sc, -torch.sin(ang) / sc, tx], 1),
                         torch.stack([flip * torch.sin(ang) / sc, torch.cos(ang) / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    a = CNN["aug_intensity"]
    x = x * u(1 - a, 1 + a).view(-1, 1, 1, 1) + u(-a, a).view(-1, 1, 1, 1)
    gamma = torch.exp(u(math.log(CNN["aug_gamma"][0]), math.log(CNN["aug_gamma"][1])))
    return x.clamp(0, 1) ** gamma.view(-1, 1, 1, 1)


def to_input(x: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] in [0,1] -> 3-channel ImageNet-normalised."""
    x = x.expand(-1, 3, -1, -1)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


# ---------- model ----------

def make_model() -> nn.Module:
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


@torch.no_grad()
def predict(model, images, idx, device, batch=256) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(idx), batch):
        x = images[idx[s:s + batch]].to(device).float().unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda" and CNN["amp"]):
            out.append(torch.sigmoid(model(to_input(x)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def _loss(model, images, idx, y, device, pos_weight, batch=256) -> float:
    p = predict(model, images, idx, device, batch)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    t = y[idx]
    w = np.where(t == 1, pos_weight, 1.0)
    return float(np.sum(-w * (t * np.log(p) + (1 - t) * np.log(1 - p))) / np.sum(w))


def train_and_predict(images, y, train_idx, val_idx, test_idx, seed: int, device,
                      log=print, return_model=False):
    """Train ResNet18 on train_idx, early-stop on val_idx loss, predict test_idx.
    Class imbalance handled with pos_weight = n_neg / n_pos (training slices)."""
    for name, ix in (("train", train_idx), ("validation", val_idx)):
        if len(np.unique(y[ix])) < 2:
            raise ValueError(f"{name} set has only one class; cannot train/early-stop")
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CNN["lr"], weight_decay=CNN["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and CNN["amp"])
    yt = torch.from_numpy(y.astype(np.float32))
    pos_weight = float((y[train_idx] == 0).sum() / max((y[train_idx] == 1).sum(), 1))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    rng = np.random.default_rng(seed)
    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for epoch in range(1, CNN["max_epochs"] + 1):
        model.train()
        order = rng.permutation(train_idx)
        for s in range(0, len(order), CNN["batch_size"]):
            b = order[s:s + CNN["batch_size"]]
            if len(b) < 2:
                continue
            x = augment(images[b].to(device).float().unsqueeze(1), g)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda" and CNN["amp"]):
                loss = crit(model(to_input(x)).squeeze(1), yt[b].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        vl = _loss(model, images, val_idx, y, device, pos_weight)
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        log(f"    epoch {epoch:2d}  val loss {vl:.4f}  best {best:.4f}  "
            f"{time.time() - t0:.0f}s")
        if bad >= CNN["patience"]:
            break
    model.load_state_dict(best_state)
    p = predict(model, images, test_idx, device)
    info = {"epochs": epoch, "best_val_loss": best, "seconds": time.time() - t0}
    return (p, info, model) if return_model else (p, info)


def aggregate(table: pd.DataFrame, prob: np.ndarray, level: str) -> pd.DataFrame:
    """Mean probability per scan, then per subject (each scan weighs equally)."""
    t = table.assign(prob=prob)
    scan = t.groupby(["scan_id", "subject_id", "y"], as_index=False)["prob"].mean()
    if level == "scan":
        return scan
    return scan.groupby(["subject_id", "y"], as_index=False)["prob"].mean()
