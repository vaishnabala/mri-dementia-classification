"""Reproducibility and device helpers."""
import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    dev = get_device()
    print("torch", torch.__version__, "| device", dev)
    if dev.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(p.name, f"{p.total_memory / 1e9:.1f} GB")
