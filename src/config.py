"""Single source of truth for paths, seeds and shared settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "miriad"
CLINICAL_CSV = RAW / "clinical" / "clinical_spreadsheet.csv"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
FIGURES_PRIVATE = FIGURES / "private"   # images of individual participants; never committed
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

SEED = 42
N_FOLDS = 5
N_BOOTSTRAP = 2000

# Never used as model inputs: MMSE and CDR measure the diagnosis itself.
LABEL_DEFINING_COLUMNS = ["mmse", "memory", "orientation", "judgment_problem_solving",
                          "community_affairs", "home_hobbies", "personal_care",
                          "sumbox", "rating"]


def ensure_dirs() -> None:
    for d in (PROCESSED, FIGURES, FIGURES_PRIVATE, RESULTS, MODELS):
        d.mkdir(parents=True, exist_ok=True)

TEMPLATES = ROOT / "data" / "templates"
MNI = "tpl-MNI152NLin2009cAsym_"
MNI_T1 = TEMPLATES / f"{MNI}res-01_T1w.nii.gz"
MNI_BRAIN = TEMPLATES / f"{MNI}res-01_desc-brain_T1w.nii.gz"
MNI_BRAIN_MASK = TEMPLATES / f"{MNI}res-01_desc-brain_mask.nii.gz"
MNI_ASEG = TEMPLATES / f"{MNI}res-01_seg-aseg_dseg.nii.gz"
MNI_LABELS = TEMPLATES / f"{MNI}seg-aparcaseg_dseg.tsv"

# Step 3 outputs (all local, never committed)
N4_DIR = PROCESSED / "n4"            # reoriented + bias-corrected, native space
MASK_DIR = PROCESSED / "brainmask"   # HD-BET masks, native space
REG_DIR = PROCESSED / "affine"       # subject -> MNI affine transforms
MNI_DIR = PROCESSED / "mni_brain"    # normalised brain in MNI space, 1 mm, float16 .npy
SLICE_DIR = PROCESSED / "slices"     # fixed coronal/axial slices per scan, .npz
N_SLICES_PER_PLANE = 8

# Step 5-7 CNN settings (identical for naive and rigorous pipelines)
CNN = {
    "image_size": 160,   # 224 benchmarked at 161 img/s vs 278 at 160 (GTX 1650); see notes
    "amp": False,        # fp16 autocast is ~3x slower on GTX 16xx (no tensor cores)
    "batch_size": 64,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "max_epochs": 30,
    "patience": 5,            # early stopping on validation loss
    "val_fraction": 0.2,      # inner validation split (same unit as the outer split)
    "aug_rot_deg": 10,
    "aug_shift": 0.05,        # fraction of image size
    "aug_scale": (0.9, 1.1),
    "aug_intensity": 0.1,     # brightness/contrast jitter
    "aug_gamma": (0.8, 1.25),
    "aug_flip_lr": True,      # left-right flip (both planes keep the L-R axis horizontal)
}
