"""Download the MNI152NLin2009cAsym template files used in Step 3 (TemplateFlow).

Template: ICBM 152 Nonlinear Asymmetrical 2009c (Fonov et al. 2009, 2011).
Licence: see data/templates/LICENSE (McGill copyright notice; free use with notice).

    python -m src.get_templates
"""
import hashlib
import urllib.request

from src.config import ROOT

BASE = "https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/"
TPL = "tpl-MNI152NLin2009cAsym_"
FILES = [
    "LICENSE",
    "template_description.json",
    f"{TPL}res-01_T1w.nii.gz",               # full-head template
    f"{TPL}res-01_desc-brain_T1w.nii.gz",    # skull-stripped template
    f"{TPL}res-01_desc-brain_mask.nii.gz",
    f"{TPL}res-01_seg-aseg_dseg.nii.gz",     # FreeSurfer aseg labels on the template
    f"{TPL}seg-aparcaseg_dseg.tsv",          # label index -> name table
]
TEMPLATES = ROOT / "data" / "templates"


def main() -> None:
    TEMPLATES.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        out = TEMPLATES / name
        if not out.exists():
            tmp = out.with_suffix(out.suffix + ".part")
            urllib.request.urlretrieve(BASE + name, tmp)
            tmp.replace(out)
        sha = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
        print(f"{name}  {out.stat().st_size / 1e6:.2f} MB  sha256:{sha}")


if __name__ == "__main__":
    main()
