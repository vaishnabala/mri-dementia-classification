# Subject-level leakage in MRI-based Alzheimer's classification: a rigorous analysis with longitudinal atrophy modelling on MIRIAD

> Independent research project. Research demo, **not for diagnosis or any clinical use**.

## Research question
Many published MRI classifiers for Alzheimer's disease (AD) split *slices* or *scans* at random into training and test sets. The same person then appears on both sides, and the model can recognise the person instead of the disease. This project asks:

1. How much does this subject-level leakage inflate reported performance, with the model, data and settings otherwise identical?
2. What is the honest, subject-level performance on MIRIAD, and does a CNN beat two simple volumetric measures?
3. How fast does the brain shrink in AD vs controls, how reliable is the measurement, and what does that imply for trial size?

## Data
**MIRIAD** (Minimal Interval Resonance Imaging in Alzheimer's Disease; Malone et al., 2013): 69 people (46 with mild-to-moderate AD, 23 healthy controls), 708 T1-weighted scans from one centre (all scans share the same 256 × 256 × 124 matrix and 0.94 × 0.94 × 1.5 mm voxels). Each person was scanned at 3-9 visits over up to about 2 years, with same-day repeat scans at three visits.

| | AD | Controls |
|---|---|---|
| People (F / M) | 46 (27 / 19) | 23 (11 / 12) |
| Age at first scan, mean ± SD | 69.3 ± 7.1 | 69.7 ± 7.2 |
| MMSE at first visit, mean (range) | 19.2 (12-26) | 29.4 (27-30) |
| Scans | 465 | 243 |

The data are **not** included in this repository and must not be redistributed. They are available on request from the MIRIAD investigators (http://miriad.drc.ion.ucl.ac.uk). MMSE and CDR are only used to describe the cohort; they are never model inputs, because they are part of how the diagnosis was made.

## Methods
All analysis code is in `src/`; every step uses fixed seeds.

1. **Inventory and QC** (`src/inventory.py`, `src/qc.py`). Files matched one-to-one to the subject/visit table; time = age at scan − age at first scan. Intensity and geometry checks on every scan.
2. **Preprocessing** (`src/preprocess.py`). Reorientation and N4 bias-field correction (SimpleITK); brain extraction with HD-BET 2.0.1; two-stage affine registration to MNI152NLin2009cAsym (head-to-head for a head-size scale, brain-to-brain for resampling); intensity normalisation inside the brain; 8 coronal slices through the hippocampus and 8 axial slices through the lateral ventricles at fixed template positions. Registration failures were detected with a per-subject consistency check and repaired (4 of 708 scans).
3. **Volumetric baseline** (`src/features.py`, `src/baseline.py`). 3-class tissue model per scan → grey + white matter (parenchyma) and a ventricular CSF proxy, divided by a per-subject head-size scale. L2 logistic regression on these two volumes + age + sex, one baseline scan per person, 5-fold × 20-repeat subject-level cross-validation.
4. **CNN** (`src/cnn.py`, `src/experiments.py`). ImageNet-pretrained ResNet18 on 160 × 160 slices, identical architecture, hyperparameters, augmentation and early-stopping rule in every protocol. Only the split changes:
   - **Naive, slice split**: random 5-fold split of the 11,328 slices.
   - **Naive, scan split**: random split of scans; other scans of the same person (including same-day repeats) can be in training.
   - **Rigorous, subject split**: `StratifiedGroupKFold` on people, repeated 3 times; the inner validation set for early stopping is also split by person; the code asserts no person is shared between training, validation and test.
   - **Rigorous, baseline scans only**: as above, but training uses one scan per person.
   - **Permutation test**: rigorous protocol with diagnosis labels shuffled across people (19 permutations).
5. **Evaluation** (`src/metrics.py`). Probabilities averaged per scan, then per person. AUC with 95% CIs from 2000 stratified bootstrap resamples of **people** (a cluster bootstrap for slice- and scan-level results). Sensitivity, specificity and balanced accuracy at 0.5.
6. **Longitudinal model** (`src/longitudinal.py`). Linear mixed model of 100·log(parenchymal volume) with random intercept and slope per person: `time × group + baseline age + sex`. Same-day repeat pairs give within-subject SD, CV, repeatability coefficient and ICC(3,1). Sample size per arm to detect a 25% slowing of atrophy (80% power, α = 0.05).
7. **Explainability** (`src/explain.py`). Grad-CAM on out-of-fold test subjects only, summarised on the template as attention enrichment inside the hippocampus and ventricles.
8. **Database and app** (`src/db.py`, `app/app.py`). SQLite database of subjects, scans, visits, features, QC and predictions; a Streamlit app to browse aggregate results.

## Results
<!-- RESULTS-START -->
### Leakage: same model, same data, only the split differs
![Leakage comparison](figures/step7_leakage_comparison.png)

| Model and evaluation | People in train and test | AUC [95% CI] | AUC per CV repeat | Brier | Balanced accuracy |
|---|---|---|---|---|---|
| Naive CNN, random slice split | 69 of 69 | 1.000 [1.000-1.000] | — | 0.001 | 1.000 |
| Naive CNN, random scan split | 61-63 of 69 | 1.000 [1.000-1.000] | — | 0.001 | 1.000 |
| **Rigorous CNN, split by person** | **0** | **0.980 [0.949-1.000]** | **0.964 ± 0.016** | **0.066** | **0.880** |
| Rigorous CNN, baseline scan of each test person only | 0 | 0.977 [0.942-0.997] | 0.966 ± 0.016 | 0.072 | 0.902 |
| Rigorous CNN trained on one (baseline) scan per person | 0 | 0.947 [0.884-0.989] | 0.927 ± 0.023 | 0.093 | 0.837 |
| Volumetric baseline (2 volumes + age + sex) | 0 | 0.906 [0.822-0.973] | 0.910 ± 0.008 | 0.102 | 0.848 |

Subject-level results, 69 people, out-of-fold. Rigorous rows average probabilities over 3 cross-validation repeats; the per-repeat AUC is the single-model estimate. CIs come from 2000 stratified bootstrap resamples of people. Brier score is the mean squared error of the predicted probability (lower is better).

**Main findings**
- **Leakage makes the model look perfect.** With slices or scans split at random, the CNN scores AUC 1.000 with no errors and near-total certainty (Brier 0.001). Split by person, the same model scores AUC 0.964 per repeat, makes 7 errors in 69 people, and is far less certain (Brier 0.066).
- **The AUC gap is small here because the task is easy.** Moderate AD vs healthy controls is close to the AUC ceiling, so leakage adds only +0.020 [0.000, 0.051] to subject-level AUC. The leak shows mostly as false certainty. On harder questions (e.g. early disease) there is more room for inflation.
- **Splitting by scan is not enough.** Other visits and same-day repeats of the same person leak identity just as well as slices do.
- **The honest CNN beats two simple volumes**: +0.074 AUC [0.014, 0.148] over the volumetric baseline (paired bootstrap over the same 69 people, p = 0.009). Using only each test person's first scan gives the same result (0.977).
- **More scans per training person help** (+0.033 [0.004, 0.078] vs one scan per person), as realistic augmentation, as long as test people are unseen.
- **Permutation test** (labels shuffled across people, 19 permutations, one repeat each): null AUCs averaged 0.47 (SD 0.10, range 0.34-0.69), against 0.983 for the same protocol with true labels (repeat 0). None of the 19 reached the observed AUC, so p = 0.05, the smallest p-value 19 permutations can give. The pipeline does not produce high AUCs from random labels; more permutations would be needed to report a smaller p-value.

### Where the model looks (Grad-CAM)
![Grad-CAM on the template](figures/step9_gradcam_group.png)

Group-average attention of the rigorous models on people they had not seen, drawn on the MNI template (no participant images). Attention concentrates over the central brain: the brain covers about 40% of the image but receives about 55% of the attention, and the hippocampus and lateral-ventricle labels receive about 1.7× their area share (in 96-97% of people). The maps are coarse (5 × 5 grid, about 45 mm per cell), so they rule out obvious shortcuts such as background or image edges but do not localise individual structures.
<!-- RESULTS-END -->

### Volumetric baseline (69 people, one scan each)
| Model | AUC [95% CI] | Sensitivity | Specificity |
|---|---|---|---|
| Parenchyma + ventricles + age + sex | 0.906 [0.822-0.973] | 0.91 | 0.78 |
| Parenchyma + ventricles | 0.883 [0.778-0.962] | 0.93 | 0.65 |
| Age + sex only | 0.311 [0.179-0.458] | — | — |

Age and sex carry no signal because the groups were age-matched (cross-validation with no signal tends to fall below 0.5 at this sample size). Enlarged ventricles alone give AUC 0.85.

### Brain atrophy over time
![Group atrophy](figures/step8_group_atrophy.png)

| | Controls | AD | AD − controls |
|---|---|---|---|
| Parenchymal volume, % per year [95% CI] | −0.42 [−0.77, −0.07] | −1.47 [−1.72, −1.22] | −1.05 [−1.48, −0.62] |

- Same-day repeat scans (185 pairs): CV 0.68%, ICC 0.988 for head-size-normalised parenchymal volume. Single-scan noise is larger than one year of normal ageing, so individual rates need several visits.
- Sample size per arm to detect a 25% slowing of atrophy with 80% power: **135** [75-218] for total atrophy, **278** [131-660] for atrophy beyond normal ageing. These numbers apply to this simple measurement pipeline; dedicated change measures should need fewer people.

## Limitations
- **Small sample**: 69 people. Confidence intervals are wide (about ±0.08 AUC) and differences between models of a few AUC points are not resolvable.
- **Single centre**, one acquisition geometry. No external validation; performance on other scanners and populations is unknown.
- **Clinically easy contrast**: diagnosed mild-to-moderate AD vs healthy controls. No mild cognitive impairment, preclinical AD or other dementias. Real clinical questions are harder, and atrophy is not specific to Alzheimer's disease.
- **2D slices** at fixed template positions after affine registration, resized to 160 px. A 3D model or native resolution might do better.
- **Simple volumetrics**: a 3-class intensity model and an atlas-based ventricle proxy, not a validated segmentation (e.g. FreeSurfer) or a dedicated change measure (e.g. boundary shift integral).
- Labels are clinical diagnoses at study entry, without amyloid or tau confirmation.
- Hyperparameters were pre-specified, not tuned, and were the same for all protocols; a tuned rigorous model could score somewhat higher.

## Future work
- External validation on ADNI and OASIS (different scanners, field strengths and populations).
- Mild cognitive impairment and prodromal stages, and prediction of progression rather than diagnosis.
- Combining MRI with plasma biomarkers (e.g. p-tau217, amyloid-β42/40, NfL, GFAP).
- 3D models, and dedicated longitudinal change measures for trial-size estimates.

## Data ethics & governance
- **Consent and approvals.** MIRIAD was collected by its investigators under their ethics approval and participant consent; see Malone et al. (2013). Access for this project followed the MIRIAD data request process and its terms of use.
- **Data use terms.** The data are used only for this research project and are not redistributed. MIRIAD is acknowledged and cited as required (below).
- **De-identification.** MIRIAD provides pseudonymised IDs and no direct identifiers. The images are whole-head and not defaced, so facial features could be reconstructed from them. For that reason no individual image, slice, attention map or per-person trajectory is published here; public figures show only group-level summaries or the MNI template.
- **No re-identification.** No attempt is made to link participants to any other source or to re-identify anyone.
- **What is in this repository.** Code, documentation and aggregate (group-level) results only. Raw images, spreadsheets, derived per-scan features, per-person predictions, trained models and the SQLite database stay on the local machine and are excluded by `.gitignore`.
- **Legal frameworks.** Brain MRI and clinical scores are health data. Under the EU/UK GDPR, health data are a special category of personal data (Article 9), and pseudonymised data remain personal data. India's Digital Personal Data Protection Act, 2023 likewise requires a lawful basis (such as consent), purpose limitation, security safeguards and limits on retention for digital personal data. This project follows those principles in practice: a single research purpose, data minimisation (only aggregates leave the machine) and local storage. This is a description of practice, not legal advice.
- **Not a medical device.** The models and app are for research and education only and must not be used for diagnosis.

## How to run
Requires the MIRIAD data under `data/raw/miriad/` (images) and `data/raw/miriad/clinical/` (tables). Tested on Windows 11, Python 3.12, NVIDIA GTX 1650 (4 GB).

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install hd-bet==2.0.1                              # brain extraction (downloads weights on first use)

python -m src.inventory                 # Step 1: data inventory
python -m src.qc                        # Step 2: data quality checks
python -m src.get_templates             # MNI152 template files (TemplateFlow)
python -m src.preprocess n4             # Step 3: bias correction
python -m src.preprocess bet            #         brain masks (GPU, ~4.6 h for 708 scans)
python -m src.preprocess register       #         registration, normalisation, slices
python -m src.preprocess repair         #         re-register scans failing consistency checks
python -m src.preprocess qc             #         QC figures
python -m src.features                  # Step 4: tissue volumes
python -m src.baseline                  #         volumetric baseline
python -m src.experiments naive_slice   # Step 5: naive CNNs
python -m src.experiments naive_scan
python -m src.experiments rigorous --repeats 3        # Step 6: rigorous CNN
python -m src.experiments rigorous_base --repeats 3
python -m src.experiments permutation --n-perm 19
python -m src.compare                   # Step 7: leakage comparison
python -m src.longitudinal              # Step 8: atrophy rates
python -m src.explain                   # Step 9: Grad-CAM
python -m src.db build                  # Step 10: SQLite database
streamlit run app/app.py                # Step 11: app
```

Outputs: public, group-level results in `results/public/` and `figures/`; everything participant-level goes to git-ignored folders (`data/processed/`, `results/`, `figures/private/`, `models/`).

A short write-up is in [docs/writeup.md](docs/writeup.md).

## Software
HD-BET (Isensee et al., 2019), MNI152NLin2009cAsym template via TemplateFlow, PyTorch/torchvision, SimpleITK, statsmodels, scikit-learn, pytorch-grad-cam.

## Citation and acknowledgement
The data used in this project were obtained from the **MIRIAD** database ([http://miriad.drc.ion.ucl.ac.uk](http://miriad.drc.ion.ucl.ac.uk)). We thank the MIRIAD investigators for making the data available.

**Reference** (as required by the MIRIAD terms of use):

Malone IB, Cash D, Ridgway GR, Macmanus DG, Ourselin S, Fox NC, Schott JM. MIRIAD-Public release of a multiple time point Alzheimer's MR imaging dataset. Neuroimage. 2012 Dec 28;70C:33-36 doi:10.1016/j.neuroimage.2012.12.044. [https://doi.org/10.1016/j.neuroimage.2012.12.044](https://doi.org/10.1016/j.neuroimage.2012.12.044)

**Acknowledgement** (statement required by the MIRIAD terms of use, reproduced verbatim):

> Data used in the preparation of this article were obtained from the MIRIAD database (http://miriad.drc.ion.ucl.ac.uk). The MIRIAD investigators did not participate in analysis or writing of this report. The MIRIAD dataset is made available through the support of the UK Alzheimer's Society (Grant RF116). The original data collection was funded through an unrestricted educational grant from GlaxoSmithKline (Grant 6GKC).
