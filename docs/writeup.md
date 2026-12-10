# How much does subject-level leakage flatter MRI classifiers for Alzheimer's disease?

*An independent analysis on the MIRIAD dataset. Research only, not for diagnosis.*

## The question

Deep-learning papers on brain MRI often report near-perfect accuracy for detecting Alzheimer's disease (AD). A common reason is how the data are split. Each person contributes many 2D slices and often several scans. If slices or scans are shuffled into training and test sets at random, the same person sits on both sides. The model can then recognise the person, not the disease, and the test score says little about a new patient.

I asked three questions on one public dataset:
1. How much does this leakage inflate results when everything else is kept identical?
2. What is the honest, person-level performance, and does a CNN beat two simple brain volumes?
3. How fast does the brain shrink in AD, how reliably can it be measured, and what does that mean for trial size?

## Data

MIRIAD contains 708 T1-weighted MRI scans of 69 people from one centre: 46 with mild-to-moderate AD and 23 age-matched healthy controls (mean age about 69 in both groups). People were scanned at 3 to 9 visits over up to two years, and twice on the same day at three visits. The data are used under the MIRIAD data use agreement. Nothing at the person level is published: no images, spreadsheets, per-person results or trained models. Only code and group-level results are shared.

## What I did

**Preprocessing.** Every scan was bias-corrected (N4), skull-stripped with HD-BET, and aligned to the MNI152 template with an affine transform. A separate head-to-head registration gave a head-size factor. A per-person consistency check (head size should not change over two years) caught four failed registrations that global quality metrics had missed; they were re-registered and checked by eye. From each aligned brain I took 8 coronal slices through the hippocampus and 8 axial slices through the lateral ventricles, at fixed template positions.

**Volumetric baseline.** Brain tissue volume and a ventricular fluid measure, both divided by head size, plus age and sex, in a logistic regression. One scan per person; 5-fold cross-validation repeated 20 times, always split by person. Memory scores (MMSE, CDR) were never used as inputs because they help define the diagnosis.

**CNN experiments.** One ImageNet-pretrained ResNet18 on 160 × 160 slices, with fixed hyperparameters, augmentation and early stopping. Only the split changed:
- *naive by slice*: all 11,328 slices shuffled;
- *naive by scan*: whole scans shuffled, so a person's other visits stay in training;
- *rigorous by person*: grouped, stratified 5-fold cross-validation, repeated 3 times. The validation set used for early stopping also holds out whole people, and the code asserts that no person appears in two sets.

Predictions were averaged per scan and then per person. AUC confidence intervals come from bootstrapping people, not slices. Slices of one person are not independent, and treating them as independent would give falsely narrow intervals.

**Longitudinal model.** A linear mixed model of log brain-tissue volume over time, with a separate intercept and slope for each person. Same-day repeat scans measured reliability. A standard formula gave the number of patients per arm needed to detect a 25% slowing of atrophy.

## Results

| | AUC (person level) | Errors in 69 people | Brier score |
|---|---|---|---|
| Naive CNN, slice split | 1.000 | 0 | 0.001 |
| Naive CNN, scan split | 1.000 | 0 | 0.001 |
| **Rigorous CNN, split by person** | **0.964 ± 0.016 per repeat** (0.980 averaged over repeats) | 7 | 0.066 |
| Volumetric baseline | 0.906 [0.822-0.973] | 9 | 0.102 |

**Leakage produces a perfect-looking model.** Both naive splits gave flawless scores with almost total confidence. Splitting by scan did not help: 61 to 63 of the 69 people still had other scans in training.

**The honest model is good, but not perfect.** Split by person, the CNN reached AUC 0.96 (95% CI of the repeat-averaged model 0.95-1.00), sensitivity 93% and specificity 83%. Using only each person's first scan gave the same result (0.977), so it does not depend on averaging many scans. With diagnosis labels shuffled across people, the same pipeline scored AUC 0.34-0.69 (mean 0.47) in 19 runs, never near 0.98 (p = 0.05, the smallest possible with 19 runs).

**The AUC gap is small here, and that matters.** Telling moderate AD from healthy controls is easy, so the honest AUC is already close to 1. Leakage could add only about 0.02-0.04. What leakage mainly changed was confidence: the Brier score, which measures how wrong the predicted probabilities are, was 70 to 110 times lower for the leaky models. A clinician who trusted the leaky model's certainty would be misled on new patients. On harder problems, such as early disease or predicting decline, the honest AUC is lower and leakage has much more room to inflate it.

**The CNN adds information beyond two volumes.** Compared with the volumetric baseline on the same people, the CNN's AUC was higher by 0.074 (95% CI 0.014-0.148, p = 0.009). Grad-CAM maps on unseen people show attention focused on the central brain, around the ventricles and medial temporal regions. The brain covers about 40% of each image but received about 55% of the attention. The maps are coarse, so they rule out obvious shortcuts but do not pinpoint structures.

**Brain shrinkage.** Brain tissue shrank by 1.47% per year in AD (95% CI 1.22-1.72) and 0.42% per year in controls (0.07-0.77). The difference was about 1.05% per year (p < 0.00001). Scans of the same person taken on the same day agreed within 0.68% (ICC 0.988). That noise is larger than a year of normal ageing, so several visits are needed to measure one person's rate. With this measure, a trial would need about 135 patients per arm to detect a 25% slowing of total atrophy, or about 280 per arm counting only atrophy beyond normal ageing.

## Limitations

The study has 69 people from one centre, so confidence intervals are wide and there is no external validation. The contrast (diagnosed AD vs healthy controls) is easier than real clinical questions, and atrophy is not specific to Alzheimer's disease. The models use 2D slices at reduced resolution, the volumes come from a simple tissue model rather than a validated segmentation tool, and hyperparameters were fixed rather than tuned.

## Next steps

- Validate on ADNI and OASIS, which add other scanners and populations.
- Move to mild cognitive impairment and prediction of decline, where leakage is likely to matter more.
- Combine MRI with plasma biomarkers such as p-tau217.
- Use a dedicated change measure to reduce the trial sizes estimated here.

## Take-home message

Always split by person, and report calibration as well as AUC. On MIRIAD, a correctly evaluated CNN separates moderate Alzheimer's disease from healthy ageing well (AUC about 0.96), better than two simple volumes. The perfect scores from leaky splits do not tell you how the model will do on new patients.

---
**Acknowledgement.** Data used in the preparation of this article were obtained from the MIRIAD database (http://miriad.drc.ion.ucl.ac.uk). The MIRIAD investigators did not participate in analysis or writing of this report. The MIRIAD dataset is made available through the support of the UK Alzheimer's Society (Grant RF116). The original data collection was funded through an unrestricted educational grant from GlaxoSmithKline (Grant 6GKC).

**Reference.** Malone IB, Cash D, Ridgway GR, Macmanus DG, Ourselin S, Fox NC, Schott JM. MIRIAD-Public release of a multiple time point Alzheimer's MR imaging dataset. Neuroimage. 2012 Dec 28;70C:33-36 doi:10.1016/j.neuroimage.2012.12.044.

Code and full methods: see the repository README.
