# LENS: Lesion Evidence for New grading Standards

[![Paper](https://img.shields.io/badge/Paper-under_review-blue)](#citation)
[![Framework](https://img.shields.io/badge/Framework-PyTorch_%7C_scikit--learn-orange)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.11%2B-brightgreen)](https://python.org)

Official implementation of the paper:
**"Beyond Threshold Adaptation: Few-Shot Ordinal Recognition under Grading-Protocol Shift"**
*Truong Thinh Nguyen, Hai Phong Nguyen, Truong Thanh Hung Nguyen, Hoang-Loc Cao, Phuc Truong Loc Nguyen, Giang Son Tran, and Hung Cao*

---

## Overview

The same retinal findings can receive different grades under different grading protocols. On 165 photographs that carry two published grades, one fixed set of predictions reaches a quadratic weighted kappa (QWK) of 0.843 against the international (ICDR) grades and 0.527 against the Canadian grades. The images and the predictions are identical; only the grading standard changed.

**LENS** adapts a frozen diabetic retinopathy grader to a new grading protocol with a few local labels. It keeps the networks fixed, adds lesion evidence to the severity score, and learns only the decision rule.

```
Fundus photograph
   │
   ├──► [ Frozen severity grader ] ───────────► score s(x) ─────────────┐
   │      ConvNeXt-V2-base, 512 px                                       │
   │      (+ EfficientNet-B7 + CBAM, 768 px, for the ensemble)           │
   │                                                                     ▼
   └──► [ MS-Lesion ] ──► 78 lesion features ────────────────► [ LENS adapter ] ◄── a few labelled
          ConvNeXt-S + UPerNet, 3 seeds                                  │          target images
          MA, HE, EX, SE                                                 │
                                                                         ▼
          ┌──────────────────────┬───────────────────────────────────────┴──────┐
          ▼                      ▼                                              ▼
 [ Threshold refitting ]  [ Four ordinal heads ]                  [ Lesion-dependence test ]
          │               anchored-10, anchored-78,                conditional permutation, B = 200
          │               unanchored, CORN                                      │
          │                      └──────────────┬───────────────────────────────┘
          │                                     ▼
          │              LENS-Select    simplest rule within one standard error
          │              LENS-Ensemble  mean of the four heads, blended with the score
          └────────────► LENS-Safe      LENS-Ensemble, bounded by threshold refitting
```

---

## Key Features

- **Few-shot rule adaptation**: works from 80 labelled images and returns threshold refitting exactly when the labels are too few or show no need for lesion evidence.
- **Lesion evidence**: 10 basic and 68 spatial features (counts, areas, quadrants, image halves) of microaneurysms, hemorrhages, hard exudates and soft exudates.
- **Source-anchored ordinal heads**: proportional-odds and CORN heads whose cut-points and lesion effects shrink towards the source rule.
- **Diagnosis of the shift**: a conditional permutation test reports a *definition shift*, a *threshold shift* or a *compatible* protocol.
- **LENS-Safe guard**: under-grading at the protected boundary never exceeds that of threshold refitting on the same images.
- **Any ordinal score**: the adapter only needs a scalar score and lesion features, so other graders can be plugged in.

---

## Results

**Zero-shot, all 1,744 gradable Messidor-2 images** (no Messidor-2 labels used)

| Frozen grader | QWK | Accuracy | Macro F1 | AUC (5 grades) | AUC (referable DR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ConvNeXt-V2 | 0.866 | 76.9% | 71.8% | 0.925 | 0.978 |
| **ConvNeXt-V2 + EfficientNet-B7-CBAM** | **0.872** | **77.8%** | 70.0% | **0.935** | **0.979** |

**Adaptation to a new protocol** (QWK, single ConvNeXt-V2 grader, 20 × 5-fold cross-validation)

| Target protocol | Labels | Threshold refitting | LENS-Ensemble | LENS-Safe | LENS-Safe gain [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Canadian (MAPLES-DR) | 80 | 0.744 | 0.810 | **0.818** | +0.074 [+0.022, +0.139] |
| Canadian (MAPLES-DR) | all | 0.760 | 0.829 | **0.830** | +0.070 [+0.012, +0.142] |
| MESSIDOR count rule (held out) | 80 | 0.8938 | **0.9039** | 0.9032 | +0.0094 [+0.0045, +0.0147] |
| MESSIDOR count rule (held out) | all | 0.9006 | **0.9121** | 0.9108 | +0.0102 [+0.0026, +0.0182] |
| ICDR (Messidor-2) | all | 0.873 | **0.889** | 0.888 | +0.015 [+0.008, +0.023] |

**With the two-network score** (all labels; added after the main study, see the supplement for both label budgets)

| Target protocol | Threshold refitting | LENS-Ensemble | LENS-Safe | LENS-Safe gain [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| ICDR (Messidor-2) | 0.882 | 0.898 | **0.899** | +0.017 [+0.010, +0.026] |
| ICDR (DDR) | 0.886 | **0.890** | **0.890** | +0.004 [+0.001, +0.007] |
| ICDR (IDRiD) | **0.825** | 0.820 | 0.820 | -0.005 [-0.018, +0.007] |
| Canadian (MAPLES-DR) | 0.734 | **0.831** | 0.808 | +0.074 [+0.017, +0.142] |

On the held-out MESSIDOR rule, LENS-Safe with 80 labels also lowers under-grading of the top grade from 16.34% to 12.36%.

---

## Repository Structure

```text
├── lens/                     # The adapter (NumPy, SciPy, scikit-learn; runs on a CPU)
│   ├── adapter.py            #   LENS class: fit, predict, diagnosis
│   ├── thresholds.py         #   Threshold refitting and the source anchor
│   ├── heads/                #   Anchored, unanchored and CORN heads
│   ├── candidates.py         #   Candidate rules and complexity charges
│   ├── selection.py          #   LENS-Select: one-standard-error rule
│   ├── dependence.py         #   Lesion-dependence permutation test
│   ├── safe.py               #   LENS-Safe guard
│   ├── protocol.py           #   Group-disjoint folds and label budgets
│   ├── stats.py              #   Paired group bootstrap and Holm adjustment
│   ├── linear_probe.py       #   Linear-probe baseline
│   ├── rules.py              #   Mask-based rules of the controlled relabelling
│   └── order.py              #   Merged, split and reversed pairs
├── grader/                   # Severity graders: training, source cut-points, frozen scores
├── ms_lesion/                # MS-Lesion: training, evaluation, 78 lesion features
├── experiments/              # Cross-validation, zero-shot metrics, relabelling, pair analysis
├── examples/demo.py          # Synthetic example, no data needed
├── tests/                    # Unit tests
├── data/README.md            # Where to get each dataset and which files to prepare
└── third_party/              # Licences of adapted code
```

---

## Installation

```bash
git clone https://github.com/JayNguyen0505-es/DR-LENS.git
cd DR-LENS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The adapter alone needs only `numpy`, `scipy`, `scikit-learn` and `pandas`. Training and inference of the networks need a CUDA GPU.

---

## Quickstart

### 1. Try LENS without any data
```bash
python -m examples.demo
```

### 2. Use LENS in your code
```python
from lens import LENS

model = LENS(classes=5)                      # grades of the target protocol
model.fit(score, lesions, y, groups=exam)    # score: (n,), lesions: (n, 78), y: target grades
grades = model.predict(new_score, new_lesions)

grades["safe"]        # LENS-Safe
grades["ensemble"]    # LENS-Ensemble
grades["select"]      # LENS-Select
grades["threshold"]   # threshold refitting
model.diagnosis       # outcome and p-value of the lesion-dependence test
```
`source_cuts` holds the cut-points of the frozen grader on its own source labels. The default is our ConvNeXt-V2 grader; use `lens.config.SOURCE_CUTS["ensemble"]` for the two-network score, or your own four values.

### 3. Train the frozen networks
Prepare the manifests in [`data/README.md`](data/README.md), then:
```bash
python -m grader.train_convnextv2 --train train.csv --select select.csv --output runs/convnextv2

python -m grader.train_b7_cbam --train train.csv --select select.csv --output runs/b7_600 \
    --resolution 600 --epochs 6 --batches 468 --lr 2e-5
python -m grader.train_b7_cbam --train train.csv --select select.csv --output runs/b7_768 \
    --resolution 768 --epochs 10 --batches 732 --lr 1e-5 --init runs/b7_600/best.pth

for seed in 0 1 2; do
  python -m ms_lesion.train --manifest lesions.json --cache cache/lesions --output runs/ms_lesion_$seed --seed $seed
done
```

### 4. Compute scores and lesion features
```bash
python -m grader.predict --model convnextv2 --checkpoint runs/convnextv2/best.pth --manifest target.csv --output convnextv2.csv
python -m grader.predict --model b7_cbam --checkpoint runs/b7_768/best.pth --manifest target.csv --output b7_cbam.csv
python -m ms_lesion.extract --manifest target.csv --output lesions.npz \
    --checkpoints runs/ms_lesion_0/best.pt runs/ms_lesion_1/best.pt runs/ms_lesion_2/best.pt
```
New networks need their own source cut-points: run `python -m grader.calibrate` on source calibration scores and pass the result to `LENS(source_cuts=...)`.

### 5. Run the evaluation protocol
```bash
python -m experiments.make_target --grades grades.csv --scores convnextv2.csv --lesions lesions.npz --output target.npz
python -m experiments.run_cv --data target.npz --classes 5 --budgets 80 full --workers 8
```
Pass both score files to `--scores` and add `--grader ensemble` to adapt the two-network score. `--folds` selects the fold scheme of the paper: `stratified` for MAPLES-DR (default), `random` for Messidor-2, DDR and IDRiD, `balanced` for the MESSIDOR count rule (with `--classes 4`), and `relabelled` for the controlled relabelling.

### 6. Other analyses
```bash
python -m experiments.zero_shot --scores scores.csv
python -m experiments.relabel --fgadr path/to/FGADR/Seg-set --images fgadr_ids.csv --output relabelled.csv
python -m experiments.label_order --grades two_protocols.csv --source icdr --target canadian
```

### 7. Tests
```bash
python -m pytest -q
```

---

## Data and Weights

This repository contains code only. The datasets come from their original providers under the providers' terms, and [`data/README.md`](data/README.md) lists them. Photographs, lesion masks, reference grades, per-image predictions and trained weights are not included, because the training data are licensed for non-commercial research and may not be redistributed.

LENS is research software and is not a medical device.

---

## Citation

```bibtex
@unpublished{nguyen2026lens,
  author = {Nguyen, Truong Thinh and Nguyen, Hai Phong and Nguyen, Truong Thanh Hung and Cao, Hoang-Loc and
            Nguyen, Phuc Truong Loc and Tran, Giang Son and Cao, Hung},
  title  = {Beyond Threshold Adaptation: Few-Shot Ordinal Recognition under Grading-Protocol Shift},
  note   = {Under review},
  year   = {2026}
}
```

---

## Acknowledgements

The CORN head adapts code from [coral-pytorch](https://github.com/Raschka-research-group/coral-pytorch) (MIT), and the permutation test adapts a helper from [permute](https://github.com/statlab/permute) (BSD-3-Clause); see [`third_party/`](third_party). The networks build on [timm](https://github.com/huggingface/pytorch-image-models) and [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).

---

## License

A licence will be added once all authors have agreed on it. Until then, please contact the authors before reusing the code. Adapted third-party code keeps its own licence, and the dataset terms are unaffected.
