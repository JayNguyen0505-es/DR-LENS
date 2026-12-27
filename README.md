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
          ┌──────────────────────────────────────────────────────────────┴──────┐
          ▼                                                                     ▼
 [ Threshold refitting ]                                             [ Four ordinal heads ]
          │                                                  anchored-10, anchored-78, unanchored, CORN
          │                                                                     │
          │                                                                     ▼
          │                                                   mean of the four heads, blended with s(x)
          │                                                                     │
          └───────────────────────────────► [ Guard ] ◄─────────────────────────┘
                                                │
                                                ▼
                                      grade under the local protocol
```

---

## Key Features

- **Few-shot rule adaptation**: learns a local decision rule from 80 labelled images, without retraining the networks.
- **Lesion evidence**: 10 basic and 68 spatial features (counts, areas, quadrants, image halves) of microaneurysms, hemorrhages, hard exudates and soft exudates.
- **Source-anchored ordinal heads**: proportional-odds and CORN heads whose cut-points and lesion effects shrink towards the source rule.
- **Averaged heads**: the mean of four regularized heads, blended with the frozen score, is more stable than a single head when labels are few.
- **Guard**: under-grading at the protected boundary never exceeds that of threshold refitting on the same images.
- **Shift analysis**: a conditional permutation test describes a protocol as a *definition shift*, a *threshold shift* or *compatible*. It does not affect the grades.
- **Any ordinal score**: the adapter only needs a scalar score and lesion features, so other graders can be plugged in.

---

## Results

**Zero-shot, all 1,744 gradable Messidor-2 images** (no Messidor-2 labels used)

| Frozen grader | QWK | Accuracy | Macro F1 | AUC (5 grades) | AUC (referable DR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ConvNeXt-V2 | 0.866 | 76.9% | 71.8% | 0.925 | 0.978 |
| **ConvNeXt-V2 + EfficientNet-B7-CBAM** | **0.872** | **77.8%** | 70.0% | **0.935** | **0.979** |

**Adaptation to a new protocol** (QWK, single ConvNeXt-V2 grader, 20 × 5-fold cross-validation)

| Target protocol | Labels | Threshold refitting | LENS | Gain [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Canadian (MAPLES-DR) | 80 | 0.744 | **0.819** | +0.075 [+0.023, +0.142] |
| Canadian (MAPLES-DR) | all | 0.760 | **0.830** | +0.070 [+0.012, +0.142] |
| MESSIDOR count rule (held out) | 80 | 0.8938 | **0.9034** | +0.0096 [+0.0044, +0.0148] |
| MESSIDOR count rule (held out) | all | 0.9006 | **0.9108** | +0.0102 [+0.0026, +0.0182] |
| ICDR (Messidor-2) | 80 | 0.867 | **0.875** | +0.008 [+0.004, +0.012] |
| ICDR (Messidor-2) | all | 0.873 | **0.888** | +0.015 [+0.008, +0.023] |
| ICDR (DDR) | 80 | **0.863** | 0.861 | -0.002 [-0.004, -0.001] |
| ICDR (DDR) | all | 0.871 | **0.874** | +0.004 [+0.000, +0.007] |
| ICDR (IDRiD) | all (about 80) | **0.816** | 0.815 | -0.001 [-0.013, +0.012] |

**With the two-network score** (development targets, all labels)

| Target protocol | Threshold refitting | LENS | Gain [95% CI] |
| :--- | :---: | :---: | :---: |
| ICDR (Messidor-2) | 0.882 | **0.899** | +0.017 [+0.010, +0.026] |
| ICDR (DDR) | 0.886 | **0.890** | +0.004 [+0.001, +0.007] |
| ICDR (IDRiD) | **0.825** | 0.817 | -0.008 [-0.025, +0.008] |
| Canadian (MAPLES-DR) | 0.734 | **0.808** | +0.074 [+0.017, +0.142] |

On the held-out MESSIDOR rule, LENS with 80 labels also lowers under-grading of the top grade from 16.34% to 12.09%, while over-call rises from 4.45% to 5.75%.

---

## Repository Structure

```text
├── lens/                     # The adapter (NumPy, SciPy, scikit-learn; runs on a CPU)
│   ├── adapter.py            #   LENS class: fit, predict, diagnosis
│   ├── thresholds.py         #   Threshold refitting and the source anchor
│   ├── heads/                #   Anchored, unanchored and CORN heads
│   ├── candidates.py         #   Candidate rules and complexity charges
│   ├── selection.py          #   One-standard-error rule of the one-rule ablation
│   ├── dependence.py         #   Lesion-dependence permutation test
│   ├── safe.py               #   The guard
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
