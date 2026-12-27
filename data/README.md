# Data

Request or download each dataset from its provider and accept its terms.

| Dataset | Role in the paper | Source |
| :--- | :--- | :--- |
| EyePACS | grader training | [Kaggle](https://www.kaggle.com/competitions/diabetic-retinopathy-detection) |
| APTOS 2019 | grader training; healthy negatives for MS-Lesion | [Kaggle](https://www.kaggle.com/c/aptos2019-blindness-detection) |
| FGADR | grader and MS-Lesion training; controlled relabelling | [on request](https://csyizhou.github.io/FGADR/) |
| IDRiD | MS-Lesion training; ICDR target | [IEEE DataPort](https://doi.org/10.21227/H25W98) |
| e-ophtha | MS-Lesion training | [ADCIS](https://www.adcis.net/en/third-party/e-ophtha/) |
| Messidor-2 | ICDR target | [images, ADCIS](https://www.adcis.net/en/third-party/messidor2/); [adjudicated grades, Kaggle](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) |
| DDR | ICDR target | [authors](https://github.com/nkicsl/DDR-dataset) |
| MAPLES-DR | Canadian target | [figshare](https://doi.org/10.6084/m9.figshare.24328660) |
| MESSIDOR | held-out count rule | [ADCIS](https://www.adcis.net/en/third-party/messidor/) |

Keep the images of one patient or examination in one split, and remove duplicates between the training sets and the targets.

## Files to prepare

**Grader manifests** (`train.csv`, `select.csv`, calibration images): columns `id, path, source, grade`, with ICDR grades 0–4. `select.csv` holds source images for checkpoint selection only.

**Lesion manifest** (`lesions.json`): a list of rows such as
```json
{
  "source": "fgadr", "id": "0001_1", "path": "images/0001_1.png", "group": "0001", "split": "train",
  "masks": {"MA": "masks/MA/0001_1.png", "HE": "masks/HE/0001_1.png", "EX": "masks/EX/0001_1.png", "SE": "masks/SE/0001_1.png"},
  "available": [true, true, true, true, false, false]
}
```
`available` follows the order MA, HE, EX, SE, IRMA, NV and marks the types that were annotated. Healthy APTOS photographs use the source name `aptos_negative`, no masks, and `available` true for the first four types.

**Target manifest** (`target.csv`): columns `id, path`.

**Target grades** (`grades.csv`): columns `id, grade` and, when known, `group` (examination or duplicate group).

**Adapter input** (`target.npz`, written by `experiments.make_target`): `ids`, `y`, `score`, `lesions` (n × 78) and `groups`.

For MAPLES-DR, extract the features with `--disc-fovea-halves`: the two upper/lower hemorrhage counts of the basic set are then split at the estimated disc–fovea line, as in the paper. All other targets use the image centre.
