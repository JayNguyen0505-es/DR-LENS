"""Controlled relabelling: grades from a user's own copies of the FGADR lesion masks."""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from lens.rules import grades

FOLDERS = dict(MA="Microaneurysms_Masks", HE="Hemohedge_Masks", EX="HardExudate_Masks",
               SE="SoftExudate_Masks", IRMA="IRMA_Masks", NV="Neovascularization_Masks")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fgadr", type=Path, required=True, help="the FGADR 'Seg-set' folder")
    p.add_argument("--images", required=True, help="CSV with an id column")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = []
    for image_id in pd.read_csv(a.images, dtype={"id": str}).id:
        # A missing IRMA or NV mask means "not annotated".
        masks = {k: cv2.imread(str(a.fgadr / folder / f"{image_id}.png"), 0) for k, folder in FOLDERS.items()}
        absent = [k for k in ("MA", "HE", "EX", "SE") if masks[k] is None]
        if absent:
            raise FileNotFoundError(f"{image_id}: missing masks {absent}")
        rows.append(dict(id=image_id, **grades(masks)))
    pd.DataFrame(rows).to_csv(a.output, index=False)


if __name__ == "__main__":
    main()
