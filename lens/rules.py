"""Fixed grading rules on lesion masks: the controlled relabelling of the paper.

The rules approximate the written ICDR, Canadian and MESSIDOR criteria. Mask components cannot
identify blot hemorrhages, so the grades are not clinical labels.
"""
import cv2
import numpy as np

LESIONS = ("MA", "HE", "EX", "SE", "IRMA", "NV")


def count_components(mask):
    """Component count, per quadrant and per upper/lower half, around the image centre."""
    if mask is None:
        return dict(n=0, quadrant=np.zeros(4, int), half=np.zeros(2, int))
    n, _, _, centre = cv2.connectedComponentsWithStats((mask > 0).astype("uint8"), connectivity=8)
    h, w = mask.shape
    quadrant = np.bincount((centre[1:, 0] >= w / 2).astype(int) + 2 * (centre[1:, 1] >= h / 2).astype(int), minlength=4)
    return dict(n=n - 1, quadrant=quadrant, half=quadrant.reshape(2, 2).sum(1))


def grades(masks):
    """`masks`: dict lesion -> 2-D array, or None when the lesion was not annotated."""
    d = {k: count_components(masks.get(k)) for k in LESIONS}
    ma, he, nv = d["MA"]["n"], d["HE"]["n"], d["NV"]["n"] > 0
    anything = any(d[k]["n"] for k in LESIONS)

    icdr = 1 if anything else 0
    if he or d["EX"]["n"] or d["SE"]["n"]:
        icdr = 2
    if np.all(d["HE"]["quadrant"] >= 20) or d["IRMA"]["n"]:
        icdr = 3
    if nv:
        icdr = 4

    canadian = int(anything)
    halves = int((d["HE"]["half"] >= 4).sum())
    if halves:
        canadian = halves + 1
    if nv:
        canadian = 4

    messidor = 0
    if 0 < ma <= 5 and he == 0:
        messidor = 1
    if 5 < ma < 15 or 0 < he < 5:
        messidor = 2
    if ma >= 15 or he >= 5 or nv:
        messidor = 3
    return dict(icdr=icdr, canadian=canadian, messidor=messidor)
