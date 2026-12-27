"""Rough disc and fovea positions from image brightness, without any annotation."""
import cv2
import numpy as np


def estimate(image):
    """Disc and fovea as (x, y) fractions of the image size, and the axis between them."""
    small = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(float)
    smooth = cv2.GaussianBlur(grey, (0, 0), 5)
    yy, xx = np.indices(grey.shape)
    eligible = (grey > 7) & (xx >= 38) & (xx <= 217) & (yy >= 38) & (yy <= 217)
    if not eligible.any():
        raise ValueError("No retinal field in the image centre")
    dy, dx = np.unravel_index(np.where(eligible, smooth, -np.inf).argmax(), grey.shape)
    candidates = []
    for sign in (-1, 1):
        fx = int(np.clip(dx + sign * 64, 38, 217))
        region = eligible & (abs(xx - fx) <= 10) & (abs(yy - dy) <= 20)
        if region.any():
            fy, fx = np.unravel_index(np.where(region, smooth, np.inf).argmin(), grey.shape)
            candidates.append((smooth[fy, fx], fx, fy))
    _, fx, fy = min(candidates)
    disc = (np.array([dx, dy]) + 0.5) / 256 - 0.5 / 768
    fovea = (np.array([fx, fy]) + 0.5) / 256 - 0.5 / 768
    axis = fovea - disc
    return dict(disc=disc, fovea=fovea, axis=-axis if axis[0] < 0 else axis)
