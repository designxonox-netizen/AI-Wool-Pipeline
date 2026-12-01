"""Alinierea rezultatului AI pe Master (ECC), înainte de Hard Composite Guard.

Modelele generative pot deplasa/scala ghemul cu câțiva pixeli. Rezultatul AI nu intră
niciodată direct în poza finală: îl aliniem pe Master, apoi păstrăm doar zona din Mask_Lana.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AlignResult:
    image: np.ndarray
    warp: np.ndarray
    correlation: float


def _edges(img: np.ndarray) -> np.ndarray:
    """Comparăm structura (gradientul), nu culoarea: AI-ul a schimbat deja culoarea."""
    gray = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return mag / max(float(mag.max()), 1e-6)


def align_to_master(
    generated: np.ndarray,
    master: np.ndarray,
    wool_alpha: np.ndarray | None = None,
    motion: int = cv2.MOTION_AFFINE,
    max_side: int = 1024,
) -> AlignResult:
    """Aliniază `generated` pe `master` (ambele RGB float [0,1]) cu ECC pe hărți de muchii."""
    if generated.shape[:2] != master.shape[:2]:
        generated = cv2.resize(generated, (master.shape[1], master.shape[0]), interpolation=cv2.INTER_CUBIC)

    h, w = master.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = (int(round(w * scale)), int(round(h * scale)))
    tmpl = cv2.resize(_edges(master), small, interpolation=cv2.INTER_AREA)
    src = cv2.resize(_edges(generated), small, interpolation=cv2.INTER_AREA)

    input_mask = None
    if wool_alpha is not None:
        dil = cv2.dilate((wool_alpha > 0.1).astype(np.uint8), np.ones((31, 31), np.uint8))
        input_mask = cv2.resize(dil, small, interpolation=cv2.INTER_NEAREST)

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    corr, warp = cv2.findTransformECC(tmpl, src, warp, motion, criteria, input_mask, 5)

    warp_full = warp.copy()
    warp_full[:, 2] /= scale
    aligned = cv2.warpAffine(
        generated,
        warp_full,
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    return AlignResult(image=np.clip(aligned, 0, 1).astype(np.float32), warp=warp_full, correlation=float(corr))
