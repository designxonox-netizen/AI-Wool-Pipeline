"""Standardizarea pozei-mostră: balans de alb pe Gray Card 18% + culoarea țintă.

Deocamdată zona cartonașului gri și zona firului se dau ca dreptunghiuri (x, y, w, h).
Detecția automată a cartonașului vine după ce avem poze reale (vezi docs/GHID_FOTOGRAFIERE.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.color import linear_to_srgb, oklab_to_srgb, srgb_to_cielab, srgb_to_linear, srgb_to_oklab, weighted_median

Rect = tuple[int, int, int, int]

# Gray Card 18% -> reflectanță liniară 0.18 (≈ sRGB 118/255).
GRAY_CARD_LINEAR = 0.18


def _crop(img: np.ndarray, rect: Rect) -> np.ndarray:
    x, y, w, h = rect
    crop = img[y : y + h, x : x + w]
    if crop.size == 0:
        raise ValueError(f"Dreptunghi invalid {rect} pentru imaginea {img.shape[:2]}")
    return crop


def gray_card_gains(img: np.ndarray, card_rect: Rect | np.ndarray) -> np.ndarray:
    """Câștigurile per canal (în liniar) care aduc cartonașul la gri neutru 18%.

    Corectează simultan balansul de alb ȘI expunerea, ca Master-ul și mostrele
    să fie pe aceeași scară de luminozitate. `card_rect` = dreptunghi (x, y, w, h)
    sau mască booleană (ex. din `src.graycard.detect_gray_card`).
    """
    if isinstance(card_rect, tuple):
        card = srgb_to_linear(_crop(img, card_rect)).reshape(-1, 3)
    else:
        card = srgb_to_linear(img[np.asarray(card_rect, dtype=bool)]).reshape(-1, 3)
        if len(card) == 0:
            raise ValueError("Masca cartonașului gri este goală.")
    # Ignorăm reflexiile și colțurile: păstrăm 10–90 percentile din luminozitate.
    lum = card.mean(axis=1)
    lo, hi = np.percentile(lum, [10, 90])
    sel = card[(lum >= lo) & (lum <= hi)]
    means = np.median(sel, axis=0)
    if np.any(means <= 1e-4):
        raise ValueError("Cartonașul gri e prea întunecat sau lipsește din zona indicată.")
    return GRAY_CARD_LINEAR / means


def apply_gains(img: np.ndarray, gains: np.ndarray) -> np.ndarray:
    return linear_to_srgb(srgb_to_linear(img) * gains[None, None, :]).astype(np.float32)


@dataclass
class SwatchColor:
    oklab: np.ndarray
    cielab: np.ndarray
    srgb: np.ndarray

    @property
    def hex(self) -> str:
        r, g, b = (np.clip(np.rint(self.srgb * 255), 0, 255)).astype(int)
        return f"#{r:02x}{g:02x}{b:02x}"


def extract_swatch_color(img: np.ndarray, region: Rect | np.ndarray) -> SwatchColor:
    """Culoarea țintă robustă a firului (mediană OKLab, fără umbre adânci și reflexii).

    `region` poate fi un dreptunghi (x, y, w, h) sau o mască float de aceeași mărime cu poza.
    """
    if isinstance(region, tuple):
        pixels = _crop(img, region).reshape(-1, 3)
        weights = np.ones(len(pixels))
    else:
        pixels = img.reshape(-1, 3)
        weights = np.asarray(region, dtype=np.float64).ravel()

    lab = srgb_to_oklab(pixels)
    sel = weights > 0
    lo, hi = np.percentile(lab[sel, 0], [10, 90])
    w = weights * ((lab[:, 0] >= lo) & (lab[:, 0] <= hi))
    target = np.array([weighted_median(lab[:, c], w) for c in range(3)])
    srgb = np.clip(oklab_to_srgb(target), 0, 1)
    return SwatchColor(oklab=target, cielab=srgb_to_cielab(srgb), srgb=srgb)
