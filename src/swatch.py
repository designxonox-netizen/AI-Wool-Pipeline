"""Standardizarea pozei-mostră: balans de alb pe Gray Card 18% + culoarea țintă.

`analyze_swatch` face tot automat: găsește cartonașul, corectează poza, izolează ghemul
(cu segmentatorul BiRefNet) și extrage culoarea. Vezi docs/GHID_FOTOGRAFIERE.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.color import linear_to_srgb, oklab_to_srgb, srgb_to_cielab, srgb_to_linear, srgb_to_oklab, weighted_median
from src.graycard import detect_gray_card
from src.segment import Segmenter, keep_main_components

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


@dataclass
class SwatchAnalysis:
    color: SwatchColor
    image: np.ndarray  # poza (micșorată) după balansul de alb
    yarn_mask: np.ndarray  # bool: pixelii din care s-a măsurat culoarea
    gains: np.ndarray | None
    warnings: list[str] = field(default_factory=list)


def analyze_swatch(img: np.ndarray, segmenter: Segmenter, max_side: int = 1536) -> SwatchAnalysis:
    """Poză-mostră (ghem + Gray Card) -> culoarea țintă calibrată.

    Orice avertisment înseamnă că rezultatul trebuie verificat de un om.
    Ridică `ValueError` dacă ghemul nu poate fi găsit.
    """
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    warnings: list[str] = []

    card = detect_gray_card(img)
    gains = None
    scene = img
    card_zone = np.zeros(img.shape[:2], bool)
    if card is None:
        warnings.append("Nu găsesc cartonașul gri în mostră: culoarea NU e calibrată.")
    else:
        gains = gray_card_gains(img, card.mask)
        if gains.max() > 2.5 or gains.min() < 0.4:
            warnings.append(f"Corecție foarte mare (gains {np.round(gains, 2).tolist()}): verifică expunerea și lumina.")
        if np.mean(np.any(img[card.mask] > 0.99, axis=-1)) > 0.02:
            warnings.append("Cartonașul gri are zone arse.")
        card_zone = card.full_mask
        # Ascundem cartonașul înainte de segmentare, ca modelul să vadă doar ghemul.
        border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
        scene = img.copy()
        scene[card_zone] = np.median(border, axis=0)

    yarn = (segmenter(scene) > 0.9) & ~card_zone
    if yarn.any():
        yarn = keep_main_components(yarn, 0.2)
        eroded = cv2.erode(yarn.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if eroded.sum() > 0.5 * yarn.sum():
            yarn = eroded
    frac = float(yarn.mean())
    if frac < 0.02:
        raise ValueError("Nu găsesc ghemul în mostră (sau ocupă sub 2% din cadru).")
    if frac < 0.08:
        warnings.append(f"Ghemul e mic în cadru ({frac:.0%}): fă un close-up.")
    if np.mean(np.any(img[yarn] > 0.995, axis=-1)) > 0.05:
        warnings.append("Ghemul are zone arse (supraexpuse).")

    calibrated = apply_gains(img, gains) if gains is not None else img
    color = extract_swatch_color(calibrated, yarn.astype(np.float32))
    return SwatchAnalysis(color=color, image=calibrated, yarn_mask=yarn, gains=gains, warnings=warnings)
