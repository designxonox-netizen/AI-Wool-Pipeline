"""Detecția automată a cartonașului gri 18% (cadrul `_graycard` al Master-ului și mostrele).

Cartonașul e o zonă:
  - uniformă (variație locală foarte mică, spre deosebire de fir, care are textură);
  - dreptunghiulară (chiar și în perspectivă: aria ≈ aria dreptunghiului minim);
  - neutră și mai întunecată decât fundalul alb (18% vs. ~85% reflectanță);
  - care, de regulă, nu atinge marginea cadrului (fundalul o atinge).
Întoarce o mască booleană erodată (fără margini și colțuri), gata pentru `gray_card_gains`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.color import luminance, srgb_to_linear, srgb_to_oklab


@dataclass
class GrayCardDetection:
    mask: np.ndarray  # bool, la rezoluția imaginii: miezul cartonașului (pentru măsurat)
    score: float
    rectangularity: float
    chroma: float
    area_frac: float
    full_mask: np.ndarray | None = None  # bool: tot cartonașul (pentru a-l exclude din alte analize)


def _local_rel_std(lum: np.ndarray, k: int) -> np.ndarray:
    mean = cv2.blur(lum, (k, k))
    sq = cv2.blur(lum * lum, (k, k))
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    return std / np.maximum(mean, 1e-3)


def detect_gray_card(img: np.ndarray, max_side: int = 800, min_area_frac: float = 0.004) -> GrayCardDetection | None:
    """Găsește cartonașul gri. `None` dacă nu există un candidat convingător."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img.astype(np.float32), (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]

    lin = srgb_to_linear(small)
    lum = luminance(lin).astype(np.float32)
    k = max(5, int(round(min(sh, sw) * 0.015)) | 1)
    uniform = (_local_rel_std(lum, k) < 0.035).astype(np.uint8)
    uniform = cv2.morphologyEx(uniform, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    lab = srgb_to_oklab(small)
    chroma_map = np.hypot(lab[..., 1], lab[..., 2])
    bright_ref = float(np.percentile(lum, 98))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(uniform, connectivity=4)
    best: GrayCardDetection | None = None
    best_label = -1
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        area_frac = area / (sh * sw)
        if area_frac < min_area_frac or area_frac > 0.6:
            continue
        comp = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rect_area = max(rw * rh, 1.0)
        rectangularity = float(cv2.contourArea(cnt) / rect_area)
        if rectangularity < 0.85:  # un disc/elipsă (ghem neted) are π/4 ≈ 0.79
            continue
        sel = comp.astype(bool)
        mean_lum = float(np.median(lum[sel]))
        rel = mean_lum / max(bright_ref, 1e-3)
        if rel > 0.75 or rel < 0.04:  # fundalul alb, respectiv umbre / negru
            continue
        chroma = float(np.median(chroma_map[sel]))
        touches = x == 0 or y == 0 or x + cw >= sw or y + ch >= sh
        score = rectangularity * np.sqrt(area_frac) * np.exp(-chroma / 0.03) * (0.4 if touches else 1.0)
        if best is None or score > best.score:
            best = GrayCardDetection(mask=sel, score=float(score), rectangularity=rectangularity, chroma=chroma, area_frac=float(area_frac))
            best_label = i

    if best is None or best_label < 0:
        return None
    # Erodăm ~10% din latura mică: fără margini, colțuri sau reflexii de la tăietură.
    comp = best.mask.astype(np.uint8)
    side = max(3, int(np.sqrt(comp.sum()) * 0.10) | 1)
    core = cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)))
    if core.sum() < 50:
        core = comp
    best.mask = cv2.resize(core, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    # Harta de uniformitate se oprește la ~k/2 de margini: dilatăm la loc ca să acoperim tot cartonașul.
    grown = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    best.full_mask = cv2.resize(grown, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return best
