"""Hard Composite Guard: fundalul și eticheta vin MEREU din Master, bit cu bit.

Modelul de imagine la marginea ghemului (mohair, fire pufoase):
    I = a * F + (1 - a) * B
unde `a` = Mask_Lana (alpha moale), `F` = culoarea firului, `B` = fundalul din spate.

Când schimbăm firul (F -> F'), rezultatul corect este:
    I' = a * F' + (1 - a) * B  =  I + a * (F' - F)
Formula a doua garantează că acolo unde a == 0 rezultatul este exact Master-ul,
iar la margini nu rămâne halou de culoarea veche (decontaminare).
"""

from __future__ import annotations

import cv2
import numpy as np

_EPS = 1e-6


def estimate_background(master: np.ndarray, wool_alpha: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    """Estimează fundalul B din spatele marginilor ghemului prin convoluție normalizată.

    Propagă pixelii de fundal (a ≈ 0) spre interior; e suficient pentru zona de margine,
    singura unde B contează (în interior a = 1).
    """
    weight = np.clip(1.0 - wool_alpha, 0.0, 1.0).astype(np.float32) ** 4
    num = cv2.GaussianBlur(master * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)[..., None]
    bg = num / np.maximum(den, _EPS)
    # Unde nu ajunge niciun pixel de fundal (centrul unor obiecte mari), folosim media fundalului.
    if np.any(weight > 0.5):
        mean_bg = master[weight > 0.5].mean(axis=0)
    else:
        mean_bg = np.ones(3, dtype=np.float32)
    far = den < 1e-3
    bg[far[..., 0]] = mean_bg
    return bg.astype(np.float32)


def decontaminate(master: np.ndarray, wool_alpha: np.ndarray, background: np.ndarray, min_alpha: float = 0.05) -> np.ndarray:
    """Recuperează culoarea firului F din pixelii amestecați cu fundalul."""
    a = wool_alpha[..., None].astype(np.float32)
    safe_a = np.maximum(a, min_alpha)
    fg = (master - (1.0 - a) * background) / safe_a
    fg = np.where(a < min_alpha, master, fg)
    return np.clip(fg, 0.0, 1.0).astype(np.float32)


def label_guard_alpha(label_mask: np.ndarray | None, shape: tuple[int, int], feather_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Întoarce (alpha_etichetă cu feather spre exterior, mască binară strictă).

    Interiorul etichetei rămâne exact 1.0, feather-ul se aplică doar spre exterior,
    deci textul și marginile etichetei nu sunt niciodată amestecate cu firul recolorat.
    """
    if label_mask is None:
        empty = np.zeros(shape, dtype=np.float32)
        return empty, empty.astype(bool)
    strict = label_mask > 0.5
    if feather_px <= 0:
        return strict.astype(np.float32), strict
    blurred = cv2.GaussianBlur(strict.astype(np.float32), (0, 0), feather_px)
    alpha = np.maximum(strict.astype(np.float32), np.clip(blurred * 2.0, 0.0, 1.0))
    return alpha, strict


def hard_composite(
    master: np.ndarray,
    new_foreground: np.ndarray,
    wool_alpha: np.ndarray,
    label_mask: np.ndarray | None = None,
    feather_px: float = 1.5,
    original_foreground: np.ndarray | None = None,
) -> np.ndarray:
    """Compune poza finală (uint8 RGB) cu garanția pixel-lock pentru fundal și etichetă.

    master              — poza Master (float RGB [0,1]).
    new_foreground      — culoarea nouă a firului F' (recolorare locală sau rezultat AI aliniat).
    wool_alpha          — Mask_Lana (float [0,1], moale la mohair).
    label_mask          — Mask_Eticheta (None pentru unghiurile cu has_label: false).
    original_foreground — F decontaminat (dacă lipsește, se calculează aici).
    """
    if original_foreground is None:
        bg = estimate_background(master, wool_alpha)
        original_foreground = decontaminate(master, wool_alpha, bg)

    a = wool_alpha[..., None].astype(np.float32)
    result = master + a * (new_foreground - original_foreground)

    label_alpha, label_strict = label_guard_alpha(label_mask, master.shape[:2], feather_px)
    la = label_alpha[..., None]
    result = la * master + (1.0 - la) * result

    master_u8 = np.clip(np.rint(master * 255.0), 0, 255).astype(np.uint8)
    out = np.clip(np.rint(result * 255.0), 0, 255).astype(np.uint8)

    # Garanția finală, bit-exactă: fundalul pur și interiorul etichetei = Master.
    locked = label_strict | (wool_alpha <= 0.0)
    out[locked] = master_u8[locked]
    return out
