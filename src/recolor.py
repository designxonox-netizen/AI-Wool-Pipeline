"""Recolorare locală, fără AI, pentru firele `uni` și `chenille` (cost $0).

Principiu fizic: pixel = albedo (culoarea firului) × umbrire (lumină, volum, torsiune).
Din Master păstrăm DOAR umbrirea (luminanța), din mostra calibrată luăm albedoul:
    F'_liniar = culoare_țintă_liniară × (Y_master / Y_referință)
Geometria, textura și umbrele rămân identice cu Master-ul; nuanța vine din mostră.
La final, o calibrare în OKLab aduce mediana zonei de fir la ΔE00 < 2 față de țintă.
"""

from __future__ import annotations

import numpy as np

from src.color import (
    linear_to_srgb,
    luminance,
    oklab_to_linear,
    oklab_to_srgb,
    robust_color_oklab,
    srgb_to_linear,
    srgb_to_oklab,
    weighted_median,
)
from src.composite import decontaminate, estimate_background, hard_composite


def stats_weights(wool_alpha: np.ndarray, label_mask: np.ndarray | None) -> np.ndarray:
    """Ponderile pentru statistici: doar firul plin, fără etichetă și fără margini moi."""
    w = np.clip((wool_alpha - 0.5) * 2.0, 0.0, 1.0)
    if label_mask is not None:
        w = w * (label_mask <= 0.5)
    return w.astype(np.float32)


def _soft_shoulder(lin: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Comprimă luminile puternice în loc să le taie (păstrează nuanța, evită zone plate)."""
    peak = lin.max(axis=-1, keepdims=True)
    over = peak > knee
    compressed = knee + (1.0 - knee) * np.tanh((peak - knee) / (1.0 - knee))
    scale = np.where(over, compressed / np.maximum(peak, 1e-9), 1.0)
    return lin * scale


def shading_transfer(foreground: np.ndarray, weights: np.ndarray, target_oklab: np.ndarray) -> np.ndarray:
    """Aplică albedoul țintă peste umbrirea Master-ului (în spațiul liniar)."""
    lin = srgb_to_linear(foreground)
    y = luminance(lin)
    y_ref = max(weighted_median(y, weights), 1e-4)
    shading = y / y_ref
    target_lin = np.clip(oklab_to_linear(np.asarray(target_oklab, dtype=np.float64)), 0.0, None)
    out_lin = _soft_shoulder(shading[..., None] * target_lin[None, None, :])
    return linear_to_srgb(out_lin).astype(np.float32)


def calibrate_oklab(
    image: np.ndarray,
    weights: np.ndarray,
    target_oklab: np.ndarray,
    strength: float = 1.0,
    iterations: int = 3,
) -> np.ndarray:
    """Mută mediana zonei ponderate spre ținta OKLab, păstrând textura (offset global).

    `strength` = `oklab_calibration_strength` din profilul firului
    (1.0 la uni/mohair/chenille; 0.25 la melanj/lurex; 0.0 la multicolor/degrade).
    """
    if strength <= 0:
        return image
    lab = srgb_to_oklab(image)
    target = np.asarray(target_oklab, dtype=np.float64)
    for _ in range(iterations):
        current = robust_color_oklab(oklab_to_srgb(lab), weights)
        lab = lab + strength * (target - current)
    return oklab_to_srgb(lab).astype(np.float32)


def restore_detail(
    result: np.ndarray, reference: np.ndarray, weights: np.ndarray, strength: float, sigma: float
) -> np.ndarray:
    """Readuce textura fină a Master-ului în spațiul perceptual (OKLab L).

    Modelul albedo × umbrire păstrează contrastul fin doar proporțional: pe o culoare închisă
    firele aproape dispar, deși pe ghemul real se văd (luciul fibrei nu se închide la culoare
    odată cu vopseaua). Adăugăm diferența dintre detaliul perceptual al Master-ului și cel
    al rezultatului: `strength` 0 = fizica pură, 1 = aceeași textură vizibilă ca pe Master.
    """
    if strength <= 0:
        return result
    import cv2

    lab_r = srgb_to_oklab(result)
    l_ref = srgb_to_oklab(reference)[..., 0].astype(np.float32)
    l_res = lab_r[..., 0].astype(np.float32)
    hp_ref = l_ref - cv2.GaussianBlur(l_ref, (0, 0), sigma)
    hp_res = l_res - cv2.GaussianBlur(l_res, (0, 0), sigma)
    w = np.clip(weights, 0.0, 1.0)
    lab_r[..., 0] = l_res + strength * w * (hp_ref - hp_res)
    return np.clip(oklab_to_srgb(lab_r), 0.0, 1.0).astype(np.float32)


def recolor_local(
    master: np.ndarray,
    wool_alpha: np.ndarray,
    label_mask: np.ndarray | None,
    target_oklab: np.ndarray,
    calibration_strength: float = 1.0,
    feather_px: float = 1.5,
    detail_strength: float = 0.0,
) -> np.ndarray:
    """Pipeline complet pentru un unghi: decontaminare -> transfer -> calibrare -> Guard.

    Întoarce poza finală uint8 RGB, cu fundalul și eticheta identice cu Master-ul.
    """
    background = estimate_background(master, wool_alpha)
    fg = decontaminate(master, wool_alpha, background)
    weights = stats_weights(wool_alpha, label_mask)

    new_fg = shading_transfer(fg, weights, target_oklab)
    if detail_strength > 0:
        diameter = float(np.sqrt((wool_alpha > 0.5).sum() * 4 / np.pi))
        detail_w = np.clip(wool_alpha * 2.0 - 1.0, 0.0, 1.0)  # nu pe marginile moi
        new_fg = restore_detail(new_fg, fg, detail_w, detail_strength, max(2.0, diameter * 0.01))
    new_fg = calibrate_oklab(new_fg, weights, target_oklab, calibration_strength)

    return hard_composite(
        master,
        new_fg,
        wool_alpha,
        label_mask,
        feather_px=feather_px,
        original_foreground=fg,
    )


def hex_to_oklab(hex_color: str) -> np.ndarray:
    """Utilitar: '#1f6b4a' -> OKLab (pentru teste și ținte introduse manual)."""
    h = hex_color.lstrip("#")
    rgb = np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64) / 255.0
    return srgb_to_oklab(rgb)
