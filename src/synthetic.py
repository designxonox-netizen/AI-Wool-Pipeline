"""Generator de Master-e sintetice (ghem + etichetă + umbră) pentru teste și demo.

Până când există poze reale, verificăm pe aceste imagini că modulele locale respectă
garanțiile: etichetă și fundal bit-exacte, ΔE00 < 2, număr corect de gheme.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.color import linear_to_srgb


@dataclass
class SyntheticMaster:
    image: np.ndarray  # float RGB [0,1]
    wool_alpha: np.ndarray  # float [0,1]
    label_mask: np.ndarray | None  # float [0,1] sau None
    has_label: bool


def make_master(
    size: int = 512,
    *,
    has_label: bool = True,
    soft_edge: bool = False,
    base_albedo: tuple[float, float, float] = (0.62, 0.58, 0.52),
    seed: int = 0,
    angle_deg: float = 25.0,
) -> SyntheticMaster:
    """Ghem crem pe fundal alb. `soft_edge=True` simulează mohair (margine pufoasă)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy, r = size * 0.5, size * 0.47, size * 0.33
    dx, dy = (xx - cx) / r, (yy - cy) / r
    d = np.sqrt(dx**2 + dy**2)

    if soft_edge:
        noise = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.2)
        fuzz = 0.10 * (noise - 0.5) * 4
        alpha = np.clip((1.10 + fuzz - d) / 0.14, 0, 1)
    else:
        alpha = np.clip((1.0 - d) * r + 0.5, 0, 1)

    # Umbrire Lambert (lumină stânga-sus) + ambient.
    dz = np.sqrt(np.clip(1 - dx**2 - dy**2, 0, 1))
    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    lambert = np.clip(dx * light[0] + dy * light[1] + dz * light[2], 0, 1)
    shading = 0.25 + 0.85 * lambert

    # Textură de fir: benzi răsucite + zgomot fin.
    t = np.deg2rad(angle_deg)
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    strands = 0.5 + 0.5 * np.sin(55 * u + 3 * np.sin(9 * v))
    grain = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 0.8)
    texture = 0.78 + 0.18 * strands + 0.08 * (grain - 0.5)

    albedo = np.array(base_albedo, dtype=np.float32)
    wool_lin = (shading * texture)[..., None] * albedo

    # Fundal alb (liniar ~0.92) cu umbră de contact sub ghem.
    bg_lin = np.full((size, size, 3), 0.92, dtype=np.float32)
    shadow = np.zeros((size, size), np.float32)
    cv2.ellipse(shadow, (int(cx), int(cy + r * 0.97)), (int(r * 0.85), int(r * 0.14)), 0, 0, 360, 1.0, -1)
    shadow = cv2.GaussianBlur(shadow, (0, 0), r * 0.08)
    bg_lin *= (1 - 0.55 * shadow)[..., None]

    img_lin = alpha[..., None] * wool_lin + (1 - alpha[..., None]) * bg_lin
    image = linear_to_srgb(img_lin).astype(np.float32)

    label_mask = None
    if has_label:
        w2, h2 = int(r * 0.95), int(r * 0.30)
        x0, y0 = int(cx - w2), int(cy - h2 + r * 0.05)
        x1, y1 = int(cx + w2), int(cy + h2 + r * 0.05)
        label_mask = np.zeros((size, size), np.float32)
        cv2.rectangle(label_mask, (x0, y0), (x1, y1), 1.0, -1)
        label_mask *= (alpha > 0.99).astype(np.float32)
        paper = np.array([0.97, 0.95, 0.90], np.float32) * (0.75 + 0.25 * shading[..., None])
        img_label = image.copy()
        img_label[label_mask > 0] = paper[label_mask > 0]
        u8 = np.clip(img_label * 255, 0, 255).astype(np.uint8)
        fs = size / 900
        cv2.putText(u8, "LANA MERINO", (x0 + int(w2 * 0.18), y0 + int(h2 * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.4, (30, 30, 30), max(1, int(fs * 3)), cv2.LINE_AA)
        cv2.putText(u8, "100g / 250m", (x0 + int(w2 * 0.45), y0 + int(h2 * 1.55)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.0, (160, 30, 30), max(1, int(fs * 2)), cv2.LINE_AA)
        image = u8.astype(np.float32) / 255.0
    else:
        image = np.round(image * 255) / 255.0

    return SyntheticMaster(image=image.astype(np.float32), wool_alpha=alpha.astype(np.float32), label_mask=label_mask, has_label=has_label)


def make_multicolor_swatch(size: int = 256, colors: list[tuple[float, float, float]] | None = None, seed: int = 0) -> np.ndarray:
    """Mostră multicoloră sintetică (benzi de culoare) pentru testul de paletă."""
    colors = colors or [(0.80, 0.15, 0.20), (0.15, 0.35, 0.75), (0.95, 0.80, 0.20)]
    yy, xx = np.mgrid[0:size, 0:size]
    band = ((xx + (0.4 * yy).astype(int)) // (size // 8)) % len(colors)
    img = np.array(colors, dtype=np.float32)[band]
    noise = np.random.default_rng(seed).normal(0, 0.02, img.shape).astype(np.float32)
    return np.clip(img + noise, 0, 1)
