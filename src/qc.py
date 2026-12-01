"""Controlul automat al calității — metricile locale (fără AI).

- etichetă: SSIM față de Master + verificare bit-exactă;
- fundal: pixelii din afara firului trebuie să fie identici cu Master-ul;
- culoare `uni`/`mohair`/`chenille`: ΔE00 între mediana firului și țintă;
- `multicolor`/`degrade`: distanță între palete (k-means în CIELAB + potrivire optimă).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity

from src.color import delta_e00, robust_color_cielab, srgb_to_cielab


@dataclass
class QCReport:
    passed: bool
    metrics: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)


def _bbox(mask: np.ndarray, pad: int = 4) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
    return slice(y0, y1), slice(x0, x1)


def label_ssim(master_u8: np.ndarray, final_u8: np.ndarray, label_mask: np.ndarray) -> float:
    strict = label_mask > 0.5
    if not np.any(strict):
        return 1.0
    sy, sx = _bbox(strict, pad=0)
    # În afara etichetei (colțurile dreptunghiului) punem Master-ul, ca să măsurăm doar eticheta.
    only_label = np.where(strict[..., None], final_u8, master_u8)
    a = cv2.cvtColor(master_u8[sy, sx], cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(only_label[sy, sx], cv2.COLOR_RGB2GRAY)
    win = min(7, *(s - (1 - s % 2) for s in a.shape))
    if win < 3:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(structural_similarity(a, b, win_size=win, data_range=255))


def palette(rgb: np.ndarray, weights: np.ndarray, k: int = 5, max_samples: int = 40000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Paleta dominantă: (centre CIELAB [k,3], ponderi [k])."""
    sel = weights.ravel() > 0.5
    pixels = rgb.reshape(-1, 3)[sel]
    if len(pixels) == 0:
        raise ValueError("Masca pentru paletă este goală.")
    rng = np.random.default_rng(seed)
    if len(pixels) > max_samples:
        pixels = pixels[rng.choice(len(pixels), max_samples, replace=False)]
    lab = srgb_to_cielab(pixels).astype(np.float32)
    k = min(k, len(lab))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k).astype(np.float64)
    return centers.astype(np.float64), counts / counts.sum()


def palette_distance(pal_a: tuple[np.ndarray, np.ndarray], pal_b: tuple[np.ndarray, np.ndarray]) -> float:
    """Distanța medie ΔE00 între două palete, cu potrivire optimă (Hungarian) ponderată.

    Penalizează și diferențele de proporție (ex. prea puțin roșu într-un multicolor).
    """
    ca, wa = pal_a
    cb, wb = pal_b
    cost = np.array([[delta_e00(x, y) for y in cb] for x in ca])
    rows, cols = linear_sum_assignment(cost)
    w = np.minimum(wa[rows], wb[cols])
    color_term = float((cost[rows, cols] * w).sum() / max(w.sum(), 1e-9))
    proportion_term = float(np.abs(wa[rows] - wb[cols]).sum()) * 10.0
    return color_term + proportion_term


def run_qc(
    master_u8: np.ndarray,
    final_u8: np.ndarray,
    wool_alpha: np.ndarray,
    label_mask: np.ndarray | None,
    *,
    target_cielab: np.ndarray | None = None,
    max_delta_e: float = 2.0,
    target_palette: tuple[np.ndarray, np.ndarray] | None = None,
    max_palette_distance: float = 8.0,
    ssim_min: float = 0.995,
) -> QCReport:
    report = QCReport(passed=True)

    background = wool_alpha <= 0.0
    bg_changed = int(np.any(master_u8[background] != final_u8[background], axis=-1).sum())
    report.metrics["background_changed_px"] = bg_changed
    if bg_changed:
        report.failures.append(f"Fundalul diferă de Master în {bg_changed} pixeli")

    if label_mask is not None and np.any(label_mask > 0.5):
        strict = label_mask > 0.5
        label_changed = int(np.any(master_u8[strict] != final_u8[strict], axis=-1).sum())
        ssim = label_ssim(master_u8, final_u8, label_mask)
        report.metrics["label_changed_px"] = label_changed
        report.metrics["label_ssim"] = ssim
        if label_changed or ssim < ssim_min:
            report.failures.append(f"Eticheta alterată (SSIM {ssim:.4f}, {label_changed} px)")

    weights = np.clip((wool_alpha - 0.5) * 2.0, 0, 1)
    if label_mask is not None:
        weights = weights * (label_mask <= 0.5)
    final = final_u8.astype(np.float32) / 255.0

    if target_cielab is not None:
        measured = robust_color_cielab(final, weights)
        de = float(delta_e00(measured, target_cielab))
        report.metrics["delta_e00"] = de
        if de > max_delta_e:
            report.failures.append(f"ΔE00 = {de:.2f} > {max_delta_e}")

    if target_palette is not None:
        dist = palette_distance(palette(final, weights), target_palette)
        report.metrics["palette_distance"] = dist
        if dist > max_palette_distance:
            report.failures.append(f"Paleta diferă: {dist:.2f} > {max_palette_distance}")

    report.passed = not report.failures
    return report
