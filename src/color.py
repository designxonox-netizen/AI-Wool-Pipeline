"""Conversii de culoare: sRGB <-> liniar <-> OKLab / CIELAB și ΔE00.

Toate imaginile sunt float32 RGB în [0, 1], cu forma (H, W, 3).
"""

from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)
_M2_INV = np.linalg.inv(_M2)
_M1_INV = np.linalg.inv(_M1)

# Luminanța relativă (Rec. 709 / sRGB) în spațiul liniar.
LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)


def linear_to_oklab(lin: np.ndarray) -> np.ndarray:
    lms = np.asarray(lin, dtype=np.float64) @ _M1.T
    return np.cbrt(lms) @ _M2.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    lms_ = np.asarray(lab, dtype=np.float64) @ _M2_INV.T
    return (lms_**3) @ _M1_INV.T


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    return linear_to_oklab(srgb_to_linear(rgb))


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    return linear_to_srgb(oklab_to_linear(lab))


def srgb_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """sRGB [0,1] -> CIELAB (D65). Acceptă și un singur pixel de forma (3,)."""
    arr = np.asarray(rgb, dtype=np.float64)
    flat = arr.reshape(-1, 1, 3)
    return rgb2lab(np.clip(flat, 0, 1)).reshape(arr.shape)


def delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    return deltaE_ciede2000(np.asarray(lab1, dtype=np.float64), np.asarray(lab2, dtype=np.float64))


def luminance(lin: np.ndarray) -> np.ndarray:
    """Luminanța relativă Y dintr-o imagine RGB liniară."""
    return np.asarray(lin, dtype=np.float64) @ LUMA_WEIGHTS


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Mediana ponderată (robustă la umbre și reflexii)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    weights = np.asarray(weights, dtype=np.float64).ravel()
    keep = weights > 0
    if not np.any(keep):
        raise ValueError("Masca este goală: nu există pixeli pentru statistică.")
    values, weights = values[keep], weights[keep]
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    return float(values[order][min(idx, len(values) - 1)])


def robust_color_oklab(rgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Culoarea reprezentativă (mediană ponderată per canal, în OKLab) a unei zone."""
    lab = srgb_to_oklab(rgb)
    return np.array([weighted_median(lab[..., c], weights) for c in range(3)])


def robust_color_cielab(rgb: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Culoarea reprezentativă a unei zone, în CIELAB (pentru ΔE00)."""
    return srgb_to_cielab(oklab_to_srgb(robust_color_oklab(rgb, weights)))
