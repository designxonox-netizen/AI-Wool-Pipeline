"""Citire/scriere imagini compatibilă cu căi Windows care conțin diacritice.

`cv2.imread` / `cv2.imwrite` eșuează pe Windows la căi non-ASCII (ex. `verde_smarald_ă.jpg`),
de aceea folosim `np.fromfile` + `cv2.imdecode` și `cv2.imencode` + `tofile`.
Intern lucrăm cu RGB float32 în [0, 1]; măștile sunt float32 în [0, 1].
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_rgb(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Nu pot citi imaginea: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def read_mask(path: str | Path) -> np.ndarray:
    """Citește o mască (PNG gri sau canalul alpha al unui PNG RGBA) ca float în [0, 1]."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Nu pot citi masca: {path}")
    if img.ndim == 3:
        img = img[..., 3] if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return img.astype(np.float32) / scale


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(img) * 255.0), 0, 255).astype(np.uint8)


def write_image(path: str | Path, img: np.ndarray, quality: int = 95) -> Path:
    """Scrie RGB / RGBA / gri (float [0,1] sau uint8). Formatul vine din extensie."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = img if img.dtype == np.uint8 else to_uint8(img)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)

    ext = path.suffix.lower()
    params: list[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    ok, buf = cv2.imencode(ext, arr, params)
    if not ok:
        raise IOError(f"Nu pot codifica imaginea: {path}")
    buf.tofile(str(path))
    return path
