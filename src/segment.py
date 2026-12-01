"""Masca ghemului (`Mask_Lana`) cu BiRefNet ONNX — local, fără torch/CUDA.

Rulează prin ONNX Runtime cu DirectML (orice placă DX12: RTX 4070 acasă, GTX 1060 la birou)
și trece automat pe CPU dacă DirectML lipsește sau dă eroare. Se rulează o singură dată per unghi.

Modelul lucrează la 1024 px; masca e apoi rafinată la rezoluția completă cu un *guided filter*
(marginile urmează pixelii reali ai firului), apoi:
  - `clean_edge`: margine curată (praguri moi), fără găuri, fără puncte izolate;
  - `soft_alpha`: alpha moale păstrat (mohair), doar curățat de puncte izolate.

Descărcare model:  python -m src.segment --download general
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Protocol

import cv2
import numpy as np

from src.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
_RELEASE = "https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/"

# Sursa oficială BiRefNet (release v1). Dimensiunile sunt aproximative, folosite doar la verificare.
BIREFNET_MODELS: dict[str, tuple[str, int]] = {
    "general": ("BiRefNet-general-epoch_244.onnx", 927),  # implicit: obiecte cu margini clare
    "matting": ("BiRefNet-matting-epoch_100.onnx", 927),  # alpha moale: mohair, fire pufoase
    "lite": ("BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx", 213),  # rezervă pe PC-uri slabe
}

MaskMode = Literal["clean_edge", "soft_alpha"]
Segmenter = Callable[[np.ndarray], np.ndarray]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _OrtSession(Protocol):  # pragma: no cover - doar pentru tipuri
    def get_inputs(self): ...
    def run(self, output_names, input_feed): ...


def model_path(name: str) -> Path:
    if name not in BIREFNET_MODELS:
        raise ValueError(f"Model necunoscut: {name} (disponibile: {', '.join(BIREFNET_MODELS)})")
    return MODELS_DIR / BIREFNET_MODELS[name][0]


def download_model(name: str, progress: bool = True) -> Path:
    """Descarcă modelul din release-ul oficial BiRefNet (dacă nu există deja)."""
    import httpx

    target = model_path(name)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = _RELEASE + target.name
    part = target.with_suffix(".onnx.part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done, last = 0, 0.0
        with part.open("wb") as fh:
            for chunk in resp.iter_bytes(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if progress and time.monotonic() - last > 1.0:
                    last = time.monotonic()
                    pct = f"{100 * done / total:.0f}%" if total else ""
                    print(f"\r  {target.name}: {done >> 20} MB {pct}", end="", file=sys.stderr, flush=True)
    if progress:
        print(file=sys.stderr)
    part.replace(target)
    return target


@dataclass
class OnnxSegmenter:
    """BiRefNet ONNX. Apelabil: `alpha = seg(img_rgb_float)`."""

    session: _OrtSession
    provider: str
    input_size: tuple[int, int] = (1024, 1024)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return predict_alpha(self.session, img, self.input_size)


def create_segmenter(name: str = "general", use_gpu: bool = True, auto_download: bool = True) -> OnnxSegmenter:
    """Creează sesiunea ONNX: DirectML dacă e disponibil, altfel CPU."""
    import onnxruntime as ort

    path = model_path(name)
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(f"Modelul lipsește: {path}. Rulează: python -m src.segment --download {name}")
        download_model(name)

    available = ort.get_available_providers()
    attempts: list[list[str]] = []
    if use_gpu and "DmlExecutionProvider" in available:
        attempts.append(["DmlExecutionProvider", "CPUExecutionProvider"])
    attempts.append(["CPUExecutionProvider"])

    last_exc: Exception | None = None
    for providers in attempts:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if providers[0] == "DmlExecutionProvider":
            # Cerințe DirectML: fără memory pattern, execuție secvențială.
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        except Exception as exc:  # pragma: no cover - depinde de driver
            last_exc = exc
            continue
        shape = sess.get_inputs()[0].shape
        size = (1024, 1024)
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            size = (int(shape[2]), int(shape[3]))
        return OnnxSegmenter(session=sess, provider=sess.get_providers()[0], input_size=size)
    raise RuntimeError(f"Nu pot încărca modelul {path}: {last_exc}")


def preprocess(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    small = cv2.resize(img.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    norm = (small - _MEAN) / _STD
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[None], dtype=np.float32)


def postprocess(raw: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    pred = np.asarray(raw, dtype=np.float32).reshape(raw.shape[-2:])
    if pred.min() < 0.0 or pred.max() > 1.0:  # logits -> probabilitate
        pred = 1.0 / (1.0 + np.exp(-pred))
    return cv2.resize(pred, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)


def predict_alpha(session: _OrtSession, img: np.ndarray, size: tuple[int, int] = (1024, 1024)) -> np.ndarray:
    inp = session.get_inputs()[0].name
    outs = session.run(None, {inp: preprocess(img, size)})
    # BiRefNet întoarce mai multe ieșiri; ultima este predicția finală la rezoluție completă.
    raw = outs[-1] if outs[-1].shape[-2:] == (size[0], size[1]) else outs[0]
    return postprocess(raw[0, 0] if raw.ndim == 4 else raw, img.shape[:2])


# --- Rafinare la rezoluție completă ---------------------------------------------------------


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.) cu ghid gri. Margini aliniate pe pixelii reali ai imaginii."""
    ksize = (2 * radius + 1, 2 * radius + 1)

    def box(x: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(x, -1, ksize, borderType=cv2.BORDER_REFLECT)

    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    mean_g, mean_p = box(g), box(p)
    var_g = box(g * g) - mean_g * mean_g
    cov_gp = box(g * p) - mean_g * mean_p
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    return box(a) * g + box(b)


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    """Umple golurile complet închise (ex. umbre adânci între fire detectate greșit ca fundal)."""
    u8 = binary.astype(np.uint8)
    h, w = u8.shape
    flood = np.pad(u8, 1, constant_values=0) * 255
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 128)
    holes = flood[1:-1, 1:-1] == 0
    return binary | holes


def keep_main_components(binary: np.ndarray, min_rel_area: float = 0.05) -> np.ndarray:
    """Păstrează componenta principală + componentele ≥ `min_rel_area` din ea (ex. capătul de fir)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if n <= 1:
        return binary.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= areas.max() * min_rel_area) + 1
    return np.isin(labels, keep)


def refine_alpha(img: np.ndarray, coarse: np.ndarray, mode: MaskMode = "clean_edge") -> np.ndarray:
    """Rafinează masca brută la rezoluția pozei și o curăță după modul firului."""
    h, w = coarse.shape
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    radius = max(2, int(round(min(h, w) / 512)))
    alpha = np.clip(guided_filter(gray, coarse, radius, 1e-4), 0.0, 1.0)

    core = keep_main_components(alpha > 0.5)
    if mode == "clean_edge":
        core = _fill_holes(core)
        # Prag moale în jurul lui 0.5: 1–2 px de antialiasing, fără halou.
        alpha = np.clip((alpha - 0.3) / 0.4, 0.0, 1.0)
        alpha = alpha * cv2.dilate(core.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        alpha[core & (alpha < 0.5)] = np.maximum(alpha[core & (alpha < 0.5)], 0.5)
        alpha[cv2.erode(core.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 1.0
    else:
        # Mohair: păstrăm puful (alpha moale), eliminăm doar praful departe de ghem.
        reach = max(9, int(round(min(h, w) * 0.02)) | 1)
        near = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach))) > 0
        alpha = alpha * near
        alpha[alpha < 0.02] = 0.0
        alpha[_fill_holes(core) & ~core] = 1.0
    return alpha.astype(np.float32)


def segment_wool(img: np.ndarray, segmenter: Segmenter, mode: MaskMode = "clean_edge") -> np.ndarray:
    """`Mask_Lana` finală (float [0,1]) la rezoluția imaginii."""
    return refine_alpha(img, segmenter(img), mode)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modele BiRefNet ONNX (masca ghemului)")
    parser.add_argument("--download", choices=sorted(BIREFNET_MODELS), help="descarcă modelul")
    parser.add_argument("--test", choices=sorted(BIREFNET_MODELS), help="încarcă modelul și rulează o inferență")
    args = parser.parse_args(argv)
    if args.download:
        print(download_model(args.download))
    if args.test:
        seg = create_segmenter(args.test)
        img = np.full((512, 512, 3), 0.95, np.float32)
        cv2.circle(img, (256, 256), 150, (0.6, 0.55, 0.5), -1)
        t0 = time.perf_counter()
        alpha = seg(img)
        print(f"provider={seg.provider} input={seg.input_size} timp={time.perf_counter() - t0:.2f}s "
              f"alpha_centru={alpha[256, 256]:.3f} alpha_colt={alpha[5, 5]:.3f}")
    if not (args.download or args.test):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
