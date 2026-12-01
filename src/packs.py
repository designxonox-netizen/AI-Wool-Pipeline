"""Asamblarea deterministă a pachetelor `1, 2, 3, 5, 10 buc` pe fundal alb.

Numărul de gheme e garantat de cod (o poziție = un ghem). Ca pachetul să nu arate
a clone, ghemele alternează între unghiurile disponibile, iar cele FĂRĂ etichetă
pot fi oglindite / ușor rotite. Un ghem cu etichetă nu se oglindește niciodată
(textul ar apărea în oglindă) și stă mereu în față, la mijloc.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# Rânduri de jos în sus (piramidă / stivă ordonată, stil marketplace).
PACK_ROWS: dict[int, list[int]] = {
    1: [1],
    2: [2],
    3: [2, 1],
    5: [3, 2],
    10: [4, 3, 2, 1],
}

STEP_X = 0.93  # distanța orizontală dintre centre, în diametre de ghem
STEP_Y = 0.70  # urcarea pe rând (ghemele de sus stau în spate, sprijinite)


@dataclass
class Sprite:
    """Un ghem decupat (RGBA float, premultiplicat NU) dintr-o poză finală de 1 buc."""

    rgba: np.ndarray
    has_label: bool
    angle_id: str = ""

    @property
    def diameter(self) -> int:
        return int(max(self.rgba.shape[:2]))


@dataclass
class Placement:
    angle_id: str
    center_px: tuple[float, float]
    diameter_px: float
    mirrored: bool
    rotation_deg: float
    row: int


@dataclass
class PackResult:
    image: np.ndarray  # uint8 RGB
    count: int
    placements: list[Placement] = field(default_factory=list)


def make_sprite(final_u8: np.ndarray, wool_alpha: np.ndarray, label_mask: np.ndarray | None, has_label: bool, angle_id: str = "") -> Sprite:
    alpha = wool_alpha.astype(np.float32)
    if label_mask is not None:
        alpha = np.maximum(alpha, (label_mask > 0.5).astype(np.float32))
    ys, xs = np.nonzero(alpha > 0.01)
    if len(ys) == 0:
        raise ValueError("Mask_Lana este goală — nu pot decupa ghemul.")
    sy = slice(ys.min(), ys.max() + 1)
    sx = slice(xs.min(), xs.max() + 1)
    rgb = final_u8[sy, sx].astype(np.float32) / 255.0
    return Sprite(rgba=np.dstack([rgb, alpha[sy, sx]]), has_label=has_label, angle_id=angle_id)


def layout_positions(n: int) -> list[tuple[float, float, int]]:
    """Centrele ghemelor (x, y în diametre; y crește în jos) + indexul rândului."""
    if n not in PACK_ROWS:
        raise ValueError(f"Pachet nesuportat: {n} buc (disponibile: {sorted(PACK_ROWS)})")
    pts = []
    for r, count in enumerate(PACK_ROWS[n]):
        for i in range(count):
            pts.append(((i - (count - 1) / 2) * STEP_X, -r * STEP_Y, r))
    assert len(pts) == n
    return pts


def _transform_sprite(sprite: Sprite, diameter_px: float, mirror: bool, rotation: float) -> np.ndarray:
    rgba = sprite.rgba
    scale = diameter_px / sprite.diameter
    h, w = rgba.shape[:2]
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    premul = np.dstack([rgba[..., :3] * rgba[..., 3:], rgba[..., 3:]])
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    out = cv2.resize(premul, size, interpolation=interp)
    if mirror:
        out = out[:, ::-1]
    if abs(rotation) > 1e-3:
        side = int(np.ceil(np.hypot(*out.shape[:2]))) + 2
        pad_y, pad_x = (side - out.shape[0]) // 2, (side - out.shape[1]) // 2
        out = cv2.copyMakeBorder(out, pad_y, side - out.shape[0] - pad_y, pad_x, side - out.shape[1] - pad_x, cv2.BORDER_CONSTANT, value=0)
        m = cv2.getRotationMatrix2D((side / 2, side / 2), rotation, 1.0)
        out = cv2.warpAffine(out, m, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out, 0, 1)


def _paste_premul(canvas: np.ndarray, layer: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Întoarce alpha-ul plasat pe tot canvasul și compune stratul premultiplicat."""
    H, W = canvas.shape[:2]
    h, w = layer.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    full_alpha = np.zeros((H, W), dtype=np.float32)
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x0 + w, W), min(y0 + h, H)
    if cx1 <= cx0 or cy1 <= cy0:
        return full_alpha
    part = layer[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
    a = part[..., 3:]
    region = canvas[cy0:cy1, cx0:cx1]
    canvas[cy0:cy1, cx0:cx1] = part[..., :3] + (1 - a) * region
    full_alpha[cy0:cy1, cx0:cx1] = a[..., 0]
    return full_alpha


def assemble_pack(
    sprites: list[Sprite],
    n: int,
    canvas_size: int = 2048,
    margin: float = 0.08,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
    seed: int = 0,
    shadow_strength: float = 0.35,
    occlusion_strength: float = 0.30,
) -> PackResult:
    if not sprites:
        raise ValueError("Am nevoie de cel puțin un ghem decupat (sprite).")

    positions = layout_positions(n)
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    span_x = max(xs) - min(xs) + 1.0
    span_y = max(ys) - min(ys) + 1.0 + 0.10  # +umbra de sub rândul de jos
    usable = canvas_size * (1 - 2 * margin)
    diameter_px = min(usable / span_x, usable / span_y)

    origin_x = canvas_size / 2 - (max(xs) + min(xs)) / 2 * diameter_px
    origin_y = canvas_size / 2 - (max(ys) + min(ys)) / 2 * diameter_px - 0.05 * diameter_px

    bg = np.array(background_rgb, dtype=np.float32) / 255.0
    canvas = np.ones((canvas_size, canvas_size, 3), dtype=np.float32) * bg
    coverage = np.zeros((canvas_size, canvas_size), dtype=np.float32)

    rng = np.random.default_rng(seed * 1000 + n)
    labeled = [s for s in sprites if s.has_label]
    unlabeled = [s for s in sprites if not s.has_label] or sprites
    front_row = [i for i, p in enumerate(positions) if p[2] == 0]
    hero_index = front_row[len(front_row) // 2] if labeled else -1

    # Ordinea de desen: rândurile de sus (din spate) primele, apoi spre față.
    order = sorted(range(n), key=lambda i: (-positions[i][2], positions[i][0]))
    placements: list[Placement] = []

    for idx in order:
        x, y, row = positions[idx]
        if idx == hero_index:
            sprite = labeled[0]
        else:
            pool = sprites if len(sprites) > 1 else unlabeled
            sprite = pool[int(rng.integers(len(pool)))]
        mirror = (not sprite.has_label) and bool(rng.random() < 0.5)
        rotation = 0.0 if sprite.has_label else float(rng.uniform(-10, 10))
        jitter = rng.uniform(-0.015, 0.015, size=2) * diameter_px

        cx = origin_x + x * diameter_px + jitter[0]
        cy = origin_y + y * diameter_px + jitter[1]
        layer = _transform_sprite(sprite, diameter_px, mirror, rotation)

        if row == 0:
            # Umbră de contact pe „podea”, multiplicativă.
            shadow = np.zeros((canvas_size, canvas_size), dtype=np.float32)
            center = (int(round(cx)), int(round(cy + 0.47 * diameter_px)))
            axes = (int(0.40 * diameter_px), int(0.06 * diameter_px))
            cv2.ellipse(shadow, center, axes, 0, 0, 360, 1.0, -1)
            shadow = cv2.GaussianBlur(shadow, (0, 0), 0.05 * diameter_px)
            canvas *= 1 - shadow_strength * shadow[..., None]

        # Ocluzie ambientală: ghemul din față umbrește ghemele din spate (doar peste ele).
        placed_alpha = np.zeros_like(coverage)
        tmp = np.zeros_like(canvas)
        placed_alpha = _paste_premul(tmp, layer, cx, cy)
        ao = cv2.GaussianBlur(placed_alpha, (0, 0), 0.06 * diameter_px) * coverage
        canvas *= 1 - occlusion_strength * ao[..., None]

        _paste_premul(canvas, layer, cx, cy)
        coverage = np.maximum(coverage, placed_alpha)
        placements.append(Placement(sprite.angle_id, (cx, cy), diameter_px, mirror, rotation, row))

    out = np.clip(np.rint(canvas * 255), 0, 255).astype(np.uint8)
    return PackResult(image=out, count=len(placements), placements=placements)
