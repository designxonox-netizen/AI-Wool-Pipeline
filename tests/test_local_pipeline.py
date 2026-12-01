"""Teste pe Master-e sintetice pentru garanțiile pipeline-ului local."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.align import align_to_master
from src.color import oklab_to_srgb, srgb_to_cielab, srgb_to_oklab
from src.composite import decontaminate, estimate_background, hard_composite
from src.packs import PACK_ROWS, assemble_pack, layout_positions, make_sprite
from src.qc import palette, run_qc
from src.recolor import hex_to_oklab, recolor_local
from src.swatch import apply_gains, extract_swatch_color, gray_card_gains
from src.synthetic import make_master, make_multicolor_swatch

TARGETS = ["#1f6b4a", "#b0122b", "#202020", "#f4f1ea", "#e9a3c9", "#2a3f8f"]


def to_u8(img):
    return np.clip(np.rint(img * 255), 0, 255).astype(np.uint8)


def test_oklab_roundtrip():
    rgb = np.random.default_rng(0).random((64, 3))
    assert np.allclose(oklab_to_srgb(srgb_to_oklab(rgb)), rgb, atol=1e-6)


@pytest.mark.parametrize("hex_color", TARGETS)
def test_recolor_uni_hits_target_and_locks_label(hex_color):
    m = make_master(384, has_label=True)
    target = hex_to_oklab(hex_color)
    final = recolor_local(m.image, m.wool_alpha, m.label_mask, target)
    report = run_qc(
        to_u8(m.image),
        final,
        m.wool_alpha,
        m.label_mask,
        target_cielab=srgb_to_cielab(oklab_to_srgb(target)),
        max_delta_e=2.0,
    )
    assert report.metrics["background_changed_px"] == 0
    assert report.metrics["label_changed_px"] == 0
    assert report.metrics["label_ssim"] == pytest.approx(1.0)
    assert report.passed, report.failures


def test_unlabeled_angle_and_mohair_edges():
    m = make_master(384, has_label=False, soft_edge=True)
    target = hex_to_oklab("#202020")
    final = recolor_local(m.image, m.wool_alpha, None, target)
    report = run_qc(to_u8(m.image), final, m.wool_alpha, None, target_cielab=srgb_to_cielab(oklab_to_srgb(target)))
    assert report.passed, report.failures

    # Fără halou: pe inelul moale, culoarea nu trebuie să rămână crem-deschisă.
    ring = (m.wool_alpha > 0.3) & (m.wool_alpha < 0.7)
    expected = m.wool_alpha[ring, None] * 0.13 + (1 - m.wool_alpha[ring, None]) * 0.96
    got = final[ring].astype(np.float32) / 255.0
    assert np.abs(got.mean() - expected.mean()) < 0.12


def test_decontamination_identity():
    m = make_master(256, has_label=False, soft_edge=True)
    bg = estimate_background(m.image, m.wool_alpha)
    fg = decontaminate(m.image, m.wool_alpha, bg)
    same = hard_composite(m.image, fg, m.wool_alpha, None, original_foreground=fg)
    assert np.abs(same.astype(int) - to_u8(m.image).astype(int)).max() <= 1


@pytest.mark.parametrize("n", sorted(PACK_ROWS))
def test_pack_count_and_label_never_mirrored(n):
    labeled = make_master(256, has_label=True)
    side = make_master(256, has_label=False, angle_deg=-40, seed=3)
    sprites = [
        make_sprite(to_u8(labeled.image), labeled.wool_alpha, labeled.label_mask, True, "frontal"),
        make_sprite(to_u8(side.image), side.wool_alpha, None, False, "lateral"),
    ]
    pack = assemble_pack(sprites, n, canvas_size=768)
    assert pack.count == n == len(layout_positions(n))
    assert pack.image.shape == (768, 768, 3)
    for p in pack.placements:
        if p.angle_id == "frontal":
            assert not p.mirrored and p.rotation_deg == 0.0
    assert any(p.angle_id == "frontal" for p in pack.placements)
    # Colțurile rămân alb curat.
    assert pack.image[:10, :10].min() >= 250


def test_pack_is_deterministic():
    m = make_master(256, has_label=False)
    sprites = [make_sprite(to_u8(m.image), m.wool_alpha, None, False, "a")]
    a = assemble_pack(sprites, 5, canvas_size=512, seed=7).image
    b = assemble_pack(sprites, 5, canvas_size=512, seed=7).image
    assert np.array_equal(a, b)


def test_gray_card_white_balance():
    rng = np.random.default_rng(1)
    img = np.full((200, 300, 3), 0.5, np.float32)
    card_rect = (20, 20, 80, 80)
    img[20:100, 20:100] = 0.46 + rng.normal(0, 0.005, (80, 80, 3))  # gri neutru
    img[120:180, 150:280] = oklab_to_srgb(hex_to_oklab("#3a7bd5"))  # fir albastru
    cast = img * np.array([1.10, 1.0, 0.85], np.float32)  # dominantă caldă
    gains = gray_card_gains(cast, card_rect)
    fixed = apply_gains(cast, gains)
    card = fixed[20:100, 20:100].reshape(-1, 3).mean(axis=0)
    assert np.ptp(card) < 0.01
    sw = extract_swatch_color(fixed, (150, 120, 130, 60))
    a_b = sw.oklab[1:]
    expected = hex_to_oklab("#3a7bd5")[1:]
    # Nuanța (direcția a/b) e recuperată după eliminarea dominantei.
    cos = np.dot(a_b, expected) / (np.linalg.norm(a_b) * np.linalg.norm(expected))
    assert cos > 0.99


def test_palette_distance_detects_wrong_colors():
    sw = make_multicolor_swatch()
    ref = palette(sw, np.ones(sw.shape[:2]), k=3)
    same = make_multicolor_swatch(seed=5)
    wrong = make_multicolor_swatch(colors=[(0.2, 0.7, 0.3), (0.15, 0.35, 0.75), (0.95, 0.80, 0.20)])
    from src.qc import palette_distance

    assert palette_distance(palette(same, np.ones(same.shape[:2]), k=3), ref) < 3
    assert palette_distance(palette(wrong, np.ones(wrong.shape[:2]), k=3), ref) > 10


def test_align_recovers_shift():
    m = make_master(384, has_label=True)
    shift = np.float32([[1, 0, 6.0], [0, 1, -4.0]])
    moved = cv2.warpAffine(m.image, shift, (384, 384), borderMode=cv2.BORDER_REPLICATE)
    res = align_to_master(moved, m.image, m.wool_alpha)
    err = np.abs(res.image - m.image)[m.wool_alpha > 0.99].mean()
    assert err < 0.02
