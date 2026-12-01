"""Pasul 3: analiza mostrei și orchestratorul input/ -> output/ (fără model ONNX)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from src.color import delta_e00, linear_to_srgb, srgb_to_linear
from src.config import YarnType, load_pipeline_config
from src.graycard import detect_gray_card
from src.imageio_utils import read_rgb, write_image
from src.master import build_angle, init_article, save_template, white_balance_from_graycard
from src.pipeline import ERROR, NEEDS_GEMINI, OK, REVIEW, SKIPPED, find_swatches, parse_swatch_name, run_article
from src.swatch import analyze_swatch, extract_swatch_color
from src.synthetic import make_master

CAST = np.array([1.08, 1.0, 0.82], np.float32)
GREEN = (0.05, 0.22, 0.12)


def with_cast(img):
    return np.clip(linear_to_srgb(srgb_to_linear(img) * CAST), 0, 1).astype(np.float32)


def swatch_photo(card=True, albedo=GREEN):
    """Ghem colorat în stânga, Gray Card în dreapta. Întoarce (poza neutră, alpha ghem)."""
    m = make_master(600, has_label=False, base_albedo=albedo, seed=5)
    photo = np.full((800, 1200, 3), m.image[2, 2], np.float32)
    alpha = np.zeros((800, 1200), np.float32)
    photo[100:700, 40:640] = m.image
    alpha[100:700, 40:640] = m.wool_alpha
    if card:
        cv2.rectangle(photo, (760, 260), (1080, 520), (0.4614, 0.4614, 0.4614), -1)
    return photo, alpha


def fixed_segmenter(alpha):
    def seg(img):
        h, w = img.shape[:2]
        return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)

    return seg


def test_analyze_swatch_calibrates_color():
    neutral, alpha = swatch_photo()
    expected = extract_swatch_color(neutral, (alpha > 0.9).astype(np.float32))
    result = analyze_swatch(with_cast(neutral), fixed_segmenter(alpha))
    assert not result.warnings, result.warnings
    assert float(delta_e00(result.color.cielab, expected.cielab)) < 1.5
    # Cartonașul nu intră în zona măsurată.
    assert not result.yarn_mask[300:480, 800:1040].any()


def test_analyze_swatch_without_card_warns():
    photo, alpha = swatch_photo(card=False)
    result = analyze_swatch(photo, fixed_segmenter(alpha))
    assert result.gains is None and any("cartonașul" in w for w in result.warnings)


def test_analyze_swatch_without_yarn_fails():
    photo, alpha = swatch_photo()
    with pytest.raises(ValueError):
        analyze_swatch(photo, fixed_segmenter(np.zeros_like(alpha)))


@pytest.mark.parametrize("with_card", [False, True])
def test_smooth_gray_ball_is_not_a_gray_card(with_card):
    photo = np.full((800, 1200, 3), 0.93, np.float32)
    cv2.circle(photo, (330, 400), 260, (0.46, 0.46, 0.46), -1)  # ghem gri, fără textură
    if with_card:
        cv2.rectangle(photo, (760, 260), (1080, 520), (0.4614, 0.4614, 0.4614), -1)
    det = detect_gray_card(photo)
    if with_card:
        assert det is not None and np.nonzero(det.mask)[1].min() >= 760
    else:
        assert det is None


def test_swatch_names(tmp_path):
    assert parse_swatch_name("042_verde_smarald") == ("042", "verde_smarald")
    assert parse_swatch_name("A 7") == ("A-7", "")
    for name in ("042_a.jpg", "042_b.jpg", "050_c.jpg", "060.heic", "note.txt"):
        (tmp_path / name).write_bytes(b"x")
    swatches, errors = find_swatches(tmp_path)
    assert [s.code for s in swatches] == ["050"]
    assert len(errors) == 2  # codul duplicat + HEIC


@pytest.fixture()
def project(tmp_path):
    cfg = load_pipeline_config()
    cfg.canvas.size = 384
    art_dir = tmp_path / "masters" / "merino"
    art_dir.mkdir(parents=True)
    for name in ("frontal", "lateral"):
        cv2.imwrite(str(art_dir / f"{name}.jpg"), np.full((8, 8, 3), 200, np.uint8))
    init_article(art_dir, "Merino", YarnType.uni)
    for name, has_label in (("frontal", True), ("lateral", False)):
        m = make_master(480, has_label=has_label)
        tpl = build_angle(m.image, angle_id=name, has_label=has_label, segmenter=fixed_segmenter(m.wool_alpha), mask_mode="clean_edge", cfg=cfg)
        tpl.meta["graycard"] = {"used": True}
        save_template(tpl, art_dir / "template" / name, cfg)

    photo, alpha = swatch_photo()
    write_image(tmp_path / "input" / "merino" / "042_verde.jpg", photo)

    def run(**kw):
        return run_article(
            "merino", cfg, lambda: fixed_segmenter(alpha),
            masters_root=tmp_path / "masters", input_root=tmp_path / "input", output_root=tmp_path / "output", **kw,
        )

    return tmp_path, cfg, run


def test_run_exports_sku_files_and_skips_unchanged(project):
    root, cfg, run = project
    [result] = run()
    assert result.status == OK, result.messages
    out = root / "output" / "merino" / "042"
    expected = {f"merino-042-1buc-{a}" for a in ("frontal", "lateral")} | {f"merino-042-{n}buc" for n in (2, 3, 5, 10)}
    for stem in expected:
        for ext in cfg.canvas.export_formats:
            assert (out / f"{stem}.{ext}").is_file()
    assert read_rgb(out / "merino-042-10buc.webp").shape == (384, 384, 3)
    report = json.loads((out / "raport.json").read_text(encoding="utf-8"))
    assert report["status"] == OK and report["qc"]["frontal"]["label_changed_px"] == 0

    assert run()[0].status == SKIPPED
    assert run(force=True)[0].status == OK


def test_review_routing_moves_output_and_keeps_foreign_files(project):
    root, cfg, run = project
    run()
    ok_dir = root / "output" / "merino" / "042"
    (ok_dir / "notita.txt").write_text("a mea", encoding="utf-8")

    photo, _ = swatch_photo(card=False)  # mostră nouă, fără Gray Card
    write_image(root / "input" / "merino" / "042_verde.jpg", photo)
    [result] = run()
    assert result.status == REVIEW
    assert result.output_dir == root / "output" / "De_Verificat" / "merino" / "042"
    assert [p.name for p in ok_dir.iterdir()] == ["notita.txt"]


def test_gemini_yarn_is_only_flagged(project):
    root, _, run = project
    yaml_path = root / "masters" / "merino" / "article.yaml"
    yaml_path.write_text(yaml_path.read_text(encoding="utf-8") + "color_types:\n  '042': multicolor\n", encoding="utf-8")
    [result] = run()
    assert result.status == NEEDS_GEMINI
    assert not (root / "output").exists()


def test_missing_label_mask_blocks_article(project):
    root, _, run = project
    (root / "masters" / "merino" / "template" / "frontal" / "Mask_Eticheta.png").unlink()
    [result] = run()
    assert result.status == ERROR and "Mask_Eticheta" in result.messages[0]
    assert not (root / "output").exists()
