"""Pasul 2b: Gray Card, masca etichetei, editorul și Master Template-ul (fără model ONNX)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.color import srgb_to_linear
from src.config import YarnType, load_pipeline_config
from src.graycard import detect_gray_card
from src.label_mask import detect_label, finalize_label_mask
from src.mask_editor import EditorState
from src.master import build_angle, frame_square, init_article, load_article, load_template, save_template, white_balance_from_graycard
from src.qc import run_qc
from src.recolor import hex_to_oklab, recolor_local
from src.segment import guided_filter, predict_alpha, refine_alpha
from src.synthetic import make_master

CAST = np.array([1.08, 1.0, 0.82], np.float32)  # dominantă caldă (bec), în liniar


def iou(a, b):
    a, b = a > 0.5, b > 0.5
    return (a & b).sum() / max((a | b).sum(), 1)


def with_cast(img):
    from src.color import linear_to_srgb

    return np.clip(linear_to_srgb(srgb_to_linear(img) * CAST), 0, 1).astype(np.float32)


def place_in_photo(m, photo_hw=(900, 1200), offset=(120, 400)):
    """Pune Master-ul sintetic într-o „fotografie” mai mare, pe fundal alb."""
    h, w = photo_hw
    s = m.image.shape[0]
    photo = np.full((h, w, 3), m.image[2, 2], np.float32)
    alpha = np.zeros((h, w), np.float32)
    y, x = offset
    photo[y : y + s, x : x + s] = m.image
    alpha[y : y + s, x : x + s] = m.wool_alpha
    return photo, alpha


def fake_segmenter(true_alpha):
    """Imită BiRefNet: predicție la 1024 px, deci margini mai moi decât poza."""

    def seg(img):
        h, w = img.shape[:2]
        small = cv2.resize(true_alpha, (256, 256), interpolation=cv2.INTER_AREA)
        return np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)

    return seg


# --- Gray Card -------------------------------------------------------------------------------


def make_graycard_frame(cast=True, swatch=False):
    rng = np.random.default_rng(0)
    img = np.full((900, 1200, 3), 0.92, np.float32)
    card = np.full(3, 0.46, np.float32)  # ≈ 18% liniar
    cv2.rectangle(img, (480, 300), (800, 560), card.tolist(), -1)
    if swatch:  # ghem colorat lângă cartonaș, ca în pozele-mostră
        cv2.circle(img, (250, 450), 170, (0.15, 0.45, 0.25), -1)
    img = img + rng.normal(0, 0.004, img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)
    return with_cast(img) if cast else img


@pytest.mark.parametrize("swatch", [False, True])
def test_detect_gray_card_and_white_balance(swatch):
    img = make_graycard_frame(cast=True, swatch=swatch)
    det = detect_gray_card(img)
    assert det is not None
    ys, xs = np.nonzero(det.mask)
    assert 480 <= xs.min() and xs.max() <= 800 and 300 <= ys.min() and ys.max() <= 560
    gains, _ = white_balance_from_graycard(img)
    # Câștigurile anulează dominanta: raporturile se inversează.
    ratio = gains / gains[1]
    assert np.allclose(ratio, 1.0 / (CAST / CAST[1]), rtol=0.03)


def test_no_gray_card_returns_none():
    img = np.full((600, 800, 3), 0.92, np.float32)
    cv2.circle(img, (400, 300), 200, (0.6, 0.3, 0.2), -1)
    yy, xx = np.mgrid[0:600, 0:800]
    img[..., 0] += 0.05 * np.sin(xx / 3.0) * ((xx - 400) ** 2 + (yy - 300) ** 2 < 200**2)
    assert detect_gray_card(np.clip(img, 0, 1)) is None


# --- Segmentare ------------------------------------------------------------------------------


def test_predict_alpha_preprocessing_and_sigmoid():
    class FakeSession:
        def get_inputs(self):
            class I:
                name = "input_image"

            return [I()]

        def run(self, _names, feed):
            x = feed["input_image"]
            assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
            # Logits: pozitiv unde pixelul e închis la culoare (ghemul).
            logits = (0.0 - x[:, :1]) * 10.0
            return [logits]

    img = np.full((200, 300, 3), 0.95, np.float32)
    cv2.circle(img, (150, 100), 60, (0.2, 0.2, 0.2), -1)
    alpha = predict_alpha(FakeSession(), img, (64, 64))
    assert alpha.shape == (200, 300)
    assert alpha[100, 150] > 0.95 and alpha[5, 5] < 0.05


def test_refine_alpha_sharpens_edges_and_removes_dust():
    m = make_master(512, has_label=False)
    coarse = fake_segmenter(m.wool_alpha)(m.image)
    coarse[20:26, 20:26] = 1.0  # praf izolat
    coarse[250:260, 250:260] = 0.0  # gaură falsă în ghem
    refined = refine_alpha(m.image, coarse, "clean_edge")
    assert refined[22, 22] == 0.0
    assert refined[255, 255] == 1.0
    assert iou(refined, m.wool_alpha) > 0.98
    soft = refine_alpha(m.image, coarse, "soft_alpha")
    assert soft[22, 22] == 0.0 and iou(soft, m.wool_alpha) > 0.95


def test_guided_filter_preserves_constant():
    g = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    out = guided_filter(g, np.full((64, 64), 0.7, np.float32), 3, 1e-4)
    assert np.allclose(out, 0.7, atol=1e-4)


# --- Eticheta --------------------------------------------------------------------------------


@pytest.mark.parametrize("size,seed,angle", [(768, 0, 25), (1024, 1, -15), (1024, 3, 60)])
def test_detect_label_matches_ground_truth(size, seed, angle):
    m = make_master(size, has_label=True, seed=seed, angle_deg=angle)
    det = detect_label(m.image, m.wool_alpha)
    assert det is not None
    assert iou(det.mask, m.label_mask) > 0.97
    assert det.confidence > 0.3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_detect_label_on_unlabeled_angle(seed):
    m = make_master(768, has_label=False, seed=seed, angle_deg=-50 + 30 * seed)
    det = detect_label(m.image, m.wool_alpha)
    assert det is None or det.confidence < 0.3


def test_finalize_label_mask_fills_text_holes():
    m = make_master(512, has_label=True)
    holed = m.label_mask.copy()
    holed[230:240, 200:260] = 0.0
    final = finalize_label_mask(holed, m.wool_alpha, dilate_px=1)
    assert final[235, 230] == 1.0
    assert final.sum() >= m.label_mask.sum()


# --- Editor ----------------------------------------------------------------------------------


def test_editor_strokes_undo_and_grabcut():
    m = make_master(512, has_label=True)
    truth = m.label_mask > 0.5
    ys, xs = np.nonzero(truth)
    # Pornim de la o mască tăiată pe jumătate (detecție proastă).
    start = truth.copy()
    start[:, xs.mean().astype(int) :] = False
    st = EditorState(image=m.image, mask=start, allowed=m.wool_alpha > 0.5, brush=6)

    cy = int(ys.mean())
    st.push()
    st.stroke([(int(xs.mean()), cy), (int(xs.max()) - 8, cy)], add=True)
    assert st.mask[cy, int(xs.max()) - 10]
    st.grabcut()
    assert iou(st.mask, truth) > 0.9
    st.undo()
    st.undo()
    assert np.array_equal(st.mask, start)

    st.stroke([(5, 5)], add=True)  # în afara ghemului: interzis de `allowed`
    assert not st.mask[5, 5]


# --- Master Template cap-coadă ---------------------------------------------------------------


def test_frame_square_centers_and_scales():
    m = make_master(400, has_label=False)
    photo, alpha = place_in_photo(m)
    img, coarse, info = frame_square(photo, alpha, 512, 0.7)
    ys, xs = np.nonzero(coarse > 0.5)
    side = max(np.ptp(xs), np.ptp(ys)) + 1
    assert abs(side / 512 - 0.7) < 0.02
    assert abs((xs.min() + xs.max()) / 2 - 256) < 3 and abs((ys.min() + ys.max()) / 2 - 256) < 3


@pytest.mark.parametrize("has_label", [True, False])
def test_build_save_load_and_recolor_roundtrip(tmp_path, has_label):
    cfg = load_pipeline_config()
    cfg.canvas.size = 512
    m = make_master(480, has_label=has_label)
    photo, alpha = place_in_photo(m)
    photo = with_cast(photo)
    gains, _ = white_balance_from_graycard(make_graycard_frame(cast=True))

    tpl = build_angle(photo, angle_id="frontal", has_label=has_label, segmenter=fake_segmenter(alpha), mask_mode="clean_edge", cfg=cfg, gains=gains)
    assert tpl.image.shape == (512, 512, 3)
    assert (tpl.label_mask is not None) == has_label
    # Balansul de alb a scos dominanta: fundalul e din nou neutru.
    bg = tpl.image[10:40, 10:40].reshape(-1, 3).mean(axis=0)
    assert np.ptp(bg) < 0.02

    save_template(tpl, tmp_path / "frontal", cfg)
    assert (tmp_path / "frontal" / "Mask_Eticheta.png").exists() == has_label
    for name in ("Master.png", "Mask_Lana.png", "Layer_Fundal_Umbra.png", "preview.jpg", "template.json"):
        assert (tmp_path / "frontal" / name).exists()

    # load_template caută în <articol>/template/<unghi>/
    (tmp_path / "art" / "template").mkdir(parents=True)
    (tmp_path / "frontal").rename(tmp_path / "art" / "template" / "frontal")
    loaded = load_template(tmp_path / "art", "frontal")
    # Master.png e salvat bit-exact (cuantizarea s-a făcut înainte de măști).
    assert np.array_equal(np.rint(loaded.image * 255), np.rint(tpl.image * 255))
    assert loaded.has_label == has_label

    target = hex_to_oklab("#b0122b")
    final = recolor_local(loaded.image, loaded.wool_alpha, loaded.label_mask, target)
    from src.color import oklab_to_srgb, srgb_to_cielab

    rep = run_qc(np.rint(loaded.image * 255).astype(np.uint8), final, loaded.wool_alpha, loaded.label_mask, target_cielab=srgb_to_cielab(oklab_to_srgb(target)))
    assert rep.metrics["background_changed_px"] == 0
    if has_label:
        assert rep.metrics["label_changed_px"] == 0
    assert rep.passed, rep.failures


def test_init_article_marks_unlabeled_angles(tmp_path):
    d = tmp_path / "merino100"
    d.mkdir()
    for name in ("frontal", "frontal_graycard", "semiprofil", "lateral"):
        cv2.imwrite(str(d / f"{name}.jpg"), np.full((8, 8, 3), 200, np.uint8))
    art = init_article(d, "Merino 100", YarnType.uni)
    by_id = {a.id: a for a in art.angles}
    assert set(by_id) == {"frontal", "semiprofil", "lateral"}
    assert by_id["frontal"].has_label and not by_id["lateral"].has_label
    assert load_article(d).display_name == "Merino 100"
