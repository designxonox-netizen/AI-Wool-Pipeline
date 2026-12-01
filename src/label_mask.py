"""`Mask_Eticheta`: detecția locală a etichetei de hârtie pe ghemul Master.

Eticheta se deosebește de fir prin:
  - netezime: hârtia nu are textura răsucită a firului (variație locală mică);
  - culoare: de obicei altă luminozitate/nuanță decât ghemul Master (crem/gri).
Scorul combinat se pragul-ează (Otsu) în interiorul siluetei, se alege componenta cea mai
„de etichetă” (mare, compactă, dreptunghiulară), apoi GrabCut îi fixează marginile.
Textul și logo-urile din interior sunt incluse prin umplerea golurilor.

Rezultatul trece întotdeauna pe la mini-UI-ul de corectare (`src.mask_editor`), cu excepția
modului `--no-ui`. Încrederea (`confidence`) mică => utilizatorul trebuie să verifice.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.color import srgb_to_oklab
from src.segment import _fill_holes


@dataclass
class LabelDetection:
    mask: np.ndarray  # float {0,1}, rezoluția imaginii
    confidence: float  # 0..1
    rectangularity: float
    area_frac: float  # din silueta ghemului


def _norm01(x: np.ndarray, sel: np.ndarray, pct: tuple[float, float] = (10, 90)) -> np.ndarray:
    lo, hi = np.percentile(x[sel], pct)
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def _otsu(values: np.ndarray) -> float:
    u8 = np.clip(values * 255, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t) / 255.0


def label_score_map(img: np.ndarray, fg: np.ndarray, diameter: float) -> np.ndarray:
    """Scorul „pare etichetă” per pixel (0..1) în interiorul siluetei `fg`."""
    smooth, differ, _ = _label_features(img, fg, diameter)
    return (0.65 * smooth + 0.35 * differ).astype(np.float32)


def _label_features(img: np.ndarray, fg: np.ndarray, diameter: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(netezime 0..1, diferență de culoare 0..1, diferența brută per pixel, neagregată)."""
    lab = srgb_to_oklab(img.astype(np.float64)).astype(np.float32)
    L = lab[..., 0]
    k = max(3, int(round(diameter * 0.025)) | 1)

    # Textura relativă: detaliul fin (high-pass) raportat la luminozitatea locală, ca partea
    # umbrită a ghemului să nu pară „netedă” doar pentru că e întunecată.
    # Două scări: fir fin (fotografii reale) și șuvițe late (fire groase, sintetic).
    texture = np.zeros_like(L)
    for frac in (0.008, 0.03):
        local = cv2.GaussianBlur(L, (0, 0), max(1.0, diameter * frac))
        texture += cv2.blur(np.abs(L - local) / np.maximum(local, 0.05), (k, k))

    # Diferența de culoare: cromatică (a, b) + „albedo” = L raportat la umbrirea mare a ghemului
    # (hârtia e de obicei mai deschisă sau mai închisă decât firul, la aceeași lumină).
    ref = np.median(lab[fg], axis=0)
    fgf = fg.astype(np.float32)
    sigma = max(2.0, diameter * 0.15)
    shading = cv2.GaussianBlur(L * fgf, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(fgf, (0, 0), sigma), 1e-3)
    albedo = np.log(np.maximum(L, 0.02) / np.maximum(shading, 0.02))
    albedo_d = np.abs(albedo - np.median(albedo[fg]))
    chroma_d = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
    raw = chroma_d * 4.0 + albedo_d
    dist = cv2.blur(np.minimum(raw, 0.5), (k, k))  # textul nu domină

    smooth = 1.0 - _norm01(texture, fg)
    differ = _norm01(dist, fg)
    return smooth, differ, raw.astype(np.float32)


def _grabcut_refine(img: np.ndarray, candidate: np.ndarray, fg: np.ndarray, diameter: float) -> np.ndarray:
    """GrabCut inițializat din candidat: interior sigur, ring probabil, restul fundal."""
    u8 = np.clip(img * 255, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)
    r = max(2, int(round(diameter * 0.02)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    cand = candidate.astype(np.uint8)
    sure_fg = cv2.erode(cand, kernel, iterations=2)
    maybe = cv2.dilate(cand, kernel, iterations=2)

    gc = np.full(cand.shape, cv2.GC_BGD, np.uint8)
    gc[maybe > 0] = cv2.GC_PR_BGD
    gc[cand > 0] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    gc[~fg] = cv2.GC_BGD
    if not np.any(gc == cv2.GC_FGD):
        return candidate
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    out = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    return out


def _largest(binary: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if n <= 1:
        return binary.astype(bool)
    return labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))


def _recover_bays(label: np.ndarray, fg: np.ndarray, img: np.ndarray, diameter: float) -> np.ndarray:
    """Recuperează „golfurile” din anvelopa convexă a etichetei care NU arată a fir.

    Textul închis la culoare de lângă marginea etichetei iese din GrabCut ca golf deschis.
    Firul de pe partea concavă a unei etichete curbate are culoarea firului => rămâne afară.
    """
    hull = np.zeros(label.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(label.astype(np.uint8))), 1)
    bays = (hull.astype(bool) & ~label & fg).astype(np.uint8)
    n, comps, stats, _ = cv2.connectedComponentsWithStats(bays, connectivity=8)
    if n <= 1:
        return label
    _, _, raw = _label_features(img, fg, diameter)
    wool = fg & ~label & ~hull.astype(bool)
    if not np.any(wool):
        return label
    wool_hi = float(np.percentile(raw[wool], 90))
    out = label.copy()
    for i in range(1, n):
        comp = comps == i
        # Pixelii foarte diferiți de fir (cerneală) trebuie să fie o parte consistentă a golfului.
        if np.mean(raw[comp] > wool_hi) > 0.25:
            out |= comp
    return _fill_holes(out) & fg


def detect_label(img: np.ndarray, wool_alpha: np.ndarray, max_side: int = 1024) -> LabelDetection | None:
    """Detectează eticheta în silueta ghemului. `None` dacă nu găsește niciun candidat."""
    h, w = wool_alpha.shape
    scale = min(1.0, max_side / max(h, w))
    sw, sh = int(round(w * scale)), int(round(h * scale))
    small = cv2.resize(img.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    fg = cv2.resize(wool_alpha.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.5
    if fg.sum() < 100:
        return None
    diameter = float(np.sqrt(fg.sum() * 4 / np.pi))

    score = label_score_map(small, fg, diameter)
    rim = max(3, int(round(diameter * 0.03)) | 1)
    inner = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim, rim))).astype(bool)
    thr = _otsu(score[inner])
    cand = (score > thr) & inner

    k = max(3, int(round(diameter * 0.04)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, ker)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, ker)

    fg_area = fg.sum()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    best, best_val, best_rect = None, -1.0, 0.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        frac = area / fg_area
        if frac < 0.02 or frac > 0.75:
            continue
        comp = _fill_holes(labels == i)
        contours, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        rect = float(cv2.contourArea(cnt) / max(rw * rh, 1.0))
        contrast = float(score[comp].mean() - score[inner & ~comp].mean()) if np.any(inner & ~comp) else 0.0
        val = rect * np.sqrt(frac) * max(contrast, 0.0)
        if val > best_val:
            best, best_val, best_rect = comp, val, rect
    if best is None:
        return None

    refined = _grabcut_refine(small, best, fg, diameter)
    refined = _fill_holes(_largest(refined)) & fg
    if refined.sum() < 0.5 * best.sum():  # GrabCut a „mâncat” eticheta: păstrăm candidatul
        refined = best
    else:
        # Textul de lângă marginea etichetei poate ieși ca „golf” deschis spre fir (GrabCut îl
        # vede ca fundal). Îl recuperăm din candidat, dar numai în anvelopa convexă a etichetei.
        refined = _recover_bays(refined, fg, small, diameter)

    frac = float(refined.sum() / fg_area)
    # Încrederea pe masca finală: formă compactă (dreptunghi, chiar curbat) + separare clară
    # de fir (mediane, ca textul de pe etichetă să nu tragă în jos).
    contours, _ = cv2.findContours(refined.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    rect_final = float(cv2.contourArea(cnt) / max(rw * rh, 1.0))
    rest = inner & ~refined
    contrast = float(np.median(score[refined]) - np.median(score[rest])) if np.any(rest) else 0.0
    confidence = float(np.clip((rect_final - 0.5) / 0.4, 0, 1) * np.clip(contrast / 0.3, 0, 1))
    best_rect = rect_final

    full = cv2.resize(refined.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    full &= wool_alpha > 0.5
    return LabelDetection(mask=full.astype(np.float32), confidence=confidence, rectangularity=best_rect, area_frac=frac)


def finalize_label_mask(label: np.ndarray, wool_alpha: np.ndarray, dilate_px: int = 1) -> np.ndarray:
    """Masca finală binară: fără găuri, ușor dilatată (marginea hârtiei rămâne din Master)."""
    binary = _fill_holes(label > 0.5)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        binary = cv2.dilate(binary.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    binary &= wool_alpha > 0.01
    return binary.astype(np.float32)
