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


def _label_features(
    img: np.ndarray, fg: np.ndarray, diameter: float, ref_mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(netezime 0..1, diferență de culoare 0..1, diferența brută per pixel, neagregată).

    `ref_mask` = pixelii siguri de fir (referința de culoare). Implicit: toată silueta —
    corect doar când firul e majoritar; când eticheta e mare, se dă explicit.
    """
    ref_sel = fg if ref_mask is None or not np.any(ref_mask) else ref_mask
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
    ref = np.median(lab[ref_sel], axis=0)
    fgf = fg.astype(np.float32)
    sigma = max(2.0, diameter * 0.15)
    shading = cv2.GaussianBlur(L * fgf, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(fgf, (0, 0), sigma), 1e-3)
    albedo = np.log(np.maximum(L, 0.02) / np.maximum(shading, 0.02))
    albedo_d = np.abs(albedo - np.median(albedo[ref_sel]))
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
    wool = fg & ~label & ~hull.astype(bool)
    if not np.any(wool):
        return label
    _, _, raw = _label_features(img, fg, diameter, ref_mask=wool)
    wool_hi = float(np.percentile(raw[wool], 90))
    out = label.copy()
    for i in range(1, n):
        comp = comps == i
        # Pixelii foarte diferiți de fir (cerneală) trebuie să fie o parte consistentă a golfului.
        if np.mean(raw[comp] > wool_hi) > 0.25:
            out |= comp
    return _fill_holes(out) & fg


def _color_features(img: np.ndarray, fg: np.ndarray, diameter: float, sigma: float | None = None) -> np.ndarray:
    """Per pixel: (a, b, albedo) în OKLab, netezite — fără presupuneri despre referință."""
    lab = srgb_to_oklab(img.astype(np.float64)).astype(np.float32)
    sigma = sigma if sigma is not None else max(1.0, diameter * 0.01)
    fgf = fg.astype(np.float32)
    big = max(2.0, diameter * 0.15)
    shading = cv2.GaussianBlur(lab[..., 0] * fgf, (0, 0), big) / np.maximum(cv2.GaussianBlur(fgf, (0, 0), big), 1e-3)
    albedo = np.log(np.maximum(lab[..., 0], 0.02) / np.maximum(shading, 0.02))
    f = np.dstack([lab[..., 1] * 4.0, lab[..., 2] * 4.0, albedo])
    return cv2.GaussianBlur(f, (0, 0), sigma)


def _kmeans_split(feats: np.ndarray, sel: np.ndarray, max_samples: int = 30000) -> tuple[np.ndarray, np.ndarray]:
    pts = feats[sel].astype(np.float32)
    rng = np.random.default_rng(0)
    sample = pts[rng.choice(len(pts), min(len(pts), max_samples), replace=False)]
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centers = cv2.kmeans(sample, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    d = np.linalg.norm(feats[..., None, :] - centers[None, None], axis=-1)
    lab0 = (d[..., 0] <= d[..., 1]) & sel
    return lab0, sel & ~lab0


def _rectangularity(comp: np.ndarray) -> float:
    contours, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    cnt = max(contours, key=cv2.contourArea)
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    return float(cv2.contourArea(cnt) / max(rw * rh, 1.0))


def _separation(feats: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distanța dintre medianele a două zone, în unități de împrăștiere (simetric)."""
    if not np.any(a) or not np.any(b):
        return 0.0
    fa, fb = feats[a], feats[b]
    ma, mb = np.median(fa, axis=0), np.median(fb, axis=0)
    spread = np.median(np.abs(fa - ma), axis=0) + np.median(np.abs(fb - mb), axis=0) + 1e-3
    return float(np.linalg.norm((ma - mb) / spread))


def _edge_sharpness(feats: np.ndarray, comp: np.ndarray, inner: np.ndarray, r: int) -> float:
    """Cât de bruscă e granița: hârtia are treaptă, umbrirea are tranziție lină.

    Compară diferența dintre benzile imediat de o parte și de alta a graniței (0..r)
    cu diferența dintre benzile mai depărtate (2r..4r). Treaptă ≈ 1, gradient ≈ 0.3.
    """
    u = comp.astype(np.uint8)
    d_in = cv2.distanceTransform(u, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - u, cv2.DIST_L2, 5)

    def diff(lo: float, hi: float) -> float:
        a = comp & inner & (d_in > lo) & (d_in <= hi)
        b = ~comp & inner & (d_out > lo) & (d_out <= hi)
        if a.sum() < 20 or b.sum() < 20:
            return 0.0
        return float(np.linalg.norm(np.median(feats[a], axis=0) - np.median(feats[b], axis=0)))

    near, far = diff(0, r), diff(2 * r, 4 * r)
    return float(np.clip(near / max(far, 1e-3), 0.0, 1.5)) if far > 1e-3 else 0.0


def _refine_candidate(small: np.ndarray, comp: np.ndarray, fg: np.ndarray, diameter: float) -> np.ndarray:
    refined = _grabcut_refine(small, comp, fg, diameter)
    refined = _fill_holes(_largest(refined)) & fg
    if refined.sum() < 0.5 * comp.sum():  # GrabCut a „mâncat” eticheta: păstrăm candidatul
        return comp
    # Textul de lângă marginea etichetei poate ieși ca „golf” deschis spre fir.
    return _recover_bays(refined, fg, small, diameter)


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

    rim = max(3, int(round(diameter * 0.03)) | 1)
    inner = cv2.erode(fg.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim, rim))).astype(bool)
    if inner.sum() < 100:
        return None
    feats = _color_features(small, fg, diameter)
    sharp_feats = _color_features(small, fg, diameter, sigma=1.0)
    edge_r = max(2, int(round(diameter * 0.01)))
    score = label_score_map(small, fg, diameter)

    # Nu presupunem care parte e firul (pe unele articole eticheta acoperă > 50% din ghem).
    # Candidați: cele două grupuri de culoare (k-means) + ambele clase ale scorului de textură.
    candidates = list(_kmeans_split(feats, inner))
    thr = _otsu(score[inner])
    candidates += [(score > thr) & inner, (score <= thr) & inner]

    k = max(3, int(round(diameter * 0.04)) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg_area = fg.sum()
    pre: list[tuple[float, np.ndarray]] = []
    for cand in candidates:
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, ker)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, ker)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        for i in range(1, n):
            frac = stats[i, cv2.CC_STAT_AREA] / fg_area
            if frac < 0.02 or frac > 0.75:
                continue
            comp = _fill_holes(labels == i) & fg
            pre.append((_rectangularity(comp) ** 2 * np.sqrt(frac) * _separation(feats, comp, inner & ~comp), comp))
    if not pre:
        return None

    # Marginea se judecă abia după GrabCut, care lipește conturul pe treapta reală din poză.
    best = None
    for _, comp in sorted(pre, key=lambda t: -t[0])[:4]:
        refined = _refine_candidate(small, comp, fg, diameter)
        if not refined.any():
            continue
        frac = float(refined.sum() / fg_area)
        rect = _rectangularity(refined)
        sep = _separation(feats, refined, inner & ~refined)
        sharp = _edge_sharpness(sharp_feats, refined, inner, edge_r)
        val = rect**2 * np.sqrt(frac) * sep * sharp
        if best is None or val > best[0]:
            best = (val, refined, rect, sep, sharp, frac)
    if best is None:
        return None
    _, refined, best_rect, sep, sharp, frac = best
    # Bandă compactă + culoare diferită de fir + margine bruscă (hârtie, nu umbră).
    confidence = float(
        np.clip((best_rect - 0.6) / 0.3, 0, 1) * np.clip(sep / 4.0, 0, 1) * np.clip((sharp - 0.45) / 0.35, 0, 1)
    )

    full = cv2.resize(refined.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    full &= wool_alpha > 0.5
    return LabelDetection(mask=full.astype(np.float32), confidence=confidence, rectangularity=best_rect, area_frac=frac)


def finalize_label_mask(
    label: np.ndarray, wool_alpha: np.ndarray, dilate_px: int = 1, image: np.ndarray | None = None
) -> np.ndarray:
    """Masca finală binară: fără găuri, ușor dilatată (marginea hârtiei rămâne din Master).

    Cu `image`: pixelii de pe marginea măștii care seamănă mai mult cu firul decât cu
    eticheta sunt scoși, ca să fie recolorați (altfel rămâne o dungă de culoarea veche).
    """
    binary = _fill_holes(label > 0.5)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        binary = cv2.dilate(binary.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
    binary &= wool_alpha > 0.01
    if image is not None and binary.any():
        binary = _trim_yarn_fringe(binary, wool_alpha, image)
    return binary.astype(np.float32)


def _trim_yarn_fringe(binary: np.ndarray, wool_alpha: np.ndarray, image: np.ndarray, max_layers: int = 12) -> np.ndarray:
    """Decojește iterativ marginea: scoate pixelii care seamănă mai mult cu firul decât cu hârtia.

    Distanța pune accent pe cromatică (a, b): textul alb/negru de pe o etichetă gri are aceeași
    cromatică ca hârtia, deci nu e confundat cu un fir colorat.
    """
    diameter = float(np.sqrt((wool_alpha > 0.5).sum() * 4 / np.pi))
    r = max(2, int(round(diameter * 0.006)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    u = binary.astype(np.uint8)
    core = cv2.erode(u, ker, iterations=4).astype(bool)
    outside = (cv2.dilate(u, ker, iterations=4).astype(bool) & ~binary) & (wool_alpha > 0.9)
    if core.sum() < 100 or outside.sum() < 100:
        return binary
    lab = srgb_to_oklab(image.astype(np.float64))
    lab[..., 0] *= 0.3
    paper, yarn = np.median(lab[core], axis=0), np.median(lab[outside], axis=0)
    if np.linalg.norm(paper - yarn) < 0.05:  # etichetă și fir prea asemănătoare: nu riscăm
        return binary
    d_yarn = np.linalg.norm(lab - yarn, axis=-1)
    d_paper = np.linalg.norm(lab - paper, axis=-1)
    yarn_like = cv2.GaussianBlur((d_yarn < d_paper).astype(np.float32), (0, 0), 1.0) > 0.5

    out = binary.copy()
    for _ in range(max_layers):
        ring = out & ~cv2.erode(out.astype(np.uint8), ker).astype(bool)
        drop = ring & yarn_like
        if drop.sum() < 3:
            break
        out &= ~drop
    return _fill_holes(_largest(out)) & binary
