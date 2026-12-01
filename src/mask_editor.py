"""Mini-UI de corectare a măștilor (OpenCV): câteva clickuri, o singură dată per articol.

Comenzi în fereastră:
    click stânga + trage   adaugă la mască (pensulă)
    click dreapta + trage  scoate din mască
    rotița / [ ]           mărimea pensulei
    g                      GrabCut: lipește marginile pe conturul real, păstrând trăsăturile tale
    z                      undo          r   revine la detecția automată
    o                      overlay on/off (vezi poza curată)
    n                      golește masca (de ex. unghi fără etichetă)
    Enter / s              salvează      Esc / q   renunță

Logica (pensula, GrabCut cu constrângeri, undo) e în `EditorState`, separat de fereastră,
ca să poată fi testată fără interfață grafică.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.segment import _fill_holes

HELP = "Stg: adauga | Dr: scoate | rotita/[ ]: pensula | g: GrabCut | z: undo | r: auto | o: overlay | n: gol | Enter: salveaza | Esc: renunta"


@dataclass
class EditorState:
    image: np.ndarray  # float RGB [0,1], rezoluția completă
    mask: np.ndarray  # bool
    allowed: np.ndarray | None = None  # bool: unde poate exista masca (ex. silueta ghemului)
    auto_mask: np.ndarray | None = None
    brush: int = 12
    fixed_add: np.ndarray = field(init=False)
    fixed_remove: np.ndarray = field(init=False)
    _history: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.mask = self.mask.astype(bool).copy()
        if self.auto_mask is None:
            self.auto_mask = self.mask.copy()
        self.fixed_add = np.zeros_like(self.mask)
        self.fixed_remove = np.zeros_like(self.mask)
        self._clip()

    def _clip(self) -> None:
        if self.allowed is not None:
            self.mask &= self.allowed

    def push(self) -> None:
        self._history.append((self.mask.copy(), self.fixed_add.copy(), self.fixed_remove.copy()))
        del self._history[:-30]

    def undo(self) -> None:
        if self._history:
            self.mask, self.fixed_add, self.fixed_remove = self._history.pop()

    def reset(self) -> None:
        self.push()
        self.mask = self.auto_mask.copy()
        self.fixed_add[:] = False
        self.fixed_remove[:] = False

    def clear(self) -> None:
        self.push()
        self.mask[:] = False

    def stroke(self, points: list[tuple[int, int]], add: bool, radius: int | None = None) -> None:
        """Pensulă în coordonatele imaginii complete. Trăsăturile devin constrângeri fixe."""
        r = int(radius or self.brush)
        layer = np.zeros(self.mask.shape, np.uint8)
        pts = points if len(points) > 1 else points * 2
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(layer, p, q, 1, thickness=max(1, 2 * r), lineType=cv2.LINE_8)
            cv2.circle(layer, q, r, 1, -1)
        cv2.circle(layer, pts[0], r, 1, -1)
        sel = layer.astype(bool)
        if add:
            self.mask |= sel
            self.fixed_add |= sel
            self.fixed_remove &= ~sel
        else:
            self.mask &= ~sel
            self.fixed_remove |= sel
            self.fixed_add &= ~sel
        self._clip()

    def grabcut(self, iterations: int = 4) -> None:
        """Re-lipește marginile pe imagine, în jurul măștii curente, respectând trăsăturile fixe."""
        if not self.mask.any():
            return
        self.push()
        ys, xs = np.nonzero(self.mask | self.fixed_add)
        h, w = self.mask.shape
        pad = int(max(np.ptp(ys), np.ptp(xs)) * 0.15) + 10
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)

        img = np.clip(self.image[y0:y1, x0:x1] * 255, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        m = self.mask[y0:y1, x0:x1]
        band = max(3, int(min(y1 - y0, x1 - x0) * 0.02))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
        inner = cv2.erode(m.astype(np.uint8), k).astype(bool)

        # În zona de lucru totul e „probabil”: GrabCut poate și crește masca (spre partea de
        # etichetă ratată, de-a lungul trăsăturii tale), și o poate strânge pe contur.
        gc = np.full(m.shape, cv2.GC_PR_BGD, np.uint8)
        gc[m] = cv2.GC_PR_FGD
        gc[inner] = cv2.GC_FGD
        gc[self.fixed_add[y0:y1, x0:x1]] = cv2.GC_FGD
        gc[self.fixed_remove[y0:y1, x0:x1]] = cv2.GC_BGD
        if self.allowed is not None:
            gc[~self.allowed[y0:y1, x0:x1]] = cv2.GC_BGD
        if not (np.any(gc == cv2.GC_FGD) or np.any(gc == cv2.GC_PR_FGD)) or not np.any((gc == cv2.GC_BGD) | (gc == cv2.GC_PR_BGD)):
            return
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, gc, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return
        out = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
        # Textul din interiorul etichetei nu are voie să rămână găurit.
        out = _fill_holes(out | (m & inner))
        self.mask[y0:y1, x0:x1] = out
        self._clip()


def render(state: EditorState, scale: float, overlay: bool, color: tuple[int, int, int]) -> np.ndarray:
    """Imaginea afișată (BGR uint8): poza + masca semitransparentă + contur."""
    img = np.clip(state.image * 255, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    disp = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    disp = cv2.cvtColor(disp, cv2.COLOR_RGB2BGR)
    if overlay:
        m = cv2.resize(state.mask.astype(np.uint8), (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_NEAREST)
        tint = np.zeros_like(disp)
        tint[:] = color
        sel = m.astype(bool)
        disp[sel] = (0.55 * disp[sel] + 0.45 * tint[sel]).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(disp, contours, -1, (0, 255, 255), 1, cv2.LINE_AA)
    return disp


def run_editor(
    image: np.ndarray,
    mask: np.ndarray,
    title: str,
    allowed: np.ndarray | None = None,
    color: tuple[int, int, int] = (0, 0, 255),
    max_display: tuple[int, int] = (1400, 900),
) -> np.ndarray | None:
    """Deschide fereastra de corectare. Întoarce masca (bool) sau None dacă utilizatorul renunță."""
    h, w = mask.shape
    scale = min(max_display[0] / w, max_display[1] / h, 1.0)
    state = EditorState(image=image, mask=mask, allowed=allowed, brush=max(4, int(min(h, w) * 0.01)))
    overlay = True
    drawing: dict[str, object] = {"btn": None, "pts": []}
    cursor = [0, 0]
    win = title

    def to_full(x: int, y: int) -> tuple[int, int]:
        return int(np.clip(x / scale, 0, w - 1)), int(np.clip(y / scale, 0, h - 1))

    def on_mouse(event, x, y, flags, _param):
        cursor[:] = [x, y]
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            state.push()
            drawing["btn"] = "add" if event == cv2.EVENT_LBUTTONDOWN else "remove"
            drawing["pts"] = [to_full(x, y)]
            state.stroke(drawing["pts"], add=drawing["btn"] == "add")
        elif event == cv2.EVENT_MOUSEMOVE and drawing["btn"]:
            pts = drawing["pts"]
            pts.append(to_full(x, y))
            state.stroke(pts[-2:], add=drawing["btn"] == "add")
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            drawing["btn"] = None
        elif event == cv2.EVENT_MOUSEWHEEL:
            state.brush = int(np.clip(state.brush * (1.2 if flags > 0 else 1 / 1.2), 2, min(h, w) // 4))

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    result: np.ndarray | None = None
    try:
        while True:
            disp = render(state, scale, overlay, color)
            cv2.circle(disp, tuple(cursor), max(1, int(state.brush * scale)), (255, 255, 255), 1, cv2.LINE_AA)
            bar = np.full((44, disp.shape[1], 3), 32, np.uint8)
            cv2.putText(bar, HELP, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(bar, f"pensula: {state.brush}px   masca: {int(state.mask.sum())} px", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 220, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, np.vstack([disp, bar]))
            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (13, 10, ord("s")):
                result = state.mask.copy()
                break
            if key in (27, ord("q")):
                break
            if key == ord("g"):
                state.grabcut()
            elif key == ord("z"):
                state.undo()
            elif key == ord("r"):
                state.reset()
            elif key == ord("n"):
                state.clear()
            elif key == ord("o"):
                overlay = not overlay
            elif key == ord("["):
                state.brush = max(2, int(state.brush / 1.2))
            elif key == ord("]"):
                state.brush = min(min(h, w) // 4, int(state.brush * 1.2) + 1)
    finally:
        cv2.destroyWindow(win)
        cv2.waitKey(1)
    return result
