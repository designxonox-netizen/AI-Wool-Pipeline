"""Pasul 2b — Master Template: din pozele Master ale unui articol, straturile blocate per unghi.

    masters/<articol>/
        article.yaml                  # display_name, default_yarn_type, angles
        frontal.jpg  frontal_graycard.jpg  ...
        template/<unghi>/
            Master.png                # poza standardizată (balans de alb + încadrare), referința bit-exactă
            Mask_Lana.png             # silueta ghemului (inclusiv eticheta), alpha moale la mohair
            Mask_Eticheta.png         # doar la unghiurile cu has_label: true
            Layer_Fundal_Umbra.png    # fundalul + umbra de contact (estimat în spatele ghemului)
            preview.jpg               # control vizual: măști + o recolorare de probă
            template.json             # metadate (sursă, gains, crop, model, încredere)

Comenzi:
    python -m src.master init  <articol> [--nume "Lână Merino 100"] [--tip uni]
    python -m src.master build <articol> [--unghi frontal ...] [--no-ui] [--edit-lana] [--cpu]
    python -m src.master edit  <articol> <unghi> [--masca eticheta|lana]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from src.composite import estimate_background
from src.config import PROJECT_ROOT, AngleSpec, ArticleConfig, PipelineConfig, YarnType, load_pipeline_config
from src.console import make_console
from src.graycard import detect_gray_card
from src.imageio_utils import read_mask, read_rgb, to_uint8, write_image
from src.label_mask import detect_label, finalize_label_mask
from src.recolor import hex_to_oklab, recolor_local
from src.segment import MaskMode, Segmenter, create_segmenter, refine_alpha
from src.swatch import apply_gains, gray_card_gains

PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")
UNLABELED_HINTS = ("lateral", "fara", "noeticheta", "no_label", "spate")
PREVIEW_COLOR = "#1f6b4a"

# editor(image, mask_bool, title, allowed_bool) -> mask_bool | None
Editor = Callable[[np.ndarray, np.ndarray, str, np.ndarray | None], np.ndarray | None]


@dataclass
class MasterTemplate:
    angle_id: str
    image: np.ndarray  # float RGB [0,1]
    wool_alpha: np.ndarray  # float [0,1] — silueta (fir + etichetă)
    label_mask: np.ndarray | None  # float {0,1}
    background: np.ndarray  # float RGB
    has_label: bool
    meta: dict = field(default_factory=dict)


# --- Fișiere ------------------------------------------------------------------------------


def article_dir(article_id: str, cfg: PipelineConfig | None = None) -> Path:
    cfg = cfg or load_pipeline_config()
    return PROJECT_ROOT / cfg.paths.masters_dir / article_id


def template_dir(art_dir: Path, angle_id: str) -> Path:
    return art_dir / "template" / angle_id


def find_photo(folder: Path, stem: str) -> Path | None:
    for p in sorted(folder.iterdir()) if folder.is_dir() else []:
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS and p.stem.lower() == stem.lower():
            return p
    return None


def load_article(art_dir: Path) -> ArticleConfig:
    path = art_dir / "article.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Lipsește {path}. Rulează întâi: python -m src.master init {art_dir.name}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data.setdefault("article_id", art_dir.name)
    art = ArticleConfig.model_validate(data)
    if not art.angles:
        raise ValueError(f"{path}: lista `angles` e goală.")
    return art


def init_article(art_dir: Path, display_name: str | None = None, yarn: YarnType = YarnType.uni) -> ArticleConfig:
    """Creează article.yaml din pozele găsite (fără `_graycard`). Nu suprascrie unul existent."""
    path = art_dir / "article.yaml"
    if path.exists():
        return load_article(art_dir)
    stems = sorted({p.stem for p in art_dir.iterdir() if p.suffix.lower() in PHOTO_EXTS and not p.stem.lower().endswith("_graycard")}) if art_dir.is_dir() else []
    if not stems:
        raise FileNotFoundError(f"Nu am găsit poze Master în {art_dir} (vezi docs/GHID_FOTOGRAFIERE.md).")
    angles = []
    for stem in stems:
        has_label = not any(h in stem.lower() for h in UNLABELED_HINTS)
        angles.append(AngleSpec(id=stem, has_label=has_label, use_in_packs=True))
    art = ArticleConfig(article_id=art_dir.name, display_name=display_name or art_dir.name, default_yarn_type=yarn, angles=angles)
    data = art.model_dump(mode="json")
    header = (
        "# Configurația articolului. Verifică has_label pentru fiecare unghi\n"
        "# (cel puțin un unghi trebuie să fie FĂRĂ etichetă).\n"
        f"# Tipuri de fir: {', '.join(t.value for t in YarnType)}\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return art


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- Procesare -------------------------------------------------------------------------------


def white_balance_from_graycard(graycard_img: np.ndarray) -> tuple[np.ndarray, dict]:
    det = detect_gray_card(graycard_img)
    if det is None:
        raise ValueError("Nu găsesc cartonașul gri în cadrul _graycard.")
    gains = gray_card_gains(graycard_img, det.mask)
    return gains, {"rectangularity": round(det.rectangularity, 3), "area_frac": round(det.area_frac, 4), "chroma": round(det.chroma, 4)}


def frame_square(img: np.ndarray, coarse: np.ndarray, size: int, fill_ratio: float | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Încadrare pătrată deterministă: ghemul centrat, latura lui = `fill_ratio` × canvas."""
    h, w = coarse.shape
    ys, xs = np.nonzero(coarse > 0.5)
    if len(ys) == 0:
        raise ValueError("Nu găsesc ghemul în poză (masca e goală).")
    if fill_ratio is None:
        side = min(h, w)
        cx, cy = w / 2, h / 2
    else:
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        side = int(round(max(bw, bh) / fill_ratio))
        cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    pad = [max(0, -y0), max(0, y0 + side - h), max(0, -x0), max(0, x0 + side - w)]
    if any(pad):
        img = cv2.copyMakeBorder(img, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_REPLICATE)
        coarse = cv2.copyMakeBorder(coarse, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT, value=0)
    oy, ox = y0 + pad[0], x0 + pad[2]
    crop = img[oy : oy + side, ox : ox + side]
    ccrop = coarse[oy : oy + side, ox : ox + side]
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    out = np.clip(cv2.resize(crop, (size, size), interpolation=interp), 0.0, 1.0)
    cout = np.clip(cv2.resize(ccrop, (size, size), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    info = {"x": x0, "y": y0, "side": side, "scale": round(size / side, 4), "padded_px": pad}
    return out.astype(np.float32), cout.astype(np.float32), info


def build_angle(
    photo: np.ndarray,
    *,
    angle_id: str,
    has_label: bool,
    segmenter: Segmenter,
    mask_mode: MaskMode,
    cfg: PipelineConfig,
    gains: np.ndarray | None = None,
    editor: Editor | None = None,
    edit_wool: bool = False,
) -> MasterTemplate:
    """Master standardizat + măștile blocate pentru un unghi."""
    meta: dict = {"angle": angle_id, "has_label": has_label, "mask_mode": mask_mode, "warnings": []}
    if gains is not None:
        photo = np.clip(apply_gains(photo, gains), 0.0, 1.0).astype(np.float32)
        meta["white_balance_gains"] = [round(float(g), 4) for g in gains]

    coarse = segmenter(photo)
    image, coarse_c, crop = frame_square(photo, coarse, cfg.canvas.size, cfg.masters.fill_ratio)
    meta["crop"] = crop
    if crop["scale"] > 1.1:
        meta["warnings"].append(f"Poza e mică: mărită de {crop['scale']:.2f}x (recomandat: latura ghemului ≥ {int(cfg.canvas.size * 0.7)} px).")
    if any(crop["padded_px"]):
        meta["warnings"].append("Ghemul e prea aproape de marginea pozei: fundalul a fost extins.")

    # Master-ul e referința bit-exactă: îl cuantizăm o dată, aici, exact cum va fi salvat.
    image = to_uint8(image).astype(np.float32) / 255.0
    alpha = refine_alpha(image, coarse_c, mask_mode)

    if edit_wool and editor is not None:
        edited = editor(image, alpha > 0.5, f"{angle_id}: Mask_Lana (silueta ghemului)", None)
        if edited is not None:
            alpha = alpha.copy()
            alpha[(alpha > 0.5) & ~edited] = 0.0
            alpha[edited & (alpha <= 0.5)] = 1.0
            meta["wool_edited"] = True

    label = None
    if has_label:
        det = detect_label(image, alpha)
        auto = det.mask > 0.5 if det is not None else np.zeros(alpha.shape, bool)
        meta["label_auto_confidence"] = round(det.confidence, 3) if det is not None else 0.0
        final = auto
        if editor is not None:
            edited = editor(image, auto, f"{angle_id}: Mask_Eticheta", alpha > 0.5)
            if edited is not None:
                final = edited
                meta["label_edited"] = bool(np.any(edited != auto))
                meta["label_verified"] = True
        if not final.any():
            meta["warnings"].append("Unghi cu has_label: true, dar masca etichetei e goală.")
        elif editor is None and meta["label_auto_confidence"] < cfg.masters.label_min_confidence:
            meta["warnings"].append(f"Încredere mică la detecția etichetei ({meta['label_auto_confidence']:.2f}): verifică cu `edit`.")
        label = finalize_label_mask(final.astype(np.float32), alpha, cfg.masters.label_dilate_px, image) if final.any() else None

    meta["needs_review"] = bool(meta["warnings"])
    background = estimate_background(image, alpha)
    return MasterTemplate(angle_id=angle_id, image=image, wool_alpha=alpha, label_mask=label, background=background, has_label=has_label, meta=meta)


def make_preview(tpl: MasterTemplate, cfg: PipelineConfig) -> np.ndarray:
    """Planșă de control: Master | măști (verde = fir, roșu = etichetă) | recolorare de probă."""
    img = tpl.image
    over = img.copy()
    a = tpl.wool_alpha[..., None]
    over = over * (1 - 0.35 * a) + np.array([0.1, 0.8, 0.2], np.float32) * 0.35 * a
    if tpl.label_mask is not None:
        lm = tpl.label_mask[..., None]
        over = over * (1 - 0.5 * lm) + np.array([0.9, 0.1, 0.1], np.float32) * 0.5 * lm
    edge = cv2.Canny(to_uint8(tpl.wool_alpha), 64, 192) > 0
    over[edge] = [1.0, 1.0, 0.0]
    profile = cfg.yarn_profiles[YarnType.uni]
    test = recolor_local(img, tpl.wool_alpha, tpl.label_mask, hex_to_oklab(PREVIEW_COLOR), profile.oklab_calibration_strength, cfg.label.feather_px)
    row = np.concatenate([to_uint8(img), to_uint8(over), test], axis=1)
    return cv2.resize(row, (row.shape[1] // 2, row.shape[0] // 2), interpolation=cv2.INTER_AREA)


def save_template(tpl: MasterTemplate, out_dir: Path, cfg: PipelineConfig) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_image(out_dir / "Master.png", tpl.image)
    write_image(out_dir / "Mask_Lana.png", tpl.wool_alpha)
    label_path = out_dir / "Mask_Eticheta.png"
    if tpl.label_mask is not None:
        write_image(label_path, tpl.label_mask)
    elif label_path.exists():
        label_path.unlink()
    write_image(out_dir / "Layer_Fundal_Umbra.png", tpl.background)
    write_image(out_dir / "preview.jpg", make_preview(tpl, cfg), quality=90)
    meta = dict(tpl.meta, created=datetime.now().isoformat(timespec="seconds"), size=cfg.canvas.size)
    (out_dir / "template.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_template(art_dir: Path, angle_id: str) -> MasterTemplate:
    """Încarcă straturile salvate (folosit de orchestratorul de culori)."""
    d = template_dir(art_dir, angle_id)
    if not (d / "Master.png").exists():
        raise FileNotFoundError(f"Lipsește Master Template-ul {d}. Rulează: python -m src.master build {art_dir.name}")
    meta = json.loads((d / "template.json").read_text(encoding="utf-8")) if (d / "template.json").exists() else {}
    label = read_mask(d / "Mask_Eticheta.png") if (d / "Mask_Eticheta.png").exists() else None
    bg_path = d / "Layer_Fundal_Umbra.png"
    image = read_rgb(d / "Master.png")
    alpha = read_mask(d / "Mask_Lana.png")
    background = read_rgb(bg_path) if bg_path.exists() else estimate_background(image, alpha)
    return MasterTemplate(angle_id=angle_id, image=image, wool_alpha=alpha, label_mask=label, background=background, has_label=label is not None, meta=meta)


# --- CLI --------------------------------------------------------------------------------------


def _ui_editor() -> Editor:
    from src.mask_editor import run_editor

    def edit(image, mask, title, allowed):
        color = (0, 0, 255) if "Eticheta" in title else (0, 200, 0)
        return run_editor(image, mask, title, allowed=allowed, color=color)

    return edit


def cmd_init(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    console = make_console()
    d = article_dir(args.articol, cfg)
    existed = (d / "article.yaml").exists()
    art = init_article(d, args.nume, YarnType(args.tip))
    console.print(f"{'Există deja' if existed else 'Creat'}: {d / 'article.yaml'}")
    for a in art.angles:
        gc = "da" if find_photo(d, f"{a.id}_graycard") else "[yellow]LIPSĂ[/yellow]"
        console.print(f"  • {a.id}: has_label={a.has_label}, cadru _graycard: {gc}")
    if all(a.has_label for a in art.angles):
        console.print("[yellow]Atenție: niciun unghi nu e marcat FĂRĂ etichetă (has_label: false).[/yellow]")
    return 0


def cmd_build(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    console = make_console()
    d = article_dir(args.articol, cfg)
    art = load_article(d)
    angles = [a for a in art.angles if not args.unghi or a.id in args.unghi]
    if not angles:
        console.print(f"[red]Niciun unghi potrivit: {args.unghi}[/red]")
        return 1
    mask_mode: MaskMode = cfg.yarn_profiles[art.default_yarn_type].mask_mode
    model = cfg.masters.soft_alpha_model if mask_mode == "soft_alpha" else cfg.masters.segmentation_model
    console.print(f"Articol [bold]{art.display_name}[/bold] ({art.default_yarn_type.value}, {mask_mode}) — model BiRefNet „{model}”")
    segmenter = create_segmenter(model, use_gpu=cfg.masters.use_gpu and not args.cpu)
    console.print(f"ONNX Runtime: {segmenter.provider}")
    editor = None if args.no_ui else _ui_editor()

    failures = 0
    for spec in angles:
        photo_path = find_photo(d, spec.id)
        if photo_path is None:
            console.print(f"[red]{spec.id}: lipsește poza Master[/red]")
            failures += 1
            continue
        gains, gc_meta = None, {"used": False}
        gc_path = find_photo(d, f"{spec.id}_graycard")
        if gc_path is not None:
            try:
                gains, info = white_balance_from_graycard(read_rgb(gc_path))
                gc_meta = {"used": True, "file": gc_path.name, **info}
            except ValueError as exc:
                console.print(f"[yellow]{spec.id}: {exc} — continui fără balans de alb.[/yellow]")
        else:
            console.print(f"[yellow]{spec.id}: lipsește {spec.id}_graycard — continui fără balans de alb.[/yellow]")

        tpl = build_angle(
            read_rgb(photo_path),
            angle_id=spec.id,
            has_label=spec.has_label,
            segmenter=segmenter,
            mask_mode=mask_mode,
            cfg=cfg,
            gains=gains,
            editor=editor,
            edit_wool=args.edit_lana,
        )
        if gc_path is None or not gc_meta["used"]:
            tpl.meta["warnings"].append("Fără balans de alb pe Gray Card.")
            tpl.meta["needs_review"] = True
        tpl.meta.update(source=photo_path.name, source_sha256=_sha256(photo_path), graycard=gc_meta, model=model, provider=segmenter.provider)
        out = template_dir(d, spec.id)
        save_template(tpl, out, cfg)
        status = "[yellow]DE VERIFICAT[/yellow]" if tpl.meta["needs_review"] else "[green]OK[/green]"
        console.print(f"{spec.id}: {status} → {out}")
        for w in tpl.meta["warnings"]:
            console.print(f"   - {w}")
    return 1 if failures else 0


def cmd_edit(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    """Re-deschide editorul pe un template salvat (fără să mai ruleze BiRefNet)."""
    console = make_console()
    d = article_dir(args.articol, cfg)
    tpl = load_template(d, args.unghi)
    editor = _ui_editor()
    if args.masca == "lana":
        edited = editor(tpl.image, tpl.wool_alpha > 0.5, f"{args.unghi}: Mask_Lana", None)
        if edited is None:
            console.print("Renunțat, nimic salvat.")
            return 0
        alpha = tpl.wool_alpha.copy()
        alpha[(alpha > 0.5) & ~edited] = 0.0
        alpha[edited & (alpha <= 0.5)] = 1.0
        tpl.wool_alpha = alpha
        tpl.background = estimate_background(tpl.image, alpha)
        tpl.meta["wool_edited"] = True
    else:
        current = tpl.label_mask > 0.5 if tpl.label_mask is not None else np.zeros(tpl.wool_alpha.shape, bool)
        edited = editor(tpl.image, current, f"{args.unghi}: Mask_Eticheta", tpl.wool_alpha > 0.5)
        if edited is None:
            console.print("Renunțat, nimic salvat.")
            return 0
        tpl.label_mask = finalize_label_mask(edited.astype(np.float32), tpl.wool_alpha, 0, tpl.image) if edited.any() else None
        tpl.has_label = tpl.label_mask is not None
        tpl.meta["label_edited"] = True
        tpl.meta["label_verified"] = True
    tpl.meta["warnings"] = [w for w in tpl.meta.get("warnings", []) if "etichet" not in w.lower()]
    tpl.meta["needs_review"] = bool(tpl.meta["warnings"])
    save_template(tpl, template_dir(d, args.unghi), cfg)
    console.print(f"Salvat: {template_dir(d, args.unghi)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.master", description="Master Template per articol (Pasul 2b)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="creează article.yaml din pozele din masters/<articol>/")
    p.add_argument("articol")
    p.add_argument("--nume", help="denumirea afișată")
    p.add_argument("--tip", default="uni", choices=[t.value for t in YarnType])

    p = sub.add_parser("build", help="extrage Master-ul și măștile pentru fiecare unghi")
    p.add_argument("articol")
    p.add_argument("--unghi", nargs="*", help="doar aceste unghiuri")
    p.add_argument("--no-ui", action="store_true", help="fără editor (doar detecție automată)")
    p.add_argument("--edit-lana", action="store_true", help="deschide editorul și pentru Mask_Lana")
    p.add_argument("--cpu", action="store_true", help="forțează CPU (simulează PC-ul de la birou)")

    p = sub.add_parser("edit", help="corectează manual o mască salvată")
    p.add_argument("articol")
    p.add_argument("unghi")
    p.add_argument("--masca", default="eticheta", choices=["eticheta", "lana"])

    args = parser.parse_args(argv)
    cfg = load_pipeline_config()
    return {"init": cmd_init, "build": cmd_build, "edit": cmd_edit}[args.cmd](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
