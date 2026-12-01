"""Orchestratorul: input/<articol>/<cod>_<nume>.jpg -> output/<articol>/<cod>/.

Pentru fiecare mostră: culoarea țintă (Gray Card + ghem) -> recolorare pe toate unghiurile
Master -> QC -> pachete -> export WebP/JPEG cu nume SKU:

    <articol>-<cod>-1buc-<unghi>.webp
    <articol>-<cod>-5buc.webp

Tot ce pică la QC sau e nesigur ajunge în output/De_Verificat/<articol>/<cod>/, cu motivul
în raport.json. Firele care cer Gemini sunt doar semnalate (clientul nu există încă; zero
apeluri plătite). O mostră deja procesată și neschimbată e sărită (`--force` o reface).

    python -m src.pipeline run [articol] [--cod 042 117] [--force] [--cpu]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.config import PROJECT_ROOT, ArticleConfig, PipelineConfig, load_pipeline_config
from src.console import make_console
from src.imageio_utils import read_rgb, to_uint8, write_image
from src.master import PHOTO_EXTS, MasterTemplate, load_article, load_template
from src.packs import assemble_pack, make_sprite
from src.qc import run_qc
from src.recolor import recolor_local
from src.segment import Segmenter, create_segmenter
from src.swatch import analyze_swatch

REPORT_NAME = "raport.json"

OK = "ok"
REVIEW = "de_verificat"
SKIPPED = "sarit"
NEEDS_GEMINI = "necesita_gemini"
ERROR = "eroare"


@dataclass
class Swatch:
    path: Path
    code: str
    name: str


@dataclass
class ColorResult:
    code: str
    status: str
    output_dir: Path | None = None
    messages: list[str] = field(default_factory=list)


@dataclass
class Article:
    config: ArticleConfig
    templates: list[MasterTemplate]
    review_reasons: list[str]  # probleme ale Master-ului care trimit toate culorile la verificare
    fingerprint: str


# --- Intrare ---------------------------------------------------------------------------------


def parse_swatch_name(stem: str) -> tuple[str, str]:
    """'042_verde_smarald' -> ('042', 'verde_smarald'). Codul intră în numele SKU."""
    code, _, name = stem.partition("_")
    code = re.sub(r"[^A-Za-z0-9-]+", "-", code.strip()).strip("-")
    if not code:
        raise ValueError(f"Nume de fișier fără cod de culoare: {stem!r}")
    return code, name


def find_swatches(folder: Path) -> tuple[list[Swatch], list[str]]:
    """Mostrele dintr-un folder + erorile de denumire (coduri duplicate sau invalide)."""
    by_code: dict[str, list[Swatch]] = {}
    errors: list[str] = []
    for path in sorted(folder.iterdir()) if folder.is_dir() else []:
        if not path.is_file():
            continue
        if path.suffix.lower() not in PHOTO_EXTS:
            if path.suffix.lower() in {".heic", ".heif", ".dng"}:
                errors.append(f"{path.name}: format nesuportat, exportă JPEG.")
            continue
        try:
            code, name = parse_swatch_name(path.stem)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        by_code.setdefault(code.lower(), []).append(Swatch(path, code, name))
    swatches = []
    for group in by_code.values():
        if len(group) > 1:
            errors.append(f"Cod duplicat „{group[0].code}”: {', '.join(s.path.name for s in group)} — nu procesez niciuna.")
        else:
            swatches.append(group[0])
    return swatches, errors


def load_article_templates(art_dir: Path, cfg: PipelineConfig) -> Article:
    art = load_article(art_dir)
    templates: list[MasterTemplate] = []
    reasons: list[str] = []
    digest = hashlib.sha256(art.model_dump_json().encode())
    for spec in art.angles:
        tpl = load_template(art_dir, spec.id)
        if spec.has_label and tpl.label_mask is None:
            # Fără mască, eticheta ar fi recolorată odată cu firul.
            raise ValueError(
                f"Unghiul „{spec.id}” are has_label: true, dar nu are Mask_Eticheta. "
                f"Rulează: python -m src.master edit {art_dir.name} {spec.id}"
            )
        if tpl.image.shape[0] != cfg.canvas.size:
            raise ValueError(f"Unghiul „{spec.id}” are {tpl.image.shape[0]} px, nu {cfg.canvas.size}. Refă `build`.")
        meta = tpl.meta
        if spec.has_label and not meta.get("label_verified") and meta.get("label_auto_confidence", 0.0) < cfg.masters.label_min_confidence:
            reasons.append(f"{spec.id}: masca etichetei are încredere mică și n-a fost verificată manual.")
        if not meta.get("graycard", {}).get("used"):
            reasons.append(f"{spec.id}: Master fără balans de alb pe Gray Card.")
        templates.append(tpl)
        for name in ("Master.png", "Mask_Lana.png", "Mask_Eticheta.png"):
            f = art_dir / "template" / spec.id / name
            if f.exists():
                digest.update(f.read_bytes())
    return Article(config=art, templates=templates, review_reasons=reasons, fingerprint=digest.hexdigest())


# --- Ieșire ----------------------------------------------------------------------------------


def _read_report(folder: Path) -> dict | None:
    try:
        return json.loads((folder / REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _remove_previous(folder: Path) -> None:
    """Șterge DOAR fișierele scrise de o rulare anterioară (cele listate în raport)."""
    report = _read_report(folder)
    if report is None:
        return
    for name in report.get("files", []):
        target = folder / Path(name).name
        if target.is_file():
            target.unlink()
    (folder / REPORT_NAME).unlink()
    if not any(folder.iterdir()):
        folder.rmdir()


def process_swatch(
    swatch: Swatch,
    article: Article,
    segmenter_factory,
    output_root: Path,
    cfg: PipelineConfig,
    force: bool = False,
) -> ColorResult:
    art = article.config
    yarn = art.color_types.get(swatch.code, art.default_yarn_type)
    profile = cfg.yarn_profiles[yarn]
    if profile.preferred_engine != "local_oklab":
        return ColorResult(swatch.code, NEEDS_GEMINI, messages=[f"Tip „{yarn.value}”: cere Gemini, clientul nu e încă implementat."])

    ok_dir = output_root / art.article_id / swatch.code
    review_dir = output_root / cfg.paths.review_subdir / art.article_id / swatch.code
    signature = hashlib.sha256(
        swatch.path.read_bytes() + article.fingerprint.encode() + cfg.model_dump_json().encode()
    ).hexdigest()
    if not force:
        for folder in (ok_dir, review_dir):
            report = _read_report(folder)
            if report and report.get("signature") == signature and all((folder / f).is_file() for f in report["files"]):
                return ColorResult(swatch.code, SKIPPED, folder, [f"Deja procesată ({report['status']})."])

    analysis = analyze_swatch(read_rgb(swatch.path), segmenter_factory())
    target = analysis.color
    reasons = list(article.review_reasons) + list(analysis.warnings)

    images = {}
    sprites = []
    qc_metrics = {}
    use_in_packs = {a.id for a in art.angles if a.use_in_packs} or {a.id for a in art.angles}
    for tpl in article.templates:
        final = recolor_local(
            tpl.image, tpl.wool_alpha, tpl.label_mask, target.oklab, profile.oklab_calibration_strength,
            cfg.label.feather_px, profile.detail_strength,
        )
        # QC pe pixelii dinaintea compresiei: aici garanțiile sunt bit-exacte.
        qc = run_qc(
            to_uint8(tpl.image),
            final,
            tpl.wool_alpha,
            tpl.label_mask,
            target_cielab=target.cielab,
            max_delta_e=profile.max_delta_e,
            ssim_min=cfg.label.ssim_min,
        )
        qc_metrics[tpl.angle_id] = {k: round(float(v), 4) for k, v in qc.metrics.items()}
        reasons += [f"{tpl.angle_id}: {f}" for f in qc.failures]
        images[f"{art.article_id}-{swatch.code}-1buc-{tpl.angle_id}"] = final
        if tpl.angle_id in use_in_packs:
            sprites.append(make_sprite(final, tpl.wool_alpha, tpl.label_mask, tpl.label_mask is not None, tpl.angle_id))

    for n in cfg.packs.sizes:
        if n == 1:
            continue
        pack = assemble_pack(sprites, n, canvas_size=cfg.canvas.size, background_rgb=cfg.canvas.background_rgb)
        if pack.count != n:
            reasons.append(f"Pachetul de {n} are {pack.count} gheme.")
        images[f"{art.article_id}-{swatch.code}-{n}buc"] = pack.image

    status = REVIEW if reasons else OK
    out_dir = review_dir if reasons else ok_dir
    # O culoare stă într-un singur loc: curățăm rularea anterioară din ambele.
    _remove_previous(ok_dir)
    _remove_previous(review_dir)

    quality = {"webp": cfg.canvas.webp_quality, "jpg": cfg.canvas.jpg_quality}
    files = []
    for stem, img in images.items():
        for ext in cfg.canvas.export_formats:
            write_image(out_dir / f"{stem}.{ext}", img, quality=quality[ext])
            files.append(f"{stem}.{ext}")
    report = {
        "article": art.article_id,
        "color_code": swatch.code,
        "color_name": swatch.name,
        "yarn_type": yarn.value,
        "status": status,
        "reasons": reasons,
        "source": swatch.path.name,
        "target_hex": target.hex,
        "target_cielab": [round(float(v), 3) for v in target.cielab],
        "white_balance_gains": None if analysis.gains is None else [round(float(g), 4) for g in analysis.gains],
        "qc": qc_metrics,
        "files": files,
        "signature": signature,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    # Raportul se scrie ultimul: dacă rularea se întrerupe, culoarea se reface.
    (out_dir / REPORT_NAME).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return ColorResult(swatch.code, status, out_dir, reasons)


def run_article(
    article_id: str,
    cfg: PipelineConfig,
    segmenter_factory,
    *,
    masters_root: Path,
    input_root: Path,
    output_root: Path,
    codes: list[str] | None = None,
    force: bool = False,
    on_result=None,
) -> list[ColorResult]:
    results: list[ColorResult] = []

    def add(result: ColorResult) -> None:
        results.append(result)
        if on_result:
            on_result(article_id, result)

    swatches, errors = find_swatches(input_root / article_id)
    for message in errors:
        add(ColorResult("-", ERROR, messages=[message]))
    if codes:
        wanted = {c.lower() for c in codes}
        swatches = [s for s in swatches if s.code.lower() in wanted]
        for missing in wanted - {s.code.lower() for s in swatches}:
            add(ColorResult(missing, ERROR, messages=["Nu există mostră cu acest cod."]))
    if not swatches:
        return results
    try:
        article = load_article_templates(masters_root / article_id, cfg)
    except (OSError, ValueError) as exc:
        add(ColorResult("-", ERROR, messages=[str(exc)]))
        return results

    for swatch in swatches:
        try:
            add(process_swatch(swatch, article, segmenter_factory, output_root, cfg, force))
        except Exception as exc:  # o mostră stricată nu oprește lotul
            add(ColorResult(swatch.code, ERROR, messages=[f"{swatch.path.name}: {exc}"]))
    return results


def lazy_segmenter(cfg: PipelineConfig, use_gpu: bool) -> "callable":
    """Încarcă modelul (~900 MB) o singură dată și doar dacă există ceva de procesat."""
    cache: list[Segmenter] = []

    def get() -> Segmenter:
        if not cache:
            cache.append(create_segmenter(cfg.masters.segmentation_model, use_gpu=use_gpu))
        return cache[0]

    return get


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.pipeline", description="input/ -> output/")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="procesează mostrele noi")
    p.add_argument("articol", nargs="?", help="implicit: toate articolele din input/")
    p.add_argument("--cod", nargs="*", help="doar aceste coduri de culoare")
    p.add_argument("--force", action="store_true", help="refă și culorile deja procesate")
    p.add_argument("--cpu", action="store_true", help="forțează CPU")
    args = parser.parse_args(argv)

    cfg = load_pipeline_config()
    console = make_console()
    input_root = PROJECT_ROOT / cfg.paths.input_dir
    articles = [args.articol] if args.articol else sorted(p.name for p in input_root.iterdir() if p.is_dir())
    factory = lazy_segmenter(cfg, cfg.masters.use_gpu and not args.cpu)

    styles = {OK: "[green]OK[/green]", REVIEW: "[yellow]DE VERIFICAT[/yellow]", SKIPPED: "[dim]sărit[/dim]",
              NEEDS_GEMINI: "[cyan]NECESITĂ GEMINI[/cyan]", ERROR: "[red]EROARE[/red]"}

    def show(article_id: str, r: ColorResult) -> None:
        where = f" → {r.output_dir}" if r.output_dir else ""
        console.print(f"{article_id} / {r.code}: {styles[r.status]}{where}", soft_wrap=True)
        for message in r.messages:
            console.print(f"   - {message}", markup=False, soft_wrap=True)

    results: list[ColorResult] = []
    for article_id in articles:
        results += run_article(
            article_id, cfg, factory,
            masters_root=PROJECT_ROOT / cfg.paths.masters_dir,
            input_root=input_root,
            output_root=PROJECT_ROOT / cfg.paths.output_dir,
            codes=args.cod, force=args.force, on_result=show,
        )
    if not results:
        console.print(f"Nimic de procesat în {input_root}.")
        return 0
    counts = {s: sum(r.status == s for r in results) for s in styles}
    console.print("  ".join(f"{styles[s]}: {n}" for s, n in counts.items() if n))
    return 1 if counts[ERROR] else 0


if __name__ == "__main__":
    raise SystemExit(main())
