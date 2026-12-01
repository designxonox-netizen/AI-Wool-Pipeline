"""Demo local ($0, fără API): Master sintetic -> culori noi -> pachete -> QC.

Rulare:  python -m src.demo
Rezultat: output/demo/ (pozele finale + `planșa_demo.jpg` + raport QC în terminal).
"""

from __future__ import annotations

import numpy as np
from src.console import make_console
from rich.table import Table

from src.color import oklab_to_srgb, srgb_to_cielab
from src.config import PROJECT_ROOT, load_pipeline_config
from src.imageio_utils import to_uint8, write_image
from src.packs import assemble_pack, make_sprite
from src.qc import run_qc
from src.recolor import hex_to_oklab, recolor_local
from src.synthetic import make_master

COLORS = {
    "001_verde_smarald": "#1f6b4a",
    "002_rosu_carmin": "#b0122b",
    "003_negru": "#1c1c1c",
    "004_alb_lapte": "#f4f1ea",
    "005_roz_pudra": "#e9a3c9",
}


def main(size: int = 768) -> int:
    cfg = load_pipeline_config()
    profile = cfg.yarn_profiles["uni"]
    out_dir = PROJECT_ROOT / cfg.paths.output_dir / "demo"
    console = make_console()

    angles = {
        "frontal": make_master(size, has_label=True),
        "semiprofil": make_master(size, has_label=True, angle_deg=-15, seed=1),
        "lateral_fara_eticheta": make_master(size, has_label=False, angle_deg=-50, seed=2),
    }

    table = Table(title="QC demo (recolorare locală OKLab, articol sintetic)")
    for col in ("Culoare", "Unghi", "ΔE00", "Etichetă px schimbați", "Fundal px schimbați", "Status"):
        table.add_column(col)

    sheet_rows = []
    for code, hex_color in COLORS.items():
        target = hex_to_oklab(hex_color)
        target_lab = srgb_to_cielab(oklab_to_srgb(target))
        sprites, row = [], []
        for angle_id, m in angles.items():
            final = recolor_local(m.image, m.wool_alpha, m.label_mask, target, profile.oklab_calibration_strength, cfg.label.feather_px)
            rep = run_qc(to_uint8(m.image), final, m.wool_alpha, m.label_mask, target_cielab=target_lab, max_delta_e=profile.max_delta_e)
            table.add_row(
                code,
                angle_id,
                f"{rep.metrics['delta_e00']:.2f}",
                str(rep.metrics.get("label_changed_px", "—")),
                str(rep.metrics["background_changed_px"]),
                "[green]OK[/green]" if rep.passed else f"[red]{'; '.join(rep.failures)}[/red]",
            )
            write_image(out_dir / f"sintetic-{code}-1buc-{angle_id}.jpg", final)
            sprites.append(make_sprite(final, m.wool_alpha, m.label_mask, m.has_label, angle_id))
            row.append(final)

        for n in cfg.packs.sizes[1:]:
            pack = assemble_pack(sprites, n, canvas_size=size)
            assert pack.count == n
            write_image(out_dir / f"sintetic-{code}-{n}buc.jpg", pack.image)
            row.append(pack.image)
        sheet_rows.append(np.concatenate(row, axis=1))

    master_row = [to_uint8(m.image) for m in angles.values()]
    master_row += [np.full_like(master_row[0], 255)] * (len(sheet_rows[0][0]) // size - len(master_row))
    sheet = np.concatenate([np.concatenate(master_row, axis=1)] + sheet_rows, axis=0)
    small = sheet[::3, ::3]
    write_image(out_dir / "plansa_demo.jpg", small, quality=90)

    console.print(table)
    console.print(f"Rezultate în: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
