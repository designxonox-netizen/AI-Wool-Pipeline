"""Script de verificare a mediului local, dependențelor și configurației."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from src.console import make_console
from rich.table import Table

from src.config import PROJECT_ROOT, get_api_keys, load_pipeline_config

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("cv2", "opencv-python"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("skimage", "scikit-image"),
    ("yaml", "PyYAML"),
    ("pydantic", "pydantic"),
    ("google.genai", "google-genai"),
    ("httpx", "httpx"),
    ("watchdog", "watchdog"),
    ("onnxruntime", "onnxruntime-directml"),
]

# Opționale: lipsa lor nu e eroare (fal.ai e dezactivat prin decizia din 2026-12-01).
OPTIONAL_PACKAGES: list[tuple[str, str]] = [
    ("fal_client", "fal-client"),
]


def main() -> int:
    """Rulează diagnosticul complet și afișează raportul în terminal."""
    console = make_console()
    has_errors = False

    table = Table(title="Diagnostic Mediu — Pipeline Generative", show_lines=False)
    table.add_column("Componentă", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Detalii", style="dim")

    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    table.add_row("Python", "[green]OK[/green]", f"v{py_version} ({sys.executable})")

    for import_name, package_label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "instalat")
            table.add_row(f"Pachet: {package_label}", "[green]OK[/green]", str(version))
        except Exception as exc:  # pragma: no cover - diagnostic runtime
            has_errors = True
            table.add_row(f"Pachet: {package_label}", "[red]EROARE[/red]", str(exc))

    for import_name, package_label in OPTIONAL_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            table.add_row(f"Opțional: {package_label}", "[green]OK[/green]", str(getattr(mod, "__version__", "instalat")))
        except Exception:
            table.add_row(f"Opțional: {package_label}", "[yellow]Neinstalat[/yellow]", "nu e necesar acum")

    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        if "DmlExecutionProvider" in providers:
            table.add_row("ONNX Runtime: GPU", "[green]DirectML[/green]", ", ".join(providers))
        else:
            table.add_row("ONNX Runtime: GPU", "[yellow]Doar CPU[/yellow]", "BiRefNet merge și pe CPU (~11 s/unghi)")
    except Exception:
        pass

    from src.segment import BIREFNET_MODELS, model_path

    for name in BIREFNET_MODELS:
        path = model_path(name)
        if path.exists():
            table.add_row(f"Model BiRefNet: {name}", "[green]OK[/green]", f"{path.stat().st_size >> 20} MB")
        elif name == "general":
            table.add_row(f"Model BiRefNet: {name}", "[yellow]Lipsă[/yellow]", "python -m src.segment --download general (se descarcă și automat)")

    try:
        cfg = load_pipeline_config()
        table.add_row(
            "Config: pipeline.yaml",
            "[green]OK[/green]",
            f"{len(cfg.yarn_profiles)} profiluri fire, canvas {cfg.canvas.size}px",
        )
        folder_names = [cfg.paths.masters_dir, cfg.paths.input_dir, cfg.paths.output_dir]
    except Exception as exc:
        has_errors = True
        table.add_row("Config: pipeline.yaml", "[red]EROARE[/red]", str(exc))
        folder_names = ["masters", "input", "output"]

    for folder_name in folder_names:
        folder_path: Path = PROJECT_ROOT / folder_name
        if folder_path.is_dir():
            table.add_row(f"Folder: {folder_name}/", "[green]OK[/green]", str(folder_path))
        else:
            has_errors = True
            table.add_row(f"Folder: {folder_name}/", "[red]LIPSĂ[/red]", str(folder_path))

    api_keys = get_api_keys()
    for key_name, is_present in api_keys.items():
        if is_present:
            table.add_row(f"Cheie API: {key_name}", "[green]Configurată[/green]", "Setată în .env")
        else:
            table.add_row(
                f"Cheie API: {key_name}",
                "[yellow]Lipsă[/yellow]",
                "Adaugă cheia în fișierul .env",
            )

    console.print(table)
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
