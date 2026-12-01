"""Încărcare și validare configurație pentru Pipeline Generative."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline.yaml"


class YarnType(str, Enum):
    """Tipuri de fire și efecte coloristice suportate de pipeline."""

    uni = "uni"
    multicolor = "multicolor"
    degrade = "degrade"
    melanj = "melanj"
    mohair = "mohair"
    chenille = "chenille"
    lurex = "lurex"


class ProjectConfig(BaseModel):
    """Metadate generale ale proiectului."""

    name: str
    runtime: str


class PathsConfig(BaseModel):
    """Căile directoarelor de lucru relative la rădăcina proiectului."""

    masters_dir: str = "masters"
    input_dir: str = "input"
    output_dir: str = "output"
    review_subdir: str = "De_Verificat"


class CanvasConfig(BaseModel):
    """Setări de rezoluție, fundal și export e-commerce."""

    size: int = 2048
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    export_formats: list[Literal["webp", "jpg"]] = Field(default_factory=lambda: ["webp", "jpg"])
    webp_quality: int = 92
    jpg_quality: int = 95


class LabelConfig(BaseModel):
    """Reguli pentru protejarea etichetei și suportul unghiurilor fără etichetă."""

    identical_per_article: bool = True
    allow_unlabeled_angles: bool = True
    feather_px: float = 1.5
    ssim_min: float = 0.995


class PacksConfig(BaseModel):
    """Configurația pachetelor multi-bucată."""

    sizes: list[int] = Field(default_factory=lambda: [1, 2, 3, 5, 10])
    style: str = "marketplace_white_bg"
    mode: str = "modular_deterministic"


class YarnProfileConfig(BaseModel):
    """Parametri de procesare și calibrare per tip de fir."""

    mask_mode: Literal["clean_edge", "soft_alpha"] = "clean_edge"
    oklab_calibration_strength: float = Field(ge=0.0, le=1.0)
    max_delta_e: float = Field(gt=0.0)
    preferred_engine: Literal["local_oklab", "gemini_image", "fal_flux"] = "local_oklab"
    # Textura fină a Master-ului readusă în spațiul perceptual (0 = fizica pură, 1 = ca pe Master).
    detail_strength: float = Field(default=0.0, ge=0.0, le=1.5)


class QCConfig(BaseModel):
    """Setări pentru Controlul Automat al Calității."""

    max_retries: int = Field(default=3, ge=1)
    enable_ai_auditor: bool = True
    max_palette_distance: float = Field(default=8.0, gt=0.0)


class ModelsConfig(BaseModel):
    """Identificatorii modelelor cloud utilizate de pipeline."""

    gemini_qc: str
    gemini_image: str
    gemini_image_fast: str | None = None
    # fal.ai este opțional (dezactivat prin decizia din 2026-12-01).
    fal_recolor: str | None = None
    fal_birefnet: str | None = None
    fal_sam2: str | None = None


class MastersConfig(BaseModel):
    """Extragerea Master Template-ului (Pasul 2b)."""

    segmentation_model: Literal["general", "lite", "matting"] = "general"
    soft_alpha_model: Literal["general", "lite", "matting"] = "matting"  # mohair
    use_gpu: bool = True  # DirectML; cade automat pe CPU
    fill_ratio: float | None = Field(default=0.70, gt=0.1, le=0.95)  # null = doar crop pătrat central
    label_dilate_px: int = Field(default=1, ge=0, le=8)
    label_min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)


class AngleSpec(BaseModel):
    """Specificația unui unghi individual din Master Template-ul unui articol."""

    id: str
    has_label: bool = True
    use_in_packs: bool = False


class ArticleConfig(BaseModel):
    """Configurația per articol salvată în masters/<article_id>/article.yaml."""

    article_id: str
    display_name: str
    default_yarn_type: YarnType = YarnType.uni
    angles: list[AngleSpec] = Field(default_factory=list)
    # Excepții pe culoare, ex. {"117": multicolor} într-o gamă altfel uni.
    color_types: dict[str, YarnType] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """Schema completă a fișierului config/pipeline.yaml."""

    project: ProjectConfig
    paths: PathsConfig
    canvas: CanvasConfig
    label: LabelConfig
    packs: PacksConfig
    masters: MastersConfig = Field(default_factory=MastersConfig)
    yarn_profiles: dict[YarnType, YarnProfileConfig]
    qc: QCConfig
    models: ModelsConfig


def load_pipeline_config(config_path: Path | None = None) -> PipelineConfig:
    """Încarcă .env și validează configurația YAML a pipeline-ului."""
    load_dotenv(PROJECT_ROOT / ".env")
    target_path = config_path or DEFAULT_CONFIG_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Fișierul de configurare lipsește: {target_path}")

    with target_path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)

    return PipelineConfig.model_validate(raw_data)


def get_api_keys() -> dict[str, bool]:
    """Verifică dacă cheile API necesare sunt configurate în mediu fără a expune valorile."""
    load_dotenv(PROJECT_ROOT / ".env")
    return {
        "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "FAL_KEY (opțional)": bool(os.getenv("FAL_KEY", "").strip()),
    }
