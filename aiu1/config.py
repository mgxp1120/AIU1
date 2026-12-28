"""Canonical AIU1 resolution and AI-power profiles."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ResolutionMode:
    name: str
    input_width: int
    input_height: int
    output_width: int = 1920
    output_height: int = 1080


RESOLUTION_MODES: dict[str, ResolutionMode] = {
    "Qualidade": ResolutionMode("Qualidade", 1280, 720),
    "Equilibrado": ResolutionMode("Equilibrado", 960, 540),
    "Desempenho": ResolutionMode("Desempenho", 854, 480),
    "Ultra-desempenho": ResolutionMode("Ultra-desempenho", 640, 360),
}

POWER_LEVELS: tuple[str, ...] = (
    "Desativada",
    "Leve",
    "Equilibrada",
    "Alta",
    "Máxima",
)

ACTIVE_BLOCKS: dict[str, int] = {
    "Desativada": 0,
    "Leve": 2,
    "Equilibrada": 4,
    "Alta": 6,
    "Máxima": 6,
}

if len(RESOLUTION_MODES) != 4 or len(POWER_LEVELS) != 5:
    raise RuntimeError("AIU1 requires exactly three resolution modes and five AI power levels.")
