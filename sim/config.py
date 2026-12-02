"""Configuración de un nivel (contrato C3): configs/levels/v0.yaml ... v3.yaml.

Las claves del juego se llaman igual que en DEFAULT_CONFIG de core.js
(camelCase incluido). Así el mismo YAML sirve para el juego del navegador y
para el simulador de Python. `episode` y `reward` solo los usa el entorno de
RL (fase 1); el juego no los conoce.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

LEVELS_DIR = Path(__file__).resolve().parent.parent / "configs" / "levels"


@dataclass
class LevelConfig:
    """Valores por defecto = los de DEFAULT_CONFIG en core.js (el baseline)."""

    name: str = "baseline"

    vehicleSpeedScale: float = 1.0  # multiplica la velocidad de coches y camiones

    # Cámara que avanza sola: si te quedas atrás, mueres
    cameraScroll: bool = False
    cameraSpeed: float = 0.6  # filas por segundo
    cameraGrace: float = 2.0  # segundos antes de empezar a moverse
    cameraDeathRows: float = 5.0  # mueres si quedas tantas filas detrás de su centro

    # Vehículos y cámara aceleran según la fila máxima alcanzada
    speedup: bool = False
    speedupPerRow: float = 0.02  # +2 % por fila
    speedupMax: float = 2.0  # tope del multiplicador

    # Trenes y ríos: fase 2. El simulador todavía no los admite, pero las
    # claves están para que el YAML y core.js no se desincronicen.
    trains: bool = False
    trainProbability: float = 0.15
    trainWarning: float = 1.0
    trainSpeed: float = 900.0
    trainInterval: list = field(default_factory=lambda: [3, 7])
    water: bool = False
    waterProbability: float = 0.2
    logLength: list = field(default_factory=lambda: [2, 4])
    logSpeed: list = field(default_factory=lambda: [60, 90, 120])

    # Ticks que dura la acción "quieto" (12 = 0,2 s, como un salto)
    idleTicks: int = 12

    # Solo para el entorno de RL (fase 1)
    episode: dict = field(default_factory=lambda: {"target_row": 50, "max_steps": 300})
    reward: dict = field(
        default_factory=lambda: {"progress": 0.1, "success": 1.0, "death": -1.0, "step": 0.0}
    )

    def game_dict(self) -> dict:
        """Solo las claves que entiende core.js (se envían a Node en JSON)."""
        d = asdict(self)
        for key in ("name", "episode", "reward"):
            del d[key]
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "LevelConfig":
        """Crea la configuración a partir de un dict (por ejemplo, un YAML leído)."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:  # una errata en el YAML no debe pasar desapercibida
            raise KeyError(f"Claves desconocidas en la configuración: {sorted(unknown)}")
        cfg = cls()
        for key, value in data.items():
            if key in ("episode", "reward"):
                # Se mezclan con los valores por defecto: basta con poner lo que cambia
                value = {**getattr(cfg, key), **(value or {})}
            setattr(cfg, key, value)
        return cfg


def load_level(level) -> LevelConfig:
    """Acepta 'v0'..'v3' (busca en configs/levels/), una ruta a un YAML o un LevelConfig."""
    if isinstance(level, LevelConfig):
        return level
    path = Path(level)
    if not path.suffix:
        path = LEVELS_DIR / f"{level}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("name", path.stem)
    return LevelConfig.from_dict(data)
