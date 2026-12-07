"""Guarda una partida del simulador para verla en el navegador.

    from sim.replay import save_replay
    save_replay("v1", seed=7, actions=[1, 1, 0, 3], path="environment_JS/replays/mi_partida.json")

Después abre http://127.0.0.1:8000/?replay=replays/mi_partida.json (con `make serve`).
Como core.js y sim/ coinciden bit a bit, el navegador muestra exactamente la
misma partida. `expected` guarda cómo terminó en Python, y el navegador lo
comprueba al final.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Union

from .config import LevelConfig, load_level
from .crossing_sim import CrossingSim


def save_replay(
    cfg: Union[str, LevelConfig],
    seed: int,
    actions: Sequence[int],
    path: Union[str, Path],
    label: Optional[str] = None,
) -> dict:
    """Juega las acciones en Python (hasta morir) y guarda el JSON de la repetición."""
    cfg = load_level(cfg)
    sim = CrossingSim(cfg, seed)
    played = []
    for a in actions:
        played.append(int(a))
        if sim.step(a).dead:
            break
    data = {
        "label": label or f"{cfg.name} · semilla {seed}",
        "level": cfg.name,
        "seed": seed,
        "cfg": cfg.game_dict(),
        "actions": played,
        "expected": {
            "steps": sim.steps,
            "row": sim.row,
            "tile": sim.tile,
            "max_row": sim.max_row,
            "dead": sim.game_over,
            "reason": sim.death_reason,
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return data
