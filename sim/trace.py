"""Trazas de paridad (contrato C6) escritas por el simulador de Python.

Una traza es la lista de "fotos" de una partida, una por paso. `replay()`
juega la partida en Python y devuelve las mismas líneas, con las mismas
claves, que `trajectoryCase()` en tools/node_trace.mjs escribe desde el
juego JS. Los tests de paridad comparan las dos listas línea a línea.
"""

from __future__ import annotations

from .config import load_level
from .crossing_sim import CrossingSim
from .hitboxes import TILE_SIZE


def snapshot(sim: CrossingSim, head: dict) -> dict:
    """Foto de un paso. Las claves tienen que coincidir con snapshot() de node_trace.mjs."""
    return {
        **head,
        "t": sim.steps,
        "row": sim.row,
        "tile": sim.tile,
        "x": sim.px,
        "y": sim.py,
        "max_row": sim.max_row,
        "dead": sim.game_over,
        "reason": sim.death_reason,
        "cam_y": sim.cam_y / TILE_SIZE,
        "mult": sim.speed_multiplier(),
        "valid": [bool(v) for v in sim.valid_actions()],
        "vehicles": sim.trace_vehicles(),
    }


def replay(cfg, seed: int, actions, name=None, level=None, state_every: int = 25) -> list:
    """Juega `actions` con esa configuración y semilla, y devuelve la traza.

    La primera línea (t=0) es el estado inicial e incluye la configuración.
    Cada `state_every` pasos, y al morir, la línea lleva también el estado
    crudo completo (C2), para comprobar que ese contrato también coincide.
    """
    cfg = load_level(cfg)
    sim = CrossingSim(cfg, seed)
    head = {"kind": "trajectory", "case": name, "level": level, "seed": seed}

    first = snapshot(sim, head)
    first.update(action=None, moved=False, cfg=cfg.game_dict(), state=sim.state())
    lines = [first]

    for action in actions:
        events = sim.step(action)
        line = snapshot(sim, head)
        line.update(action=action, moved=events.moved, new_rows=events.new_rows)
        if line["t"] % state_every == 0 or events.dead:
            line["state"] = sim.state()
        lines.append(line)
        if events.dead:
            break
    return lines
