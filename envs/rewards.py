"""Recompensa del MDP: progreso sobre la fila máxima (decisión D7, sección 4).

    weights = reward_weights(cfg)                     # una vez, en __init__
    events = sim.step(action)
    success = is_success(sim.max_row, events.dead, cfg)
    r = compute_reward(events, success, weights)

Pesos (configs/levels/*.yaml, clave `reward`):

    progress  +0,1  por cada fila que supera la fila máxima del episodio
    success   +1    al llegar a episode.target_row
    death     -1    al morir
    step       0    en cada paso (también en el terminal)

El "no se puede farmear" lo garantiza el simulador: StepEvents.new_rows es el
aumento de max_row, así que retroceder y volver a avanzar no paga nada.

Casos límite de un mismo paso (12 ticks):
    - Fila nueva y muerte a la vez: la fila se paga (se alcanzó) y la muerte
      también resta.
    - Llegar a target_row y morir en el mismo paso NO es éxito: el éxito exige
      seguir vivo, de modo que is_success y death_reason nunca se contradicen.
Con los pesos por defecto, el retorno máximo es 50 x 0,1 + 1 = 6.

La variante escasa (ablación, issue #13) es configs/levels/v1_sparse.yaml:
v1 con progress = 0, es decir, solo +1 por la meta y -1 por morir.
"""

from __future__ import annotations

from sim.config import load_level
from sim.crossing_sim import StepEvents

REWARD_KEYS = ("progress", "success", "death", "step")


def reward_weights(cfg) -> dict[str, float]:
    """Pesos de la recompensa del nivel, validados.

    `cfg` es un LevelConfig o cualquier cosa que acepte load_level. Exige
    exactamente las claves de REWARD_KEYS: LevelConfig.from_dict mezcla
    `reward` con los valores por defecto sin mirar las claves, así que una
    errata como `progres: 0.0` dejaría la recompensa densa sin avisar.
    """
    reward = load_level(cfg).reward
    unknown = set(reward) - set(REWARD_KEYS)
    missing = set(REWARD_KEYS) - set(reward)
    if unknown or missing:
        raise KeyError(
            f"Claves de 'reward' incorrectas: sobran {sorted(unknown)}, faltan {sorted(missing)}. "
            f"Se esperan exactamente {list(REWARD_KEYS)}."
        )
    return {key: float(reward[key]) for key in REWARD_KEYS}


def is_success(max_row: int, dead: bool, cfg) -> bool:
    """Éxito = llegar a episode.target_row sin morir en ese mismo paso."""
    return (not dead) and max_row >= load_level(cfg).episode["target_row"]


def compute_reward(events: StepEvents, success: bool, weights: dict) -> float:
    """Recompensa de un paso a partir de sus eventos y de reward_weights()."""
    r = weights["progress"] * events.new_rows + weights["step"]
    if success:
        r += weights["success"]
    if events.dead:
        r += weights["death"]
    return float(r)
