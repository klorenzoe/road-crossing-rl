"""Secuencias de acciones para la batería de paridad y las demos.

Los tests de paridad comparan cualquier lista de acciones, así que estas
políticas solo tienen que ser reproducibles (con semilla) y llegar a
situaciones interesantes.

ATENCIÓN: no son baselines ni agentes, y no deben aparecer en los
resultados. `survivor` hace trampa: prueba cada acción en una copia del
simulador, así que conoce el futuro. La referencia justa del diseño es la
heurística de la sección 5 (Xabi), que solo usa lo que ve el agente.
"""

from __future__ import annotations

import copy

import numpy as np

from sim import CrossingSim, LevelConfig

# Probabilidad de cada acción en las partidas aleatorias (más "adelante"
# para llegar más lejos): 0 quieto, 1 adelante, 2 atrás, 3 izq., 4 der.
RANDOM_PROBS = [0.25, 0.35, 0.1, 0.15, 0.15]


def random_actions(rng: np.random.Generator, n: int) -> list:
    """n acciones al azar con las probabilidades RANDOM_PROBS."""
    return [int(a) for a in rng.choice(5, size=n, p=RANDOM_PROBS)]


def _survives(sim: CrossingSim, action: int, depth: int) -> bool:
    """¿Sigue vivo tras hacer `action` y luego alguna acción buena durante depth-1 pasos?"""
    clone = copy.deepcopy(sim)
    if clone.step(action).dead:
        return False
    if depth <= 1:
        return True
    return any(_survives(clone, a, depth - 1) for a in (0, 1, 3, 4, 2))


def survivor_actions(
    cfg: LevelConfig,
    seed: int,
    rng: np.random.Generator,
    n: int,
    forward_bias: float = 0.6,
    depth: int = 2,
    target_row: int | None = None,
) -> list:
    """Casi siempre avanza y evita las muertes que ve venir `depth` pasos antes.

    En cada paso ordena las acciones (con probabilidad forward_bias,
    "adelante" la primera; el resto al azar) y elige la primera con la que,
    probada en una copia del simulador, no muere. Para si llega a target_row.
    """
    sim = CrossingSim(cfg, seed)
    actions = []
    for _ in range(n):
        if target_row is not None and sim.max_row >= target_row:
            break
        order = [1] if rng.random() < forward_bias else []
        order += [int(a) for a in rng.permutation([0, 1, 2, 3, 4]) if a not in order]
        chosen = order[0]
        for a in order:
            if _survives(sim, a, depth):
                chosen = a
                break
        actions.append(chosen)
        if sim.step(chosen).dead:
            break
    return actions
