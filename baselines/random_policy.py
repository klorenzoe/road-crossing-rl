"""Política aleatoria: el suelo de las comparaciones (sección 5 del diseño)."""

from __future__ import annotations

import numpy as np

from envs.road_crossing import N_ACTIONS


class RandomPolicy:
    """Acción uniforme entre las 5, con la interfaz `predict` de SB3.

    Lleva su propio generador: la misma semilla da la misma secuencia de
    acciones. La secuencia sigue de un episodio a otro; para repetir una
    evaluación hay que crear otra RandomPolicy con la misma semilla.
    """

    def __init__(self, seed: int = 0):
        self._rng = np.random.default_rng(seed)

    def predict(self, obs, state=None, episode_start=None, deterministic: bool = True):
        """`deterministic` se acepta por compatibilidad y se ignora: siempre es aleatoria."""
        return int(self._rng.integers(N_ACTIONS)), None
