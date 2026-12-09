"""Tests de la recompensa (envs/rewards.py, issue #6).

Casos de compute_reward hechos a mano, validación de los pesos, la variante
escasa v1_sparse y dos comprobaciones con el simulador real: no se puede
farmear y el retorno de un episodio exitoso es exactamente 6 (1 en la escasa).
El issue #8 añadirá lo que dependa de RoadCrossingEnv.
"""

from dataclasses import asdict

import numpy as np
import pytest

from envs.rewards import REWARD_KEYS, compute_reward, is_success, reward_weights
from sim.config import LevelConfig, load_level
from sim.crossing_sim import CrossingSim, StepEvents
from tools.action_policies import survivor_actions

DENSE = {"progress": 0.1, "success": 1.0, "death": -1.0, "step": 0.0}
SPARSE = {**DENSE, "progress": 0.0}
LEVELS = ("v0", "v1", "v2", "v3", "v1_sparse")


def _ev(new_rows=0, dead=False):
    return StepEvents(new_rows, dead, "car" if dead else None, True)


# ----------------------------------------------------------- compute_reward
@pytest.mark.parametrize(
    "events, success, weights, expected",
    [
        (_ev(), False, DENSE, 0.0),  # quieto o lateral
        (_ev(new_rows=1), False, DENSE, 0.1),  # fila nueva
        (_ev(dead=True), False, DENSE, -1.0),  # muerte
        (_ev(new_rows=1, dead=True), False, DENSE, 0.1 - 1.0),  # la fila se paga aunque muera
        (_ev(new_rows=1), True, DENSE, 0.1 + 1.0),  # meta
        (_ev(new_rows=1), False, {**DENSE, "step": -0.01}, 0.1 - 0.01),  # coste por paso
        (_ev(dead=True), False, {**DENSE, "step": -0.01}, -1.0 - 0.01),  # también en el terminal
        (_ev(new_rows=1), False, SPARSE, 0.0),  # escasa: el progreso no paga
        (_ev(new_rows=1), True, SPARSE, 1.0),
        (_ev(new_rows=1, dead=True), False, SPARSE, -1.0),
    ],
)
def test_compute_reward(events, success, weights, expected):
    assert compute_reward(events, success, weights) == pytest.approx(expected)


def test_compute_reward_is_float():
    assert type(compute_reward(_ev(new_rows=1), False, DENSE)) is float


# ----------------------------------------------------------------- is_success
@pytest.mark.parametrize(
    "max_row, dead, expected",
    [(49, False, False), (50, False, True), (51, False, True), (50, True, False)],
)
def test_is_success(max_row, dead, expected):
    assert is_success(max_row, dead, load_level("v1")) is expected


# ------------------------------------------------------------- reward_weights
@pytest.mark.parametrize("level", LEVELS)
def test_reward_weights_levels(level):
    w = reward_weights(level)
    assert tuple(w) == REWARD_KEYS
    assert all(type(v) is float for v in w.values())


@pytest.mark.parametrize(
    "reward",
    [
        {"progres": 0.0},  # errata: se mezclaría en silencio con progress = 0.1
        {"bonus": 1.0},
    ],
)
def test_reward_weights_rejects_unknown_keys(reward):
    with pytest.raises(KeyError):
        reward_weights(LevelConfig.from_dict({"reward": reward}))


def test_reward_weights_rejects_missing_keys():
    cfg = LevelConfig()
    del cfg.reward["death"]
    with pytest.raises(KeyError):
        reward_weights(cfg)


# ------------------------------------------------------------------ v1_sparse
def test_v1_sparse_only_differs_in_reward():
    dense, sparse = asdict(load_level("v1")), asdict(load_level("v1_sparse"))
    for key in ("name", "reward"):
        dense.pop(key), sparse.pop(key)
    assert sparse == dense
    assert reward_weights("v1_sparse") == SPARSE
    assert reward_weights("v1") == DENSE


# ------------------------------------------------ con el simulador de verdad
def _episode_return(cfg, seed, actions):
    sim = CrossingSim(cfg, seed)
    weights = reward_weights(cfg)
    total, success = 0.0, False
    for a in actions:
        events = sim.step(a)
        success = is_success(sim.max_row, events.dead, cfg)
        total += compute_reward(events, success, weights)
        if success or events.dead:
            break
    return total, success, sim


def test_no_farming():
    """Adelante-atrás repetido: solo se paga la primera vez que se pisa la fila 1."""
    cfg = load_level("v0")
    actions = [1, 2] * 5 + [1]  # 0 quieto, 1 adelante, 2 atrás
    total, _, sim = _episode_return(cfg, 0, actions)
    assert not sim.game_over and sim.row == 1  # la semilla 0 lo permite sin morir
    assert total == pytest.approx(0.1)


@pytest.mark.parametrize("seed", [0, 2])  # semillas con las que survivor llega a la meta
def test_successful_episode_return(seed):
    """Retorno exacto de un episodio exitoso: 50 x 0,1 + 1 = 6 (1 en la escasa)."""
    v0 = load_level("v0")
    actions = survivor_actions(v0, seed, np.random.default_rng(seed), 300, target_row=50)
    assert len(actions) <= v0.episode["max_steps"]

    total, success, _ = _episode_return(v0, seed, actions)
    assert success
    assert total == pytest.approx(6.0)

    sparse_v0 = LevelConfig.from_dict({**asdict(v0), "name": "v0_sparse", "reward": SPARSE})
    total, success, _ = _episode_return(sparse_v0, seed, actions)
    assert success
    assert total == pytest.approx(1.0)
