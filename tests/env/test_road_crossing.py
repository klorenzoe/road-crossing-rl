"""Tests del entorno completo (envs/road_crossing.py, issue #8).

La observación y la recompensa como funciones ya se prueban en test_obs.py y
test_rewards.py. Aquí se prueba RoadCrossingEnv de punta a punta: check_env,
el contrato C1 (info, obs_version, registro), semillas y determinismo, la
recompensa que devuelve step(), el fin de episodio y la máscara de acciones.

Las semillas concretas salen de recorrer v0 con "siempre adelante" (ver cada
test). Si un cambio en sim/ las invalida, el test falla con un mensaje que lo
dice, en lugar de saltarse.
"""

import json
import warnings
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import pytest

from envs import LEVELS, OBS_SIZE, OBS_VERSION, RoadCrossingEnv, reward_weights
from envs.obs import GRID_SHAPE
from sim.config import LEVELS_DIR, LevelConfig, load_level
from sim.crossing_sim import CrossingSim
from tools.action_policies import survivor_actions
from tools.check_envs import all_levels, check_level

IDLE, FORWARD, BACK, LEFT, RIGHT = range(5)
INFO_KEYS = {"max_row", "is_success", "death_reason", "action_mask", "speed_multiplier"}
BLOCKED, CENTER = 0, 8  # canal "bloqueado" y columna del jugador en la rejilla

# Semillas de v0 con "siempre adelante" (buscadas al escribir estos tests)
STUCK_SEED = 3  # árbol justo delante en la fila 1: trunca a 300 sin moverse
CAR_SEED = 2  # muere atropellado por un coche
TRUCK_SEED = 10  # muere atropellado por un camión en el primer salto
GOAL_SEEDS = (0, 2)  # semillas con las que survivor_actions llega a la meta


def _run(env, actions, seed):
    """Juega `actions` desde reset(seed) hasta que acaben o termine el episodio."""
    obs, info = env.reset(seed=seed)
    steps = [(obs, None, False, False, info)]
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
        steps.append((obs, reward, terminated, truncated, info))
        if terminated or truncated:
            break
    return steps


def _until_done(env, action, seed):
    """Repite `action` hasta el final del episodio. Devuelve (pasos, último step)."""
    env.reset(seed=seed)
    n = 0
    while True:
        out = env.step(action)
        n += 1
        if out[2] or out[3]:
            return n, out


def _goal_actions(seed):
    v0 = load_level("v0")
    actions = survivor_actions(v0, seed, np.random.default_rng(seed), 300, target_row=50)
    assert len(actions) <= v0.episode["max_steps"], f"survivor ya no llega a la meta con la semilla {seed}"
    return actions


def _with(level, **changes):
    """Copia de un nivel con algunas claves cambiadas (p. ej. episode o reward)."""
    cfg = asdict(load_level(level))
    cfg.update(changes)
    return LevelConfig.from_dict(cfg)


# ----------------------------------------------------------------- check_env


@pytest.mark.parametrize("level", all_levels())
def test_check_env(level):
    """check_env de SB3 y de Gymnasium, con los avisos contando como fallo (#19)."""
    assert check_level(level) == {"SB3": None, "Gymnasium": None}


# ------------------------------------------------------- contrato C1, registro


@pytest.mark.parametrize("level", LEVELS)
def test_registered_ids(level):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # p. ej. "out of date" con RoadCrossing-v0..v3
        env = gym.make(f"RoadCrossing{level.upper()}-v0")
        env.reset(seed=0)
        env.step(IDLE)
    assert env.unwrapped.cfg.name == level
    env.close()


def test_level_as_name_path_or_config():
    by_name = RoadCrossingEnv(level="v2")
    by_path = RoadCrossingEnv(level=str(LEVELS_DIR / "v2.yaml"))
    by_cfg = RoadCrossingEnv(level=load_level("v2"))
    assert asdict(by_name.cfg) == asdict(by_path.cfg) == asdict(by_cfg.cfg)


def test_spaces_and_obs_version():
    env = RoadCrossingEnv(level="v0")
    assert RoadCrossingEnv.obs_version == env.obs_version == OBS_VERSION == "grid-7x17x3+4-v1"
    assert env.action_space == gym.spaces.Discrete(5)
    assert env.observation_space.shape == (OBS_SIZE,)
    assert env.observation_space.dtype == np.float32


def _assert_info(info):
    assert set(info) == INFO_KEYS
    assert type(info["max_row"]) is int
    assert type(info["is_success"]) is bool
    assert info["death_reason"] in (None, "car", "truck", "camera")
    assert info["action_mask"].dtype == bool and info["action_mask"].shape == (5,)
    assert type(info["speed_multiplier"]) is float


@pytest.mark.parametrize("level", LEVELS)
def test_info_contract(level):
    env = RoadCrossingEnv(level=level)
    rng = np.random.default_rng(1)
    for _obs, _r, _te, _tr, info in _run(env, rng.integers(0, 5, 300), seed=1):
        _assert_info(info)
    obs, info = env.reset(seed=1)
    assert info["max_row"] == 0 and info["is_success"] is False and info["death_reason"] is None
    assert info["speed_multiplier"] == 1.0


def test_render_ansi():
    env = RoadCrossingEnv(level="v0", render_mode="ansi")
    env.reset(seed=0)
    frame = env.render()
    assert isinstance(frame, str) and frame
    assert RoadCrossingEnv(level="v0").render() is None
    with pytest.raises(ValueError):
        RoadCrossingEnv(level="v0", render_mode="human")


# ----------------------------------------------------- semillas y determinismo


@pytest.mark.parametrize("level", LEVELS)
def test_reset_seed_is_the_map_seed(level):
    """reset(seed=s) da el mapa de la semilla s, el mismo que el juego y tools/."""
    env = RoadCrossingEnv(level=level)
    for seed in (0, 42, 10_000):
        env.reset(seed=seed)
        assert env.sim.state() == CrossingSim(load_level(level), seed).state()


@pytest.mark.parametrize("level", LEVELS)
def test_same_seed_same_actions_same_episode(level):
    actions = np.random.default_rng(7).integers(0, 5, 300)
    a = _run(RoadCrossingEnv(level=level), actions, seed=123)
    b = _run(RoadCrossingEnv(level=level), actions, seed=123)
    assert len(a) == len(b)
    for (obs_a, r_a, te_a, tr_a, info_a), (obs_b, r_b, te_b, tr_b, info_b) in zip(a, b):
        np.testing.assert_array_equal(obs_a, obs_b)
        assert (r_a, te_a, tr_a) == (r_b, te_b, tr_b)
        np.testing.assert_array_equal(info_a.pop("action_mask"), info_b.pop("action_mask"))
        assert info_a == info_b


def test_different_seeds_different_maps():
    env = RoadCrossingEnv(level="v1")
    maps = set()
    for seed in range(20):
        env.reset(seed=seed)
        maps.add(json.dumps(env.sim.state(ahead=20)["rows"]))
    assert len(maps) == 20


def test_unseeded_reset_is_random_but_reproducible():
    """Sin semilla, cada reset() saca un mapa de np_random: distinto, pero repetible."""

    def map_seeds(env):
        env.reset(seed=5)
        seeds = []
        for _ in range(5):
            env.reset()
            seeds.append(env.sim.seed)
        return seeds

    first, second = map_seeds(RoadCrossingEnv(level="v0")), map_seeds(RoadCrossingEnv(level="v0"))
    assert first == second
    assert len(set(first)) == 5


# --------------------------------------------------- recompensa desde el entorno


@pytest.mark.parametrize("level", (*LEVELS, "v1_sparse"))
def test_step_reward_matches_events(level):
    """Recompensa reconstruida desde info: progreso por fila nueva, meta, muerte, paso."""
    env = RoadCrossingEnv(level=level)
    w = reward_weights(level)
    rng = np.random.default_rng(3)
    for seed in range(3):
        steps = _run(env, rng.choice(5, 300, p=[0.1, 0.6, 0.1, 0.1, 0.1]), seed=seed)
        for (_, _, _, _, before), (_, reward, terminated, _, info) in zip(steps, steps[1:]):
            new_rows = info["max_row"] - before["max_row"]
            dead = info["death_reason"] is not None
            expected = w["progress"] * new_rows + w["success"] * info["is_success"] + w["death"] * dead + w["step"]
            assert reward == pytest.approx(expected)
            assert type(reward) is float


def test_no_farming_through_env():
    """Adelante-atrás repetido solo paga la primera vez que se pisa la fila 1."""
    env = RoadCrossingEnv(level="v0")
    steps = _run(env, [FORWARD, BACK] * 5 + [FORWARD], seed=0)
    assert not (steps[-1][2] or steps[-1][3]) and env.sim.row == 1  # la semilla 0 lo permite
    assert sum(s[1] for s in steps[1:]) == pytest.approx(0.1)


@pytest.mark.parametrize("seed", GOAL_SEEDS)
def test_successful_episode_return(seed):
    """Retorno de un episodio exitoso vía step(): 50 x 0,1 + 1 = 6 (1 con la escasa)."""
    actions = _goal_actions(seed)
    dense = _run(RoadCrossingEnv(level="v0"), actions, seed=seed)
    sparse = _run(RoadCrossingEnv(level=_with("v0", reward={**load_level("v0").reward, "progress": 0.0})), actions, seed)
    for steps, expected in ((dense, 6.0), (sparse, 1.0)):
        assert steps[-1][4]["is_success"]
        assert sum(s[1] for s in steps[1:]) == pytest.approx(expected)


def test_v1_sparse_only_changes_reward():
    """Mismas acciones en v1 y v1_sparse: todo igual salvo los 0,1 por fila."""
    actions = np.random.default_rng(0).choice(5, 300, p=[0.1, 0.6, 0.1, 0.1, 0.1])
    dense = _run(RoadCrossingEnv(level="v1"), actions, seed=4)
    sparse = _run(RoadCrossingEnv(level="v1_sparse"), actions, seed=4)
    assert len(dense) == len(sparse)
    assert dense[-1][4]["max_row"] > 0, "la semilla 4 debería avanzar alguna fila"
    for (obs_d, r_d, te_d, tr_d, info_d), (obs_s, r_s, te_s, tr_s, info_s), before in zip(
        dense[1:], sparse[1:], dense
    ):
        np.testing.assert_array_equal(obs_d, obs_s)
        assert (te_d, tr_d, info_d["max_row"]) == (te_s, tr_s, info_s["max_row"])
        assert r_d - r_s == pytest.approx(0.1 * (info_d["max_row"] - before[4]["max_row"]))


# ------------------------------------------------------------ fin de episodio


@pytest.mark.parametrize("seed, reason", [(CAR_SEED, "car"), (TRUCK_SEED, "truck")])
def test_death_terminates(seed, reason):
    env = RoadCrossingEnv(level="v0")
    _, (_, reward, terminated, truncated, info) = _until_done(env, FORWARD, seed)
    assert (terminated, truncated) == (True, False)
    assert info["death_reason"] == reason, f"la semilla {seed} ya no muere por {reason}"
    assert info["is_success"] is False
    assert reward < 0
    assert info["action_mask"].tolist() == [True, False, False, False, False]  # muerto: solo quieto


def test_camera_death_terminates():
    """En v3 la cámara avanza sola: quedarse quieto acaba muriendo por la cámara."""
    env = RoadCrossingEnv(level="v3")
    n, (_, reward, terminated, truncated, info) = _until_done(env, IDLE, seed=0)
    assert (terminated, truncated, info["death_reason"]) == (True, False, "camera")
    assert n < env.cfg.episode["max_steps"]
    assert reward == pytest.approx(-1.0)


@pytest.mark.parametrize("seed", GOAL_SEEDS)
def test_goal_terminates_with_success(seed):
    env = RoadCrossingEnv(level="v0")
    *_, (_, _, terminated, truncated, info) = _run(env, _goal_actions(seed), seed)
    assert (terminated, truncated) == (True, False)
    assert info["is_success"] is True and info["death_reason"] is None
    assert info["max_row"] >= env.cfg.episode["target_row"]


def test_idle_truncates_at_max_steps_without_penalty():
    env = RoadCrossingEnv(level="v0")  # sin cámara: quedarse en la fila 0 es seguro
    env.reset(seed=0)
    for t in range(1, 301):
        _, reward, terminated, truncated, info = env.step(IDLE)
        assert reward == 0.0 and not terminated
        assert truncated is (t == 300)
    assert info["is_success"] is False and info["death_reason"] is None


def test_stuck_behind_tree_truncates():
    """Caso de #7: "siempre adelante" se atasca delante de un árbol y trunca."""
    env = RoadCrossingEnv(level="v0")
    n, (_, _, terminated, truncated, info) = _until_done(env, FORWARD, STUCK_SEED)
    assert (n, terminated, truncated) == (300, False, True), f"la semilla {STUCK_SEED} ya no se atasca"
    assert info["is_success"] is False


def test_terminated_wins_over_truncated():
    """Si la meta llega justo en el último paso permitido, es terminated (y éxito)."""
    seed = GOAL_SEEDS[0]
    actions = _goal_actions(seed)
    env = RoadCrossingEnv(level=_with("v0", episode={"target_row": 50, "max_steps": len(actions)}))
    steps = _run(env, actions, seed)
    _, _, terminated, truncated, info = steps[-1]
    assert len(steps) - 1 == len(actions) == env.sim.steps
    assert (terminated, truncated, info["is_success"]) == (True, False, True)


def test_step_requires_reset():
    env = RoadCrossingEnv(level="v0")
    with pytest.raises(RuntimeError):
        env.step(IDLE)  # nunca se llamó a reset()

    _until_done(env, FORWARD, CAR_SEED)
    with pytest.raises(RuntimeError):
        env.step(IDLE)  # el episodio ya terminó

    env.reset(seed=0)
    env.step(IDLE)  # tras reset() vuelve a funcionar


# ------------------------------------------------------------------- máscara


@pytest.mark.parametrize("level", LEVELS)
def test_mask_consistent_and_masked_actions_are_idle(level):
    """action_masks() == info["action_mask"] == sim.valid_actions(), y una acción
    enmascarada no mueve al jugador (el simulador la trata como "quieto")."""
    env = RoadCrossingEnv(level=level)
    rng = np.random.default_rng(11)
    for seed in range(3):
        _, info = env.reset(seed=seed)
        for _ in range(300):
            mask = env.action_masks()
            assert mask.dtype == bool and mask.shape == (5,) and mask[IDLE]
            np.testing.assert_array_equal(mask, info["action_mask"])
            np.testing.assert_array_equal(mask, env.sim.valid_actions())

            action = int(rng.integers(0, 5))
            before = (env.sim.row, env.sim.tile)
            _, _, terminated, truncated, info = env.step(action)
            if not mask[action]:
                assert (env.sim.row, env.sim.tile) == before
            if terminated or truncated:
                break


def test_mask_row_minus_one():
    _, info = RoadCrossingEnv(level="v0").reset(seed=0)
    assert info["action_mask"].tolist() == [True, True, False, True, True]  # no se puede ir a la fila -1


@pytest.mark.parametrize("action, edge", [(LEFT, -8), (RIGHT, 8)])
def test_mask_board_edge(action, edge):
    env = RoadCrossingEnv(level="v0")
    env.reset(seed=0)  # la fila 0 es hierba sin árboles: se llega al borde
    for _ in range(9):  # uno más de los necesarios: el último es inválido
        env.step(action)
    assert env.sim.tile == edge
    mask = env.action_masks()
    assert not mask[action]
    assert mask[LEFT + RIGHT - action]  # hacia dentro sí


def test_mask_tree_ahead_matches_obs():
    """Árbol justo delante: adelante enmascarada y la casilla bloqueada en la obs."""
    env = RoadCrossingEnv(level="v0")
    env.reset(seed=STUCK_SEED)
    obs, _, _, _, info = env.step(FORWARD)
    assert (env.sim.row, env.sim.tile) == (0, 0), f"la semilla {STUCK_SEED} ya no tiene un árbol delante"
    assert not info["action_mask"][FORWARD]
    grid = obs[: np.prod(GRID_SHAPE)].reshape(GRID_SHAPE)
    assert grid[2, CENTER, BLOCKED] == 1  # índice 2 = fila r + 1
