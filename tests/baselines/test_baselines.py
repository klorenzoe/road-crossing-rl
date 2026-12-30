"""Tests de baselines/ (issue #10): política aleatoria y heurística.

Los casos a mano construyen el estado crudo (contrato C2) y lo pasan por
build_obs, así que la heurística recibe exactamente lo que vería un agente.
"""

import re
from pathlib import Path

import numpy as np
import pytest

import baselines
from baselines import HeuristicPolicy, RandomPolicy
from baselines.heuristic import _Scene
from envs import RoadCrossingEnv
from envs.obs import build_obs
from evaluate import evaluate_model
from sim.config import load_level
from sim.hitboxes import MAX_TILE, MIN_TILE, TILE_SIZE, VEHICLE_HALF
from training.common import TUNING_MAP_SEEDS
from training.evaluation import C5_COLUMNS

IDLE, FORWARD, BACK, LEFT, RIGHT = range(5)
POLICIES = {
    "random": RandomPolicy,
    "heuristic": HeuristicPolicy,
    "heuristic_d4": lambda: HeuristicPolicy(depth=4),
}
DEPTHS = (2, 4)
FAST = 188.0  # px/s


def _obs(rows=(), tile=0, row=3):
    """Observación con el jugador en (row, tile). Las filas que no se dan son hierba."""
    given = {r["index"]: r for r in rows}
    state = {
        "t": 0,
        "player": {"row": row, "tile": tile},
        "speed_multiplier": 1.0,
        "rows": [given.get(r, {"index": r, "type": "grass"}) for r in range(row - 1, row + 6)],
    }
    return build_obs(state, load_level("v1"))


def _lane(index, xs, direction=1, speed=FAST, kind="car"):
    half = VEHICLE_HALF[kind][0]
    vehicles = [{"x": float(x), "half_len": half} for x in xs]
    return {"index": index, "type": kind, "direction": direction, "speed": speed, "vehicles": vehicles}


def _forest(index, trees):
    return {"index": index, "type": "forest", "trees": list(trees)}


def _act(policy, obs):
    return policy.predict(obs, deterministic=True)[0]


# ------------------------------------------------------------------ interfaz


@pytest.mark.parametrize("name", POLICIES)
def test_predict_como_un_modelo_de_sb3(name):
    action, state = POLICIES[name]().predict(_obs(), deterministic=True)
    assert type(action) is int and 0 <= action < 5
    assert state is None


@pytest.mark.parametrize("name", POLICIES)
def test_se_evalua_con_la_misma_funcion_que_los_modelos(name):
    metrics = evaluate_model(POLICIES[name](), "v3", TUNING_MAP_SEEDS[:3])
    assert set(metrics) == set(C5_COLUMNS) - {"step"}


def test_solo_usan_constantes_del_simulador():
    """Las baselines ven la observación y nada más: ni el simulador ni las políticas que hacen trampa."""
    for path in Path(baselines.__file__).parent.glob("*.py"):
        imports = re.findall(r"^\s*(?:from|import)\s+(\S+)", path.read_text(encoding="utf-8"), re.M)
        project = {m for m in imports if m.split(".")[0] in ("sim", "envs", "tools", "training")}
        assert project <= {"sim.hitboxes", "envs.obs", "envs.road_crossing"}, path.name


# ----------------------------------------------------------------- aleatoria


def test_aleatoria_reproducible_y_uniforme():
    def sequence(seed):
        policy = RandomPolicy(seed)
        return [_act(policy, None) for _ in range(5000)]

    first = sequence(7)
    assert first == sequence(7)
    assert first != sequence(8)
    np.testing.assert_allclose(np.bincount(first, minlength=5) / 5000, 0.2, atol=0.03)


# ---------------------------------------------------------------- heurística


def test_depth_invalido():
    with pytest.raises(ValueError):
        HeuristicPolicy(depth=0)


@pytest.mark.parametrize("depth", DEPTHS)
@pytest.mark.parametrize("level", ["v0", "v3"])
def test_nunca_choca_con_arboles_ni_bordes_y_es_determinista(level, depth):
    env, policy = RoadCrossingEnv(level), HeuristicPolicy(depth)
    for seed in TUNING_MAP_SEEDS[:8]:
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            action = _act(policy, obs)
            assert info["action_mask"][action], f"semilla {seed}, paso {env.sim.steps}: acción {action}"
            assert action == _act(HeuristicPolicy(depth), obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated


@pytest.mark.parametrize("depth", DEPTHS)
class TestCasosAMano:
    def test_avanza_con_via_libre(self, depth):
        assert _act(HeuristicPolicy(depth), _obs()) == FORWARD

    def test_espera_si_llega_un_coche_a_la_fila_de_delante(self, depth):
        # A 188 px/s, el morro (-40 px) alcanza al pollo a mitad del salto
        assert _act(HeuristicPolicy(depth), _obs([_lane(4, [-70])])) == IDLE

    def test_avanza_si_el_coche_ya_ha_pasado(self, depth):
        assert _act(HeuristicPolicy(depth), _obs([_lane(4, [70])])) == FORWARD

    @pytest.mark.parametrize("x, speed, expected", [(-60, FAST, RIGHT), (-87, 2 * FAST, BACK)])
    def test_se_aparta_si_lo_van_a_atropellar(self, depth, x, speed, expected):
        # Coche a punto de llegar por su fila y árbol delante: esperar es morir. Un salto lateral son
        # 210 px/s: huye hacia el hueco si el coche va más lento; si no, solo queda retroceder
        obs = _obs([_lane(3, [x], speed=speed), _forest(4, [0])])
        assert _act(HeuristicPolicy(depth), obs) == expected

    @pytest.mark.parametrize("trees, expected", [([0, 1, 2], LEFT), ([-2, -1, 0], RIGHT)])
    def test_rodea_los_arboles_por_el_hueco_mas_cercano(self, depth, trees, expected):
        assert _act(HeuristicPolicy(depth), _obs([_forest(4, trees)])) == expected

    def test_retrocede_para_salir_de_un_callejon(self, depth):
        obs = _obs([_forest(3, [-1, 1]), _forest(4, [0])])
        assert _act(HeuristicPolicy(depth), obs) == BACK


def test_no_se_atasca_ante_un_arbol():
    """Semilla 3 de v0: «siempre adelante» se queda 300 pasos en la fila 0 (ver tests/env)."""
    metrics = evaluate_model(HeuristicPolicy(), "v0", [3])
    assert metrics["timeout"] == 0
    assert metrics["mean_max_row"] > 1


def test_reconstruye_los_vehiculos_desde_la_ocupacion():
    """Ningún vehículo visible queda fuera de los intervalos, y los aislados son exactos."""
    env, policy = RoadCrossingEnv("v3"), HeuristicPolicy()
    exact = 0
    for seed in TUNING_MAP_SEEDS[:8]:
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            scene, state = _Scene(obs), env.sim.state()
            tile = state["player"]["tile"]
            low = (max(MIN_TILE, tile - 8) - 0.5) * TILE_SIZE  # bordes de lo visible
            high = (min(MAX_TILE, tile + 8) + 0.5) * TILE_SIZE
            for row, intervals, speed in zip(state["rows"], scene.vehicles, scene.speeds):
                if "vehicles" not in row:
                    assert intervals == []
                    continue
                assert speed == pytest.approx(row["direction"] * row["speed"], abs=1e-3)
                for v in row["vehicles"]:
                    left, right = v["x"] - v["half_len"], v["x"] + v["half_len"]
                    if left <= low or right >= high:
                        continue  # no se ve entero
                    left, right = left - tile * TILE_SIZE, right - tile * TILE_SIZE
                    around = [i for i in intervals if i[0] <= left + 0.01 and i[1] >= right - 0.01]
                    assert len(around) == 1
                    exact += around[0] == pytest.approx((left, right), abs=0.01)
            obs, _, terminated, truncated, _ = env.step(_act(policy, obs))
            done = terminated or truncated
    assert exact > 100
