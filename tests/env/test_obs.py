"""Tests de la observación (envs/obs.py, issue #5).

Lo mínimo para cerrar #5: forma, tipo y rango en v0–v3, y estados C2
hechos a mano para comprobar cada canal y cada extra. El issue #8 ampliará
la batería del entorno.
"""

import json

import numpy as np
import pytest

from envs.obs import GRID_SHAPE, OBS_SIZE, OBS_VERSION, build_obs
from sim.config import load_level
from sim.crossing_sim import CrossingSim

BLOCKED, OCC, SPEED = 0, 1, 2
CENTER = 8  # columna del jugador en la rejilla


def _state(row=3, tile=0, rows=None, t=0, mult=1.0, camera=None):
    """Estado C2 mínimo. Por defecto todas las filas visibles son hierba."""
    by_index = {r["index"]: r for r in (rows or [])}
    return {
        "t": t,
        "player": {"row": row, "tile": tile, "max_row": row},
        "camera": camera or {"enabled": False, "y_rows": float(row), "death_rows": 5},
        "speed_multiplier": mult,
        "rows": [by_index.get(r, {"index": r, "type": "grass"}) for r in range(row - 1, row + 6)],
        "dead": False,
        "death_reason": None,
    }


def _grid(obs):
    return obs[: 7 * 17 * 3].reshape(GRID_SHAPE)


def _extras(obs):
    return obs[7 * 17 * 3 :]


@pytest.fixture
def v1():
    return load_level("v1")


# --------------------------------------------------------- forma y rango


def test_constants():
    assert OBS_VERSION == "grid-7x17x3+4-v1"
    assert GRID_SHAPE == (7, 17, 3)
    assert OBS_SIZE == 361


@pytest.mark.parametrize("level", ["v0", "v1", "v2", "v3"])
def test_shape_dtype_range_random_episodes(level):
    cfg = load_level(level)
    rng = np.random.default_rng(0)
    for seed in range(5):
        sim = CrossingSim(cfg, seed=seed)
        for _ in range(cfg.episode["max_steps"]):
            obs = build_obs(sim.state(), cfg)
            assert obs.shape == (OBS_SIZE,)
            assert obs.dtype == np.float32
            assert np.all(np.isfinite(obs))
            assert obs.min() >= -1.0 and obs.max() <= 1.0
            if sim.game_over:
                break
            # Sesgo hacia adelante para llegar a filas con speedup y cámara
            sim.step(int(rng.choice(5, p=[0.15, 0.55, 0.1, 0.1, 0.1])))


def test_accepts_level_name(v1):
    state = _state()
    np.testing.assert_array_equal(build_obs(state, "v1"), build_obs(state, v1))


def test_pure_on_json_state(v1):
    """El adaptador solo tiene el JSON del navegador, no el simulador."""
    sim = CrossingSim(v1, seed=3)
    for _ in range(5):
        sim.step(1)
    raw = sim.state()
    np.testing.assert_array_equal(build_obs(json.loads(json.dumps(raw)), v1), build_obs(raw, v1))


def test_does_not_mutate_state(v1):
    state = _state(rows=[{"index": 4, "type": "forest", "trees": [1]}])
    before = json.dumps(state, sort_keys=True)
    build_obs(state, v1)
    assert json.dumps(state, sort_keys=True) == before


# --------------------------------------------------------- canal 0: bloqueado


def test_tree_blocks_its_tile(v1):
    obs = build_obs(_state(row=3, tile=0, rows=[{"index": 4, "type": "forest", "trees": [2, -8]}]), v1)
    g = _grid(obs)
    i = 2  # fila 4 = r + 1 -> índice 2 (el índice 0 es r - 1)
    assert g[i, CENTER + 2, BLOCKED] == 1
    assert g[i, CENTER - 8, BLOCKED] == 1
    assert g[i, CENTER, BLOCKED] == 0
    assert g[i, :, BLOCKED].sum() == 2


def test_board_edges_blocked(v1):
    g = _grid(build_obs(_state(tile=8), v1))
    # Casillas absolutas 9..16 (columnas 9..16 de la rejilla) fuera del tablero
    assert np.all(g[:, CENTER + 1 :, BLOCKED] == 1)
    assert np.all(g[:, : CENTER + 1, BLOCKED] == 0)

    g = _grid(build_obs(_state(tile=-8), v1))
    assert np.all(g[:, :CENTER, BLOCKED] == 1)
    assert np.all(g[:, CENTER:, BLOCKED] == 0)


def test_row_minus_one_blocked_at_start(v1):
    g = _grid(build_obs(_state(row=0), v1))
    assert np.all(g[0, :, BLOCKED] == 1)  # fila -1
    assert np.all(g[1:, :, BLOCKED] == 0)


def test_removed_unknown_and_missing_rows_blocked(v1):
    state = _state(
        row=30,
        rows=[
            {"index": 29, "type": "car", "removed": True, "direction": 1, "speed": 125.0, "vehicles": []},
            {"index": 35, "type": "unknown"},
        ],
    )
    state["rows"] = [r for r in state["rows"] if r["index"] != 34]  # falta la fila 34
    g = _grid(build_obs(state, v1))
    assert np.all(g[0, :, BLOCKED] == 1)  # removed
    assert np.all(g[5, :, BLOCKED] == 1)  # falta
    assert np.all(g[6, :, BLOCKED] == 1)  # unknown
    assert np.all(g[1:5, :, BLOCKED] == 0)
    assert np.all(g[0, :, SPEED] == 0)


# --------------------------------------------------------- canal 1: ocupación


def test_car_centered_on_tile(v1):
    # Coche de 60 px centrado en la casilla 2 (x = 84): cubre la casilla 2
    # entera (42 px) y 9 px de cada vecina.
    rows = [{"index": 4, "type": "car", "direction": 1, "speed": 125.0, "vehicles": [{"x": 84.0, "half_len": 30}]}]
    g = _grid(build_obs(_state(row=3, tile=0, rows=rows), v1))
    occ = g[2, :, OCC]
    assert occ[CENTER + 2] == pytest.approx(1.0)
    assert occ[CENTER + 1] == pytest.approx(9 / 42)
    assert occ[CENTER + 3] == pytest.approx(9 / 42)
    assert occ.sum() == pytest.approx(60 / 42)


def test_truck_between_tiles(v1):
    # Camión de 100 px con el centro en el borde entre las casillas 0 y 1
    rows = [{"index": 3, "type": "truck", "direction": -1, "speed": 156.0, "vehicles": [{"x": 21.0, "half_len": 50}]}]
    g = _grid(build_obs(_state(row=3, tile=0, rows=rows), v1))
    occ = g[1, :, OCC]
    assert occ[CENTER] == pytest.approx(1.0)
    assert occ[CENTER + 1] == pytest.approx(1.0)
    assert occ[CENTER - 1] == pytest.approx(8 / 42)
    assert occ[CENTER + 2] == pytest.approx(8 / 42)


def test_occupancy_is_egocentric(v1):
    rows = [{"index": 4, "type": "car", "direction": 1, "speed": 125.0, "vehicles": [{"x": 84.0, "half_len": 30}]}]
    g = _grid(build_obs(_state(row=3, tile=2, rows=rows), v1))
    assert g[2, CENTER, OCC] == pytest.approx(1.0)  # el coche está justo delante


def test_vehicle_off_board_not_counted(v1):
    rows = [{"index": 4, "type": "car", "direction": 1, "speed": 125.0, "vehicles": [{"x": 420.0, "half_len": 30}]}]
    g = _grid(build_obs(_state(row=3, tile=0, rows=rows), v1))
    # Casilla 8 = [315, 357]; el coche ocupa [390, 450]: no la toca
    assert g[2, :, OCC].sum() == 0


# --------------------------------------------------------- canal 2: velocidad


def test_speed_signed_and_scaled(v1):
    rows = [
        {"index": 3, "type": "car", "direction": 1, "speed": 250.0, "vehicles": []},
        {"index": 4, "type": "truck", "direction": -1, "speed": 125.0, "vehicles": []},
        {"index": 5, "type": "forest", "trees": []},
    ]
    g = _grid(build_obs(_state(row=3, tile=0, rows=rows), v1))
    assert np.allclose(g[1, :, SPEED], 0.5)
    assert np.allclose(g[2, :, SPEED], -0.25)
    assert np.all(g[3, :, SPEED] == 0)
    assert np.all(g[0, :, SPEED] == 0)  # hierba


# --------------------------------------------------------- extras


def test_extras_defaults(v1):
    cam, speedup, steps_left, col = _extras(build_obs(_state(tile=0, t=0), v1))
    assert cam == 1.0  # cámara desactivada
    assert speedup == 0.0  # v1 no tiene speedup
    assert steps_left == 1.0
    assert col == 0.0


def test_extra_column(v1):
    assert _extras(build_obs(_state(tile=8), v1))[3] == 1.0
    assert _extras(build_obs(_state(tile=-4), v1))[3] == -0.5


def test_extra_steps_left(v1):
    max_steps = v1.episode["max_steps"]
    assert _extras(build_obs(_state(t=max_steps // 2), v1))[2] == pytest.approx(0.5)
    assert _extras(build_obs(_state(t=max_steps), v1))[2] == 0.0
    assert _extras(build_obs(_state(t=max_steps + 10), v1))[2] == 0.0


def test_extra_speedup():
    v2 = load_level("v2")  # speedupMax = 2
    assert _extras(build_obs(_state(mult=1.0), v2))[1] == 0.0
    assert _extras(build_obs(_state(mult=1.5), v2))[1] == pytest.approx(0.5)
    assert _extras(build_obs(_state(mult=2.0), v2))[1] == pytest.approx(1.0)


def test_extra_camera_margin():
    v3 = load_level("v3")  # cameraDeathRows = 5

    def margin(row, y_rows):
        cam = {"enabled": True, "y_rows": y_rows, "death_rows": 5}
        return _extras(build_obs(_state(row=row, camera=cam), v3))[0]

    assert margin(10, 10.0) == pytest.approx(1.0)  # cámara centrada en el jugador
    assert margin(10, 12.5) == pytest.approx(0.5)
    assert margin(10, 15.0) == pytest.approx(0.0)  # en la línea de muerte
    assert margin(10, 16.0) == 0.0
    assert margin(12, 10.0) == 1.0  # por delante de la cámara: recortado
