"""Tests de paridad (subtarea F0.4): el port de Python (sim/) frente al juego JS (core.js).

Cómo funcionan:
  1. tools/node_trace.mjs jugó una serie de partidas con el juego JS y guardó,
     paso a paso, lo que pasaba en traces/*.jsonl.gz (`make traces`).
  2. Estos tests repiten cada partida en Python, con la misma configuración,
     semilla y acciones, y comparan cada paso con lo que guardó JS.

Hay dos niveles de exigencia:
  - test_trajectories: valores discretos exactos (fila, casilla, muerte...) y
    decimales con tolerancia TOL (lo que pide el diseño).
  - test_trajectories_bit_exact: todo idéntico, decimal a decimal. Los dos
    lenguajes usan los mismos dobles IEEE-754 en el mismo orden, así que
    debería salir exacto. Si solo falla este, hay una deriva por redondeo.

Para mirar una traza:  gzip -dc tests/parity/traces/traj_v1.jsonl.gz | head -3
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from sim import LevelConfig, load_level
from sim.debug import DebugSim
from sim.rng import Mulberry32, runtime_seed
from sim.rows import generate_map
from sim.trace import replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TRACES = HERE / "traces"
EDGE_CASES = json.loads((HERE / "edge_cases.json").read_text(encoding="utf-8"))["cases"]
TOL = 1e-6

# Lo que tiene que coincidir exactamente en cada paso
EXACT_KEYS = ("t", "row", "tile", "max_row", "dead", "reason", "valid", "action", "moved", "new_rows")
# Lo que se compara con tolerancia (posiciones en coma flotante)
FLOAT_KEYS = ("x", "y", "cam_y", "mult", "vehicles", "state")


# ---------------------------------------------------------------- ayudantes


@lru_cache(maxsize=None)
def load(name: str) -> list:
    """Lee un archivo de trazas: una lista de dicts, uno por línea."""
    with gzip.open(TRACES / name, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def games(name: str) -> dict:
    """Agrupa las líneas de un archivo de trazas por partida: {nombre: [líneas]}."""
    out: dict = {}
    for line in load(name):
        out.setdefault(line["case"], []).append(line)
    return out


def replay_in_python(js_lines: list, state_every: int = 25) -> list:
    """Repite en Python la partida de una traza JS (configuración en la línea 0)."""
    first = js_lines[0]
    cfg = LevelConfig.from_dict({**first["cfg"], "name": first["level"]})
    actions = [line["action"] for line in js_lines[1:]]
    return replay(cfg, first["seed"], actions, first["case"], first["level"], state_every)


def assert_close(js, py, where: str) -> None:
    """Compara estructuras anidadas: mismas claves y listas; números con tolerancia."""
    if isinstance(js, dict):
        assert isinstance(py, dict) and set(js) == set(py), f"{where}: claves distintas"
        for k in js:
            assert_close(js[k], py[k], f"{where}.{k}")
    elif isinstance(js, list):
        assert isinstance(py, list) and len(js) == len(py), f"{where}: longitudes distintas"
        for i, (a, b) in enumerate(zip(js, py)):
            assert_close(a, b, f"{where}[{i}]")
    elif isinstance(js, (int, float)) and not isinstance(js, bool):
        assert math.isclose(js, py, abs_tol=TOL), f"{where}: JS={js!r} Python={py!r}"
    else:  # bool, str, None
        assert js == py, f"{where}: JS={js!r} Python={py!r}"


def compare(js_lines: list, py_lines: list) -> None:
    """Compara dos trazas paso a paso y dice dónde se separan."""
    for js, py in zip(js_lines, py_lines):
        where = f"{js['case']} paso {js['t']}"
        for k in EXACT_KEYS:
            assert js.get(k) == py.get(k), f"{where}: {k} JS={js.get(k)!r} Python={py.get(k)!r}"
        for k in FLOAT_KEYS:
            assert_close(js.get(k), py.get(k), f"{where}.{k}")
    assert len(js_lines) == len(py_lines), f"{js_lines[0]['case']}: las partidas duran distinto"


# ---------------------------------------------------------------- 1. números aleatorios


def test_mulberry32_bit_exact():
    """Python saca exactamente los mismos números aleatorios que JavaScript."""
    for line in load("rng.jsonl.gz"):
        rand = Mulberry32(line["seed"])
        assert [rand() for _ in line["values"]] == line["values"], f"semilla {line['seed']}"
        assert runtime_seed(line["seed"]) == line["runtime_seed"]
        rand2 = Mulberry32(line["runtime_seed"])
        assert [rand2() for _ in line["runtime_values"]] == line["runtime_values"]


# ---------------------------------------------------------------- 2. determinismo


@pytest.mark.skipif(shutil.which("node") is None, reason="Node no está instalado")
def test_js_is_deterministic(tmp_path):
    """El juego JS, con la misma semilla y las mismas acciones, da lo mismo dos veces."""
    actions = [1, 1, 0, 3, 1, 4, 1, 1, 2, 1] * 10
    cases = [
        {"kind": "trajectory", "name": f"{lvl}-{s}", "level": lvl,
         "cfg": load_level(lvl).game_dict(), "seed": s, "actions": actions}
        for lvl in ("v0", "v3") for s in (5, 6)
    ]
    job = tmp_path / "trabajo.json"
    job.write_text(json.dumps({"cases": cases}))
    command = ["node", str(ROOT / "tools" / "node_trace.mjs"), str(job)]
    first = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    second = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    assert first and first == second


def test_python_is_deterministic():
    actions = [1, 1, 0, 3, 1, 4, 1, 1, 2, 1] * 10
    for level in ("v0", "v3"):
        assert replay(level, 5, actions) == replay(level, 5, actions)


# ---------------------------------------------------------------- 3. mapas


def test_map_generation():
    """100 semillas x 200 filas: mismos tipos, direcciones, velocidades, árboles y coches."""
    cfg = load_level("v1")
    lines = load("map.jsonl.gz")
    assert len(lines) == 100
    for line in lines:
        python_rows = [row.to_json() for row in generate_map(cfg, line["seed"], len(line["rows"]))]
        assert python_rows == line["rows"], f"semilla {line['seed']}: el mapa difiere"


# ---------------------------------------------------------------- 4. partidas


@pytest.mark.parametrize("level", ["v0", "v1", "v2", "v3"])
def test_trajectories(level):
    """60 partidas por nivel (50 aleatorias y 10 largas), comparadas paso a paso."""
    all_games = games(f"traj_{level}.jsonl.gz")
    assert len(all_games) == 60
    for js_lines in all_games.values():
        compare(js_lines, replay_in_python(js_lines))


@pytest.mark.parametrize("name", ["traj_v0", "traj_v1", "traj_v2", "traj_v3", "edge"])
def test_trajectories_bit_exact(name):
    """Más estricto: cada línea idéntica, decimal a decimal."""
    state_every = 1 if name == "edge" else 25
    for js_lines in games(f"{name}.jsonl.gz").values():
        assert js_lines == replay_in_python(js_lines, state_every), js_lines[0]["case"]


def test_battery_reaches_deep_rows():
    """La batería tiene que probar partidas largas, no solo muertes tempranas."""
    for level in ("v0", "v1", "v2", "v3"):
        deepest = max(lines[-1]["max_row"] for lines in games(f"traj_{level}.jsonl.gz").values())
        assert deepest >= 25, f"{level}: la partida más larga solo llega a la fila {deepest}"


# ---------------------------------------------------------------- 5. casos límite


@pytest.mark.parametrize("case", EDGE_CASES, ids=[c["name"] for c in EDGE_CASES])
def test_edge_case(case):
    """Cada caso límite coincide con JS y sigue mostrando la situación para la que se eligió."""
    js_lines = games("edge.jsonl.gz")[case["name"]]
    compare(js_lines, replay_in_python(js_lines, state_every=1))

    # Repetimos la partida con DebugSim para ver cómo terminó
    sim = DebugSim(LevelConfig.from_dict({**case["cfg"], "name": case["level"]}), case["seed"])
    invalid_moves = 0
    for action in case["actions"]:
        if action != 0 and not sim.valid_actions()[action]:
            invalid_moves += 1
        if sim.step(action).dead:
            break

    expect = case["expect"]
    info = sim.death_info or {}
    if "dead" in expect:
        assert sim.game_over == expect["dead"]
    if "reason" in expect:
        assert sim.death_reason == expect["reason"]
    for key, value in expect.get("death_info", {}).items():
        assert info[key] == value, key
    if "max_overlap_x" in expect:
        assert info["overlap_x"] <= expect["max_overlap_x"]
    if "max_ticks_since_wrap" in expect:
        assert 0 <= info["ticks_since_wrap"] <= expect["max_ticks_since_wrap"]
    if "invalid_moves_min" in expect:
        assert invalid_moves >= expect["invalid_moves_min"]
    if "max_row_min" in expect:
        assert sim.max_row >= expect["max_row_min"]
    if "mult_at_end" in expect:
        assert sim.speed_multiplier() == expect["mult_at_end"]
