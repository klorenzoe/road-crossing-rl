"""Monta la batería de paridad y graba las trazas de referencia con Node.

    python tools/gen_parity.py        # o: make traces

Decide qué partidas se juegan (semillas y acciones), se las pasa a
tools/node_trace.mjs para que las juegue el juego JS y guarda el resultado
en tests/parity/traces/*.jsonl.gz. Las trazas incluyen las acciones y la
configuración, así que los tests solo necesitan esos archivos (no Node).

Hay que volver a ejecutarlo cada vez que se cambie core.js a propósito.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from action_policies import random_actions, survivor_actions  # noqa: E402
from sim import load_level  # noqa: E402

TRACES = ROOT / "tests" / "parity" / "traces"
EDGE_CASES = ROOT / "tests" / "parity" / "edge_cases.json"
NODE_TRACE = ROOT / "tools" / "node_trace.mjs"

LEVELS = ["v0", "v1", "v2", "v3"]
# Semillas del test del generador, incluidos los extremos de 32 bits
RNG_SEEDS = [0, 1, 7, 42, 123456789, 2**31 - 1, 2**31, 2**32 - 1]
MAP_SEEDS = range(100)  # 100 semillas x 200 filas
MAP_ROWS = 200
TRAJ_SEEDS = range(1000, 1050)  # 50 partidas aleatorias de 300 acciones por nivel
TRAJ_ACTIONS = 300
SURVIVOR_SEEDS = range(2000, 2010)  # 10 partidas largas por nivel


def run_node(cases: list, out: Path) -> None:
    """Escribe los casos en un JSON temporal y ejecuta node_trace.mjs con él."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"cases": cases}, fh)
        job = fh.name
    subprocess.run(["node", str(NODE_TRACE), job, str(out)], check=True)
    Path(job).unlink()
    print(f"  {out.relative_to(ROOT)}  ({len(cases)} casos, {out.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    TRACES.mkdir(parents=True, exist_ok=True)
    print("Generando trazas de referencia con core.js:")

    run_node([{"kind": "rng", "seed": s, "n": 1000} for s in RNG_SEEDS], TRACES / "rng.jsonl.gz")

    v1 = load_level("v1").game_dict()
    run_node(
        [{"kind": "map", "cfg": v1, "seed": s, "n_rows": MAP_ROWS} for s in MAP_SEEDS],
        TRACES / "map.jsonl.gz",
    )

    for i, level in enumerate(LEVELS):
        cfg = load_level(level)
        cases = []
        for seed in TRAJ_SEEDS:
            rng = np.random.default_rng([i, seed])
            cases.append({
                "kind": "trajectory", "name": f"{level}-random-{seed}", "level": level,
                "cfg": cfg.game_dict(), "seed": seed,
                "actions": random_actions(rng, TRAJ_ACTIONS),
            })
        for seed in SURVIVOR_SEEDS:
            rng = np.random.default_rng([i, seed])
            cases.append({
                "kind": "trajectory", "name": f"{level}-survivor-{seed}", "level": level,
                "cfg": cfg.game_dict(), "seed": seed,
                "actions": survivor_actions(cfg, seed, rng, TRAJ_ACTIONS),
            })
        run_node(cases, TRACES / f"traj_{level}.jsonl.gz")

    edge = json.loads(EDGE_CASES.read_text(encoding="utf-8"))["cases"]
    run_node(
        [
            {"kind": "trajectory", "name": c["name"], "level": c["level"], "cfg": c["cfg"],
             "seed": c["seed"], "actions": c["actions"], "state_every": 1}
            for c in edge
        ],
        TRACES / "edge.jsonl.gz",
    )


if __name__ == "__main__":
    main()
