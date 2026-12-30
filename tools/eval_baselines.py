"""Cifras oficiales de las baselines (#11): v0-v3, mapas 10.000-10.049.

    python tools/eval_baselines.py                    # las tres políticas en v0-v3
    python tools/eval_baselines.py --levels v0 v1     # solo esos niveles

Escribe runs/<nivel>/<política>/seed_0/eval_final.json con las mismas claves que
`evaluate.py --run`, así que analysis/ lo lee como una ejecución más. Añade
`max_success_len`: pasos del éxito más lento (None si no hay éxitos), para
comprobar si max_steps deja margen.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines import HeuristicPolicy, RandomPolicy  # noqa: E402
from evaluate import evaluate_model  # noqa: E402
from training.common import EVAL_MAP_SEEDS, fmt_dec, now_iso, run_dir, write_json  # noqa: E402

LEVELS = ("v0", "v1", "v2", "v3")
SEED = 0  # solo la usa la aleatoria; las heurísticas son deterministas
POLICIES = {
    "random": lambda: RandomPolicy(seed=SEED),
    "heuristic": lambda: HeuristicPolicy(depth=2),  # el listón oficial
    "heuristic_d4": lambda: HeuristicPolicy(depth=4),
}


def evaluate_policy(policy, level: str, map_seeds: Sequence[int]) -> dict:
    """evaluate_model mapa a mapa: mismas métricas, más la duración del éxito más lento."""
    rows = [evaluate_model(policy, level, [seed]) for seed in map_seeds]
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    success_lens = [int(row["mean_len"]) for row in rows if row["success_rate"] == 1.0]
    return {**metrics, "max_success_len": max(success_lens, default=None)}


def write_baseline(name: str, level: str, map_seeds: Sequence[int] = EVAL_MAP_SEEDS, root: Path | None = None) -> dict:
    metrics = evaluate_policy(POLICIES[name](), level, map_seeds)
    result = {"level": level, "n_maps": len(map_seeds), "created": now_iso(), **metrics}
    out = run_dir(level, name, SEED, root)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "eval_final.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Cifras oficiales de las baselines en los 50 mapas fijos")
    parser.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    args = parser.parse_args()

    def pct(value: float) -> str:
        return f"{fmt_dec(100 * value)} %"

    print("nivel  política      éxito    fila máx.  coche    camión   cámara   timeout  pasos  éxito más lento")
    for level in args.levels:
        for name in POLICIES:
            r = write_baseline(name, level)
            slowest = "-" if r["max_success_len"] is None else f"{r['max_success_len']} pasos"
            print(
                f"{level:<6} {name:<13} {pct(r['success_rate']):<8} {fmt_dec(r['mean_max_row']):<10} "
                f"{pct(r['death_car']):<8} {pct(r['death_truck']):<8} {pct(r['death_camera']):<8} "
                f"{pct(r['timeout']):<8} {fmt_dec(r['mean_len']):<6} {slowest}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
