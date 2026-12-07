"""Evalúa un modelo ya entrenado en los 50 mapas fijos (lo usa `make eval`).

    python -m training.eval_run --run runs/v3/ppo/seed_100
    python -m training.eval_run --run runs/v3/ppo/seed_100 --maps 10

Lee meta.json para saber qué clase de SB3 cargar y en qué nivel, juega con la
política determinista y escribe eval_final.json en la carpeta de la ejecución.
Si existe evaluate.py (Mauro), usa su evaluate_model; si no, el provisional.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from training.common import EVAL_MAP_SEEDS, algo_class, now_iso, read_json, write_json
from training.evaluation import describe, get_evaluator


def evaluate_run(run: Path, n_maps: int = len(EVAL_MAP_SEEDS), level: str | None = None) -> dict:
    run = Path(run)
    meta = read_json(run / "meta.json")
    model = algo_class(meta["algo"]).load(run / "model.zip", device="cpu")
    level = level or meta["level"]
    evaluator, name = get_evaluator()
    seeds = list(EVAL_MAP_SEEDS[:n_maps])
    metrics = evaluator(model, level, seeds, deterministic=True)
    result = {"level": level, "n_maps": len(seeds), "evaluator": name, "created": now_iso(), **metrics}
    write_json(run / "eval_final.json", result)
    print(f"{run}: {describe(metrics, len(seeds))}")
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="carpeta runs/<version>/<algo>/seed_<n>")
    p.add_argument("--maps", type=int, default=len(EVAL_MAP_SEEDS), help="número de mapas (máx. 50)")
    p.add_argument("--level", default=None, help="evaluar en otro nivel (por defecto, el de entrenamiento)")
    args = p.parse_args(argv)
    evaluate_run(args.run, args.maps, args.level)


if __name__ == "__main__":
    main()
