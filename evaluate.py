"""Evaluación oficial de modelos en los 50 mapas fijos del proyecto.

Este módulo expone ``evaluate_model`` con la firma requerida por el callback
de entrenamiento. Puede usarse directamente desde un script o mediante
``training.eval_run``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from training.common import EVAL_MAP_SEEDS, algo_class, now_iso, read_json, write_json


def evaluate_model(model, level: str, map_seeds: Sequence[int], deterministic: bool = True) -> dict:
    """Evalúa una política determinista en una lista fija de mapas.

    Returns:
        Diccionario con las columnas C5 excepto ``step``.
    """
    from training.common import make_env

    env = make_env(level)
    base = env.unwrapped
    needs_masks = type(model).__name__ == "MaskablePPO" and hasattr(base, "action_masks")
    successes: list[bool] = []
    max_rows: list[float] = []
    returns: list[float] = []
    lengths: list[int] = []
    deaths = {"death_car": 0, "death_truck": 0, "death_camera": 0}
    timeout_count = 0

    try:
        for map_seed in map_seeds:
            obs, _ = env.reset(seed=int(map_seed))
            episode_return = 0.0
            episode_length = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                predict_kwargs = {}
                if needs_masks:
                    predict_kwargs["action_masks"] = np.asarray(base.action_masks(), dtype=bool)
                action, _ = model.predict(obs, deterministic=deterministic, **predict_kwargs)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                episode_length += 1

            success = bool(info.get("is_success", terminated and not bool(info.get("death_reason"))))
            successes.append(success)
            max_rows.append(float(info.get("max_row", 0)))
            returns.append(episode_return)
            lengths.append(episode_length)

            reason = info.get("death_reason")
            death_key = {"car": "death_car", "truck": "death_truck", "camera": "death_camera"}.get(reason)
            if death_key is not None:
                deaths[death_key] += 1
            if truncated and not success:
                timeout_count += 1
    finally:
        env.close()

    n_maps = len(map_seeds)
    if n_maps == 0:
        raise ValueError("Se necesita al menos un mapa para evaluar")

    return {
        "success_rate": float(np.mean(successes)),
        "mean_max_row": float(np.mean(max_rows)),
        "mean_return": float(np.mean(returns)),
        "mean_len": float(np.mean(lengths)),
        "death_car": deaths["death_car"] / n_maps,
        "death_truck": deaths["death_truck"] / n_maps,
        "death_camera": deaths["death_camera"] / n_maps,
        "timeout": timeout_count / n_maps,
    }


def evaluate_run(run: Path, n_maps: int = 50) -> dict:
    """Carga una ejecución C4 y escribe ``eval_final.json``."""
    run = Path(run)
    meta = read_json(run / "meta.json")
    model = algo_class(meta["algo"]).load(run / "model.zip", device="cpu")
    if not 1 <= n_maps <= len(EVAL_MAP_SEEDS):
        raise ValueError(f"--maps debe estar entre 1 y {len(EVAL_MAP_SEEDS)}")
    metrics = evaluate_model(model, meta["level"], list(EVAL_MAP_SEEDS[:n_maps]))
    result = {
        "level": meta["level"],
        "n_maps": n_maps,
        "created": now_iso(),
        **metrics,
    }
    write_json(run / "eval_final.json", result)
    return result


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="carpeta C4 con model.zip y meta.json")
    parser.add_argument("--maps", type=int, default=len(EVAL_MAP_SEEDS), help="número de mapas (máx. 50)")
    args = parser.parse_args(argv)
    result = evaluate_run(args.run, args.maps)
    print(
        f"{args.run}: Tasa de éxito: {100 * result['success_rate']:.1f} % "
        f"en {result['n_maps']} mapas · "
        f"fila máxima media: {result['mean_max_row']:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
