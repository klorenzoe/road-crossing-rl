"""Evaluación durante el entrenamiento: callback que escribe eval.csv (contrato C5).

La evaluación "oficial" es la de Mauro, en evaluate.py. Este módulo la usa si
existe con esta firma (punto de integración I3):

    evaluate.evaluate_model(model, level, map_seeds, deterministic=True) -> dict

El dict debe traer las columnas de C5 salvo "step":
    success_rate, mean_max_row, mean_return, mean_len,
    death_car, death_truck, death_camera, timeout

Mientras no exista, se usa `provisional_evaluate`, que implementa lo mismo de
forma sencilla para no bloquear el desarrollo de train.py.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from training.common import EVAL_EVERY_STEPS, EVAL_MAP_SEEDS, fmt_dec, fmt_int, make_env

C5_COLUMNS = [
    "step",
    "success_rate",
    "mean_max_row",
    "mean_return",
    "mean_len",
    "death_car",
    "death_truck",
    "death_camera",
    "timeout",
]
DEATH_COLUMNS = {"car": "death_car", "truck": "death_truck", "camera": "death_camera"}


def provisional_evaluate(model, level: str, map_seeds: Sequence[int], deterministic: bool = True) -> dict:
    """Juega un episodio por semilla de mapa con la política determinista.

    Las causas de muerte y el timeout se dan como fracción de episodios (0-1),
    igual que la tasa de éxito. En entornos sin info["is_success"] (CartPole),
    cuenta como éxito llegar al límite de pasos sin terminar.
    """
    env = make_env(level)
    base = env.unwrapped
    use_masks = _needs_masks(model) and hasattr(base, "action_masks")
    successes, max_rows, returns, lengths = [], [], [], []
    deaths = {col: 0 for col in DEATH_COLUMNS.values()}
    timeouts = 0
    try:
        for map_seed in map_seeds:
            obs, info = env.reset(seed=int(map_seed))
            total, steps, terminated, truncated = 0.0, 0, False, False
            while not (terminated or truncated):
                kwargs = {"action_masks": base.action_masks()} if use_masks else {}
                action, _ = model.predict(obs, deterministic=deterministic, **kwargs)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
            success = bool(info.get("is_success", truncated and not terminated))
            successes.append(success)
            max_rows.append(float(info.get("max_row", 0)))
            returns.append(total)
            lengths.append(steps)
            reason = info.get("death_reason")
            if reason in DEATH_COLUMNS:
                deaths[DEATH_COLUMNS[reason]] += 1
            if truncated and not success:
                timeouts += 1
    finally:
        env.close()
    n = max(len(map_seeds), 1)
    return {
        "success_rate": float(np.mean(successes)),
        "mean_max_row": float(np.mean(max_rows)),
        "mean_return": float(np.mean(returns)),
        "mean_len": float(np.mean(lengths)),
        **{col: count / n for col, count in deaths.items()},
        "timeout": timeouts / n,
    }


def _needs_masks(model) -> bool:
    return type(model).__name__ == "MaskablePPO"


def get_evaluator() -> tuple[Callable, str]:
    """Devuelve (función, nombre): la de Mauro si existe, si no la provisional."""
    try:
        from evaluate import evaluate_model  # type: ignore[import-not-found]

        return evaluate_model, "evaluate.evaluate_model"
    except ImportError:
        return provisional_evaluate, "training.evaluation.provisional_evaluate"


def describe(metrics: dict, n_maps: int) -> str:
    """Frase con unidades (requisito R4): porcentajes con 1 decimal."""
    return (
        f"Tasa de éxito: {fmt_dec(100 * metrics['success_rate'])} % en {n_maps} mapas · "
        f"fila máxima media: {fmt_dec(metrics['mean_max_row'])} · "
        f"retorno medio: {fmt_dec(metrics['mean_return'], 2)} · "
        f"duración media: {fmt_dec(metrics['mean_len'], 0)} pasos"
    )


class EvalCSVCallback(BaseCallback):
    """Cada `every_steps` pasos TOTALES (sumando los n entornos) evalúa en los
    mapas fijos y añade una fila a eval.csv.

    Se cuenta con self.num_timesteps, que ya suma todos los entornos. (El
    EvalCallback de SB3 cuenta llamadas a step() del VecEnv, y con 8 entornos
    habría que pasarle 25_000 // 8: aquí no hace falta.)
    """

    def __init__(
        self,
        level: str,
        csv_path: Path,
        every_steps: int = EVAL_EVERY_STEPS,
        map_seeds: Sequence[int] = EVAL_MAP_SEEDS,
        evaluator: Callable | None = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.level = level
        self.csv_path = Path(csv_path)
        self.every_steps = int(every_steps)
        self.map_seeds = list(map_seeds)
        self.evaluator = evaluator or get_evaluator()[0]
        self.next_eval = self.every_steps
        self.last_eval_step = -1
        self.history: list[dict] = []

    def _on_training_start(self) -> None:
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="") as f:
                csv.writer(f).writerow(C5_COLUMNS)
        # Si se continúa un modelo, se sigue la cuenta donde iba
        self.next_eval = (self.num_timesteps // self.every_steps + 1) * self.every_steps

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.every_steps
        return True

    def _on_training_end(self) -> None:
        # Evaluación final si la última queda lejos del final. SB3 se pasa un
        # poco del total pedido (completa el último rollout): si la última
        # evaluación fue hace menos de medio intervalo, no se repite, para no
        # pesar doble en la media de las 3 últimas.
        if self.num_timesteps - self.last_eval_step > self.every_steps // 2:
            self._evaluate()

    def _evaluate(self) -> None:
        t0 = time.perf_counter()
        metrics = self.evaluator(self.model, self.level, self.map_seeds, deterministic=True)
        row = {"step": self.num_timesteps, **{k: metrics[k] for k in C5_COLUMNS[1:]}}
        with self.csv_path.open("a", newline="") as f:
            csv.writer(f).writerow([_fmt(row[c]) for c in C5_COLUMNS])
        for key, value in row.items():
            if key != "step":
                self.logger.record(f"eval/{key}", value)
        self.logger.dump(self.num_timesteps)
        self.history.append(row)
        self.last_eval_step = self.num_timesteps
        if self.verbose:
            print(
                f"[eval] paso {fmt_int(self.num_timesteps)}: {describe(metrics, len(self.map_seeds))} "
                f"({fmt_dec(time.perf_counter() - t0)} s)",
                flush=True,
            )


class EntCoefSchedule(BaseCallback):
    """Baja ent_coef en línea recta de `start` a `final` durante `decay_steps`
    pasos TOTALES y después lo deja en `final`.

    PPO de SB3 solo admite un ent_coef constante, pero lee self.ent_coef en cada
    actualización: basta con cambiarlo al acabar cada rollout, justo antes.
    """

    def __init__(self, start: float, final: float, decay_steps: int, verbose: int = 0):
        super().__init__(verbose)
        self.start, self.final, self.decay_steps = float(start), float(final), int(decay_steps)

    def value(self, step: int) -> float:
        if step >= self.decay_steps:
            return self.final
        return self.start + (self.final - self.start) * step / self.decay_steps

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        self.model.ent_coef = self.value(self.num_timesteps)
        self.logger.record("train/ent_coef", self.model.ent_coef)


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def final_success(history: list[dict], last: int = 3) -> float:
    """Métrica principal (sección 9): media de la tasa de éxito de las 3 últimas evaluaciones."""
    if not history:
        return float("nan")
    return float(np.mean([row["success_rate"] for row in history[-last:]]))
