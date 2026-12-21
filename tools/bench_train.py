"""Desglose de la velocidad de entrenamiento: en qué se van los pasos/s de train.py.

    python tools/bench_train.py [--level v0] [--steps 50000] [--skip C,D]

train.py da una sola cifra (pasos totales / segundos de model.learn), con las
evaluaciones dentro. Este script la separa en partes, sin tocar train.py ni
training/ (los reutiliza tal cual):

  A  Un entorno, un proceso, acciones aleatorias. Se van sumando capas:
     sim.step solo (lo que mide make bench), + sim.state() (JSON C2),
     + build_obs, y RoadCrossingEnv.step completo (con recompensa e info).
  B  8 entornos (n_envs de ppo.yaml) con acciones aleatorias:
     DummyVecEnv frente a SubprocVecEnv (spawn), con el arranque aparte.
  C  PPO de configs/algos/ppo.yaml SIN evaluación: tiempo de recogida
     (rollouts, incluida la red para elegir acciones) frente a tiempo de
     actualización (épocas de PPO). Con Dummy/Subproc y con 1 hilo de torch
     frente al valor por defecto.
  D  Una evaluación como la del callback (50 mapas fijos, modelo sin entrenar).

Las cifras de #9 están en DIARIO.md (2026-12-21).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.obs import build_obs  # noqa: E402
from sim import CrossingSim, load_level  # noqa: E402
from training.common import EVAL_MAP_SEEDS, AlgoConfig, fmt_int, make_env, make_vec_env  # noqa: E402

ACTION_PROBS = [0.2, 0.4, 0.1, 0.15, 0.15]  # las mismas que tools/bench_sim.py


def _actions(n: int) -> list[int]:
    return np.random.default_rng(0).choice(5, size=n, p=ACTION_PROBS).tolist()


def _row(name: str, steps: float, seconds: float, extra: str = "") -> None:
    rate = steps / seconds if seconds > 0 else float("inf")
    print(f"  {name:<44} {fmt_int(rate):>8} pasos/s  ({seconds:6.1f} s){extra}", flush=True)


# --------------------------------------------------------------------- A
def bench_single(level: str, steps: int) -> None:
    print(f"A · un entorno, un proceso ({fmt_int(steps)} pasos aleatorios, {level})")
    cfg = load_level(level)
    max_steps = int(cfg.episode["max_steps"])
    actions = _actions(steps)

    def sim_loop(with_state: bool, with_obs: bool) -> float:
        sim = CrossingSim(cfg, 0)
        seed = 0
        t0 = time.perf_counter()
        for a in actions:
            ev = sim.step(a)
            if with_state:
                raw = sim.state()
                if with_obs:
                    build_obs(raw, cfg)
            if ev.dead or sim.steps >= max_steps:
                seed += 1
                sim.reset(seed)
        return time.perf_counter() - t0

    t_sim = sim_loop(False, False)
    t_state = sim_loop(True, False)
    t_obs = sim_loop(True, True)
    _row("sim.step", steps, t_sim)
    _row("sim.step + sim.state()", steps, t_state)
    _row("sim.step + sim.state() + build_obs", steps, t_obs)

    env = make_env(level)
    env.reset(seed=0)
    seed = 0
    t0 = time.perf_counter()
    for a in actions:
        _, _, terminated, truncated, _ = env.step(a)
        if terminated or truncated:
            seed += 1
            env.reset(seed=seed)
    t_env = time.perf_counter() - t0
    env.close()
    _row("RoadCrossingEnv.step (completo)", steps, t_env)
    per = 1e6 / steps
    print(
        f"  por paso: sim {t_sim * per:.0f} µs · state {(t_state - t_sim) * per:.0f} µs · "
        f"build_obs {(t_obs - t_state) * per:.0f} µs · resto del env {(t_env - t_obs) * per:.0f} µs",
        flush=True,
    )


# --------------------------------------------------------------------- B
def bench_vec(level: str, steps: int, n_envs: int) -> None:
    print(f"B · {n_envs} entornos en paralelo ({fmt_int(steps)} pasos totales aleatorios)")
    iters = steps // n_envs
    rng = np.random.default_rng(0)
    for subproc in (False, True):
        name = "SubprocVecEnv (spawn)" if subproc else "DummyVecEnv"
        t0 = time.perf_counter()
        vec = make_vec_env(level, n_envs, seed=0, subproc=subproc)
        vec.reset()
        t_start = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(iters):
            vec.step(rng.choice(5, size=n_envs, p=ACTION_PROBS))
        elapsed = time.perf_counter() - t0
        vec.close()
        _row(name, iters * n_envs, elapsed, f"  arranque {t_start:.1f} s")


# --------------------------------------------------------------------- C
def bench_ppo(level: str, steps: int, algo: str) -> None:
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    from train import build_model

    class RolloutTimer(BaseCallback):
        def __init__(self):
            super().__init__()
            self.rollout = 0.0
            self._t = 0.0

        def _on_rollout_start(self) -> None:
            self._t = time.perf_counter()

        def _on_rollout_end(self) -> None:
            self.rollout += time.perf_counter() - self._t

        def _on_step(self) -> bool:
            return True

    default_threads = torch.get_num_threads()
    cfg = AlgoConfig.load(algo)
    print(
        f"C · {cfg.name} ({cfg.n_envs} entornos), {fmt_int(steps)} pasos SIN evaluación "
        f"(torch: {default_threads} hilos por defecto)"
    )
    for subproc in (True, False):
        for threads in (default_threads, 1):
            torch.set_num_threads(threads)
            env = make_vec_env(level, cfg.n_envs, seed=0, subproc=subproc)
            model = build_model(cfg, env, seed=0, verbose=0)
            timer = RolloutTimer()
            t0 = time.perf_counter()
            model.learn(total_timesteps=steps, callback=timer, progress_bar=False)
            total = time.perf_counter() - t0
            env.close()
            vec = "Subproc" if subproc else "Dummy"
            update = total - timer.rollout
            _row(
                f"{vec}, {threads} hilo{'s' if threads > 1 else ''} de torch",
                model.num_timesteps,
                total,
                f"  recogida {timer.rollout:5.1f} s ({100 * timer.rollout / total:2.0f} %) · "
                f"actualización {update:5.1f} s ({100 * update / total:2.0f} %)",
            )
    torch.set_num_threads(default_threads)


# --------------------------------------------------------------------- D
def bench_eval(level: str, algo: str, n_maps: int) -> None:
    from train import build_model
    from training.evaluation import provisional_evaluate

    cfg = AlgoConfig.load(algo)
    print(f"D · una evaluación del callback ({n_maps} mapas, {cfg.name} sin entrenar, determinista)")
    env = make_vec_env(level, 1, seed=0, subproc=False)
    model = build_model(cfg, env, seed=0, verbose=0)
    t0 = time.perf_counter()
    metrics = provisional_evaluate(model, level, list(EVAL_MAP_SEEDS[:n_maps]))
    elapsed = time.perf_counter() - t0
    env.close()
    played = metrics["mean_len"] * n_maps
    _row("provisional_evaluate", played, elapsed, f"  {fmt_int(played)} pasos jugados")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--level", default="v0")
    p.add_argument("--steps", type=int, default=50_000, help="pasos de A, B y de cada ejecución de C")
    p.add_argument("--algo", default="ppo", help="configuración de configs/algos/ para C y D")
    p.add_argument("--eval-maps", type=int, default=len(EVAL_MAP_SEEDS))
    p.add_argument("--skip", default="", help="partes que no se ejecutan, p. ej. C,D")
    args = p.parse_args()
    skip = {s.strip().upper() for s in args.skip.split(",") if s.strip()}

    if "A" not in skip:
        bench_single(args.level, args.steps)
    if "B" not in skip:
        bench_vec(args.level, args.steps, AlgoConfig.load(args.algo).n_envs)
    if "C" not in skip:
        bench_ppo(args.level, args.steps, args.algo)
    if "D" not in skip:
        bench_eval(args.level, args.algo, args.eval_maps)
    return 0


# SubprocVecEnv arranca los procesos con "spawn", que vuelve a importar este archivo.
if __name__ == "__main__":
    sys.exit(main())
