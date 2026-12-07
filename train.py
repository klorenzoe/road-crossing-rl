"""Entrena un agente y guarda la ejecución según el contrato C4.

    python train.py --algo ppo --level v3 --seed 100            # 2M pasos (presupuesto de v3)
    python train.py --algo ppo --level cartpole --seed 0 --steps 50000   # mock
    python train.py --algo ppo --level v1 --seed 0 --hp learning_rate=1e-4 --hp n_epochs=5

Salida en runs/<version>/<algo>/seed_<n>/:
    config.json   todo lo necesario para repetir la ejecución (+ pip freeze)
    eval.csv      una fila por evaluación (C5), cada 25k pasos en 50 mapas fijos
    tb/           logs de TensorBoard (tensorboard --logdir runs)
    model.zip     el modelo final
    meta.json     lo que necesita el adaptador para cargar el modelo (C4)

--algo es el nombre de un archivo de configs/algos/ (ppo, ppo_tuned,
maskable_ppo, dqn...). La clase de SB3 sale del campo `algo` de ese YAML.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from training.common import (
    EVAL_EVERY_STEPS,
    EVAL_MAP_SEEDS,
    AlgoConfig,
    algo_class,
    default_steps,
    fmt_dec,
    fmt_int,
    git_commit,
    level_config_dict,
    level_name,
    library_versions,
    make_env,
    make_vec_env,
    now_iso,
    obs_version,
    parse_overrides,
    pip_freeze,
    run_dir,
    write_json,
)


def build_model(cfg: AlgoConfig, env, seed: int, tensorboard_log: str | None = None, verbose: int = 0, device: str = "cpu"):
    cls = algo_class(cfg.algo)
    return cls(
        cfg.policy,
        env,
        seed=seed,
        tensorboard_log=tensorboard_log,
        verbose=verbose,
        device=device,
        **cfg.hyperparams,
    )


def check_hyperparams(cfg: AlgoConfig) -> None:
    """Errores típicos que SB3 solo avisa con un warning o a mitad de entrenamiento."""
    hp = cfg.hyperparams
    if cfg.algo in ("ppo", "maskable_ppo") and "n_steps" in hp and "batch_size" in hp:
        rollout = hp["n_steps"] * cfg.n_envs
        if rollout % hp["batch_size"]:
            raise ValueError(
                f"n_steps × n_envs = {rollout} no es múltiplo de batch_size = {hp['batch_size']}: "
                "el último minibatch quedaría cortado"
            )


def train(
    algo: str,
    level: str,
    seed: int,
    steps: int | None = None,
    overrides: dict | None = None,
    n_envs: int | None = None,
    eval_every: int = EVAL_EVERY_STEPS,
    eval_maps: int = len(EVAL_MAP_SEEDS),
    runs_root: Path | None = None,
    subproc: bool = True,
    overwrite: bool = False,
    device: str = "cpu",
    verbose: int = 1,
) -> Path:
    cfg = AlgoConfig.load(algo).with_overrides(overrides or {})
    if n_envs is not None:
        cfg.n_envs = n_envs
    check_hyperparams(cfg)
    steps = int(steps or default_steps(level_name(level)))
    out = run_dir(level, cfg.name, seed, runs_root)

    if out.exists() and any(out.iterdir()):
        if not overwrite:
            state = "terminada" if (out / "meta.json").exists() else "a medias (¿se cortó?)"
            raise FileExistsError(f"{out} ya existe y está {state}. Usa --overwrite para repetirla.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    map_seeds = list(EVAL_MAP_SEEDS[:eval_maps])
    from training.evaluation import EvalCSVCallback, final_success, get_evaluator

    evaluator, evaluator_name = get_evaluator()
    started = now_iso()
    write_json(
        out / "config.json",
        {
            "algo_config": cfg.name,
            "algo": cfg.algo,
            "level": level_name(level),
            "level_config": level_config_dict(level),
            "seed": seed,
            "total_steps": steps,
            "n_envs": cfg.n_envs,
            "policy": cfg.policy,
            "hyperparams": cfg.hyperparams,
            "overrides": overrides or {},
            "eval": {
                "every_steps": eval_every,
                "map_seeds": [map_seeds[0], map_seeds[-1]] if map_seeds else [],
                "n_maps": len(map_seeds),
                "deterministic": True,
                "evaluator": evaluator_name,
            },
            "command": " ".join(sys.argv),
            "git_commit": git_commit(),
            "versions": library_versions(),
            "pip_freeze": pip_freeze(),
            "created": started,
        },
    )

    env = make_vec_env(level, cfg.n_envs, seed, subproc=subproc)
    probe = make_env(level)  # solo para leer obs_version y el número de acciones
    obs_ver, n_actions = obs_version(probe), int(getattr(probe.action_space, "n", 0))
    probe.close()

    callback = EvalCSVCallback(level, out / "eval.csv", eval_every, map_seeds, evaluator, verbose=verbose)
    model = build_model(cfg, env, seed, tensorboard_log=str(out / "tb"), device=device)
    if verbose:
        print(
            f"Entrenando {cfg.name} ({cfg.algo}) en {level_name(level)}, semilla {seed}, "
            f"{fmt_int(steps)} pasos con {cfg.n_envs} entornos → {out}",
            flush=True,
        )
    t0 = time.perf_counter()
    try:
        model.learn(total_timesteps=steps, callback=callback, tb_log_name="run", progress_bar=False)
    finally:
        env.close()
    elapsed = time.perf_counter() - t0

    model.save(out / "model.zip")
    versions = library_versions()
    write_json(
        out / "meta.json",
        {
            "algo": cfg.algo,
            "level": level_name(level),
            "obs_version": obs_ver,
            "n_actions": n_actions,
            "seed": seed,
            "total_steps": int(model.num_timesteps),
            "git_commit": git_commit(),
            "sb3": versions.get("stable_baselines3", ""),
            "created": now_iso(),
            # Extras (no los exige C4, pero ayudan al informe)
            "algo_config": cfg.name,
            "train_seconds": round(elapsed, 1),
            "final_success_rate": final_success(callback.history),
        },
    )
    if verbose:
        fs = final_success(callback.history)
        print(
            f"Hecho en {fmt_dec(elapsed / 60)} min ({fmt_int(model.num_timesteps / elapsed)} pasos/s). "
            f"Tasa de éxito final (media de las 3 últimas evaluaciones): {fmt_dec(100 * fs)} %",
            flush=True,
        )
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Entrena un agente (contrato C4 en runs/).")
    p.add_argument("--algo", required=True, help="configuración de configs/algos/ (ppo, ppo_tuned, dqn, maskable_ppo)")
    p.add_argument("--level", required=True, help="v0..v3, ruta a un YAML de nivel, o 'cartpole' (mock)")
    p.add_argument("--seed", type=int, required=True, help="semilla del algoritmo (ajuste: 0-1; reporte: 100-104)")
    p.add_argument("--steps", type=float, default=None, help="pasos totales (por defecto: 1M en v0-v2, 2M en v3)")
    p.add_argument("--hp", action="append", metavar="CLAVE=VALOR", help="cambia un hiperparámetro (repetible)")
    p.add_argument("--n-envs", type=int, default=None, help="número de entornos en paralelo (por defecto, el del YAML)")
    p.add_argument("--eval-every", type=int, default=EVAL_EVERY_STEPS, help="pasos totales entre evaluaciones")
    p.add_argument("--eval-maps", type=int, default=len(EVAL_MAP_SEEDS), help="mapas por evaluación (máx. 50)")
    p.add_argument("--runs-dir", type=Path, default=None, help="carpeta raíz de las ejecuciones (por defecto runs/)")
    p.add_argument("--no-subproc", action="store_true", help="entornos en el mismo proceso (para depurar)")
    p.add_argument("--overwrite", action="store_true", help="borra la ejecución si ya existe")
    p.add_argument("--device", default="cpu", help="cpu (recomendado para redes MLP) o cuda/mps")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    train(
        algo=args.algo,
        level=args.level,
        seed=args.seed,
        steps=int(args.steps) if args.steps else None,
        overrides=parse_overrides(args.hp),
        n_envs=args.n_envs,
        eval_every=args.eval_every,
        eval_maps=args.eval_maps,
        runs_root=args.runs_dir,
        subproc=not args.no_subproc,
        overwrite=args.overwrite,
        device=args.device,
    )


# Imprescindible en macOS: SubprocVecEnv arranca los procesos con "spawn",
# que vuelve a importar este archivo en cada proceso hijo.
if __name__ == "__main__":
    main()
