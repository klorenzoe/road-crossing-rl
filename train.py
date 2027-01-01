"""Entrena un agente y guarda la ejecución según el contrato C4.

    python train.py --algo ppo --level v3 --seed 100            # 2M pasos (presupuesto de v3)
    python train.py --algo ppo --level cartpole --seed 0 --steps 50000   # mock
    python train.py --algo ppo --level v1 --seed 0 --hp learning_rate=1e-4 --hp n_epochs=5
    python train.py --algo ppo --level v1 --seed 0 --hp ent_coef=0.1 --ent-final 0.01 --ent-decay-steps 5e5
    python train.py --algo ppo --level v2 --seed 0 --init-from "runs/v1/ppo_ent/seed_{seed}"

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
import hashlib
import shutil
import sys
import time
from pathlib import Path

from training.common import (
    ROOT,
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
    read_json,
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


def ent_schedule_config(cfg: AlgoConfig, final: float | None, decay_steps: float | None) -> dict | None:
    """Calendario de ent_coef para config.json, o None si es constante.

    Las opciones de la línea de comandos mandan sobre el `ent_schedule` del YAML.
    """
    if final is None and decay_steps is None:
        if cfg.ent_schedule is None:
            return None
        final, decay_steps = cfg.ent_schedule["final"], cfg.ent_schedule["decay_steps"]
    if final is None or decay_steps is None:
        raise ValueError("--ent-final y --ent-decay-steps van juntos")
    if cfg.algo not in ("ppo", "maskable_ppo") or "ent_coef" not in cfg.hyperparams:
        raise ValueError(f"El calendario de ent_coef necesita PPO con ent_coef inicial, no '{cfg.name}'")
    if decay_steps <= 0 or final < 0:
        raise ValueError("--ent-decay-steps tiene que ser positivo y --ent-final no puede ser negativo")
    return {"start": float(cfg.hyperparams["ent_coef"]), "final": float(final), "decay_steps": int(decay_steps)}


def init_source(cfg: AlgoConfig, level: str, seed: int, init_from: str | None, out: Path) -> dict | None:
    """Ejecución de la que se parte, para config.json y meta.json, o None si es desde cero.

    `init_from` (línea de comandos) manda sobre el del YAML. Se comprueba antes de
    crear o borrar nada: un modelo que no encaja no debe costar una ejecución.
    """
    template = init_from or cfg.init_from
    if template is None:
        return None
    run = Path(str(template).replace("{seed}", str(seed)))
    path = run if run.is_absolute() else ROOT / run
    if path.resolve() == out.resolve():
        raise ValueError(f"--init-from es la misma carpeta que la salida ({out}): se borraría el modelo de partida")
    for name in ("model.zip", "meta.json"):
        if not (path / name).exists():
            raise FileNotFoundError(f"No se puede partir de {run}: falta {name}")
    meta = read_json(path / "meta.json")
    probe = make_env(level)
    expected = {
        "algo": cfg.algo,
        "obs_version": obs_version(probe),
        "n_actions": int(getattr(probe.action_space, "n", 0)),
    }
    probe.close()
    for key, value in expected.items():
        if meta[key] != value:
            raise ValueError(f"No se puede partir de {run}: su {key} es {meta[key]!r} y aquí hace falta {value!r}")
    return {
        "run": run.as_posix(),
        **{key: meta.get(key) for key in ("algo_config", "level", "seed", "total_steps", "git_commit")},
        "model_sha256": hashlib.sha256((path / "model.zip").read_bytes()).hexdigest(),
    }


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
    ent_final: float | None = None,
    ent_decay_steps: float | None = None,
    init_from: str | None = None,
) -> Path:
    cfg = AlgoConfig.load(algo).with_overrides(overrides or {})
    if n_envs is not None:
        cfg.n_envs = n_envs
    check_hyperparams(cfg)
    ent_schedule = ent_schedule_config(cfg, ent_final, ent_decay_steps)
    steps = int(steps or default_steps(level_name(level)))
    out = run_dir(level, cfg.name, seed, runs_root)
    init = init_source(cfg, level, seed, init_from, out)

    if out.exists() and any(out.iterdir()):
        if not overwrite:
            state = "terminada" if (out / "meta.json").exists() else "a medias (¿se cortó?)"
            raise FileExistsError(f"{out} ya existe y está {state}. Usa --overwrite para repetirla.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    map_seeds = list(EVAL_MAP_SEEDS[:eval_maps])
    from training.evaluation import EntCoefSchedule, EvalCSVCallback, final_success, get_evaluator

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
            "ent_schedule": ent_schedule,  # None = ent_coef constante
            "init_from": init,  # None = desde cero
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
    if init:
        # Pesos y estado de Adam. Los hiperparámetros son los de cfg y los pasos cuentan desde 0.
        model.set_parameters(str(ROOT / init["run"] / "model.zip"), device=device)
    if verbose:
        print(
            f"Entrenando {cfg.name} ({cfg.algo}) en {level_name(level)}, semilla {seed}, "
            f"{fmt_int(steps)} pasos con {cfg.n_envs} entornos"
            + (f", partiendo de {init['run']}" if init else "")
            + f" → {out}",
            flush=True,
        )
    t0 = time.perf_counter()
    try:
        callbacks = [callback, EntCoefSchedule(**ent_schedule)] if ent_schedule else callback
        model.learn(total_timesteps=steps, callback=callbacks, tb_log_name="run", progress_bar=False)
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
            "init_from": init,  # sus total_steps no están sumados en los de arriba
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
    p.add_argument("--ent-final", type=float, default=None, help="baja ent_coef hasta este valor (con --ent-decay-steps)")
    p.add_argument("--ent-decay-steps", type=float, default=None, help="pasos totales en los que baja ent_coef")
    p.add_argument("--init-from", default=None, metavar="CARPETA",
                   help="parte del modelo de otra ejecución; {seed} se cambia por la semilla")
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
        ent_final=args.ent_final,
        ent_decay_steps=args.ent_decay_steps,
        init_from=args.init_from,
    )


# Imprescindible en macOS: SubprocVecEnv arranca los procesos con "spawn",
# que vuelve a importar este archivo en cada proceso hijo.
if __name__ == "__main__":
    main()
