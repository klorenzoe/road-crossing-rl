"""Ajuste de hiperparámetros de PPO con Optuna (TPE + MedianPruner).

    python tune_optuna.py                                  # estudio del diseño: 20 trials en v3
    python tune_optuna.py --trials 4 --chunk-steps 5000 --level cartpole --study prueba   # prueba rápida

Cómo funciona un trial (sección 5 y 9 del diseño):
  1. TPE propone hiperparámetros dentro del espacio de configs/algos/tune_ppo.yaml.
  2. Se entrena PPO con las semillas de ajuste (0 y 1) en 5 tramos de 100k pasos.
  3. Tras cada tramo se evalúa cada modelo en mapas de AJUSTE (20000-20049, no los
     de reporte) con la política determinista, y se informa a Optuna de la tasa
     de éxito media entre semillas. Nunca del retorno (la "trampa" del Snake, U3).
  4. MedianPruner corta el trial si, en ese tramo, va por debajo de la mediana de
     los trials anteriores en el mismo tramo.

El estudio se guarda en runs/optuna/<estudio>.db (SQLite): si se corta, el mismo
comando continúa donde iba. Al terminar escribe:
  configs/algos/ppo_tuned.yaml       los mejores hiperparámetros (train.py --algo ppo_tuned)
  runs/optuna/<estudio>_trials.csv   todos los trials, para el informe
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import optuna
import yaml

from training.common import ALGOS_DIR, RUNS_DIR, AlgoConfig, fmt_dec, make_vec_env, now_iso
from training.evaluation import get_evaluator


def load_study_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def suggest(trial: optuna.Trial, space: dict) -> dict:
    params = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=spec.get("log", False))
        elif kind == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=spec.get("log", False))
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Tipo de parámetro desconocido: {kind}")
    return params


def make_objective(sc: dict, base: AlgoConfig, level: str, map_seeds: list[int], verbose: int = 1):
    from train import build_model, check_hyperparams

    evaluator, _ = get_evaluator()

    def objective(trial: optuna.Trial) -> float:
        cfg = base.with_overrides(suggest(trial, sc["space"]))
        check_hyperparams(cfg)
        models, envs = [], []
        try:
            for seed in sc["seeds"]:
                env = make_vec_env(level, cfg.n_envs, seed)
                envs.append(env)
                models.append(build_model(cfg, env, seed))
            value = float("nan")
            for chunk in range(sc["chunks"]):
                scores = []
                for model in models:
                    model.learn(total_timesteps=sc["chunk_steps"], reset_num_timesteps=False)
                    scores.append(evaluator(model, level, map_seeds, deterministic=True)["success_rate"])
                value = float(np.mean(scores))
                trial.report(value, chunk)
                if verbose:
                    print(f"  trial {trial.number} · tramo {chunk + 1}/{sc['chunks']}: "
                          f"éxito {fmt_dec(100 * value)} % (por semilla: "
                          f"{', '.join(fmt_dec(100 * s) for s in scores)})", flush=True)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return value
        finally:
            for env in envs:
                env.close()

    return objective


def write_trials_csv(study: optuna.Study, path: Path) -> None:
    names = sorted({k for t in study.trials for k in t.params})
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["number", "state", "value", "last_chunk", *names, "seconds"])
        for t in study.trials:
            secs = (t.datetime_complete - t.datetime_start).total_seconds() if t.datetime_complete else ""
            last = max(t.intermediate_values) if t.intermediate_values else ""
            w.writerow([t.number, t.state.name, t.value if t.value is not None else "", last,
                        *[t.params.get(n, "") for n in names], secs])


def write_tuned_config(study: optuna.Study, base: AlgoConfig, sc: dict, level: str, path: Path) -> None:
    best = study.best_trial
    hp = {**base.hyperparams, **best.params}
    header = (
        f"# Generado por tune_optuna.py el {now_iso()}\n"
        f"# Estudio '{study.study_name}': mejor trial {best.number} de {len(study.trials)}, "
        f"éxito {fmt_dec(100 * best.value)} % en {level} (semillas {sc['seeds']}, "
        f"{sc['chunks']} × {sc['chunk_steps']} pasos)\n"
        f"# Para el informe: reentrenar con las semillas 100-104 y comparar con ppo.yaml.\n"
    )
    data = {"name": "ppo_tuned", "algo": base.algo, "n_envs": base.n_envs, "policy": base.policy,
            "hyperparams": hp}
    path.write_text(header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Optuna para PPO")
    p.add_argument("--config", type=Path, default=ALGOS_DIR / "tune_ppo.yaml")
    p.add_argument("--study", default=None, help="nombre del estudio (por defecto ppo_<nivel>)")
    p.add_argument("--level", default=None, help="cambia el nivel del YAML (p. ej. cartpole para probar)")
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--chunks", type=int, default=None)
    p.add_argument("--chunk-steps", type=int, default=None)
    p.add_argument("--maps", type=int, default=None, help="mapas por evaluación (por defecto, los 50)")
    p.add_argument("--out", type=Path, default=None, help="dónde escribir el YAML ajustado")
    args = p.parse_args(argv)

    sc = load_study_config(args.config)
    for key, value in (("level", args.level), ("n_trials", args.trials), ("chunks", args.chunks),
                       ("chunk_steps", args.chunk_steps)):
        if value is not None:
            sc[key] = value
    level = sc["level"]
    lo, hi = sc["eval_map_seeds"]
    map_seeds = list(range(lo, hi))[: args.maps or None]
    base = AlgoConfig.load(sc["base"])
    study_name = args.study or f"{base.name}_{level}"

    out_dir = RUNS_DIR / "optuna"
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{out_dir / (study_name + '.db')}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=sc["sampler_seed"]),
        pruner=optuna.pruners.MedianPruner(**sc["pruner"]),
    )
    finished = [t for t in study.trials if t.state.is_finished()]
    remaining = sc["n_trials"] - len(finished)
    print(f"Estudio '{study_name}' en {level}: {len(finished)} trials hechos, faltan {max(remaining, 0)}.")
    if remaining > 0:
        study.optimize(make_objective(sc, base, level, map_seeds), n_trials=remaining, gc_after_trial=True)

    write_trials_csv(study, out_dir / f"{study_name}_trials.csv")
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"\n{len(complete)} trials completos y {len(pruned)} cortados por el pruner.")
    if not complete:
        print("Ningún trial completo: no se escribe la configuración ajustada.")
        return
    out = args.out or (ALGOS_DIR / "ppo_tuned.yaml")
    write_tuned_config(study, base, sc, level, out)
    best = study.best_trial
    print(f"Mejor trial: {best.number}, éxito {fmt_dec(100 * best.value)} %. Parámetros: {best.params}")
    print(f"Guardado en {out}")


if __name__ == "__main__":
    main()
