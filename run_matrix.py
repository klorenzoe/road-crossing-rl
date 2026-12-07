"""Lanza una matriz de ejecuciones (algoritmo × nivel × semilla) con train.py.

    python run_matrix.py --algos ppo ppo_tuned --levels v3 --seeds 100-104
    python run_matrix.py --algos ppo --levels v0 v1 v2 v3 --seeds 0-2 --dry-run
    python run_matrix.py --algos ppo --levels cartpole --seeds 0-1 --steps 20000

- Cada ejecución es un proceso aparte (`python train.py ...`): si una falla,
  las demás siguen, y al final se resume qué falló.
- Las ejecuciones ya terminadas (con meta.json) se saltan, así que se puede
  cortar con Ctrl+C y relanzar el mismo comando para continuar.
- Las ejecuciones a medias se repiten desde cero (--overwrite).
- Por defecto van de una en una: cada una ya usa 8 procesos (SubprocVecEnv).
  Con --parallel N se lanzan N a la vez (útil solo con muchos núcleos).
- Regla de la sección 9: no se relanzan las semillas "malas".
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from training.common import ROOT, default_steps, fmt_dec, fmt_int, level_name, run_dir


def parse_seeds(items: list[str]) -> list[int]:
    """['100-104'] -> [100..104]; ['0', '1'] -> [0, 1]; ['0,1'] -> [0, 1]."""
    seeds: list[int] = []
    for item in items:
        for part in item.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                seeds.extend(range(int(a), int(b) + 1))
            elif part:
                seeds.append(int(part))
    return seeds


def build_jobs(algos, levels, seeds, steps, extra, runs_dir=None):
    jobs = []
    for level, algo, seed in itertools.product(levels, algos, seeds):
        n = int(steps) if steps else default_steps(level_name(level))
        out = run_dir(level, algo, seed, runs_dir)
        cmd = [sys.executable, str(ROOT / "train.py"), "--algo", algo, "--level", level,
               "--seed", str(seed), "--steps", str(n)]
        if runs_dir:
            cmd += ["--runs-dir", str(runs_dir)]
        cmd += extra
        jobs.append({"algo": algo, "level": level, "seed": seed, "steps": n, "out": out, "cmd": cmd})
    return jobs


def run_job(job, log_dir: Path) -> tuple[dict, int, float]:
    out: Path = job["out"]
    cmd = list(job["cmd"])
    if out.exists() and any(out.iterdir()):
        cmd.append("--overwrite")  # a medias: se repite entera
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{level_name(job['level'])}_{job['algo']}_seed_{job['seed']}.log"
    t0 = time.perf_counter()
    with log.open("w") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    return job, code, time.perf_counter() - t0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Matriz de ejecuciones con train.py")
    p.add_argument("--algos", nargs="+", required=True)
    p.add_argument("--levels", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", required=True, help="p. ej. 100-104 o 0 1")
    p.add_argument("--steps", type=float, default=None, help="por defecto, el presupuesto de cada nivel")
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="solo muestra qué se lanzaría")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="tras --, argumentos extra para train.py")
    args = p.parse_args(argv)
    extra = [a for a in args.extra if a != "--"]

    jobs = build_jobs(args.algos, args.levels, parse_seeds(args.seeds), args.steps, extra, args.runs_dir)
    pending = [j for j in jobs if not (j["out"] / "meta.json").exists()]
    done = len(jobs) - len(pending)
    total_steps = sum(j["steps"] for j in pending)
    print(f"{len(jobs)} ejecuciones: {done} ya terminadas, {len(pending)} pendientes "
          f"({fmt_int(total_steps)} pasos en total).")
    for j in pending:
        print("  " + " ".join(j["cmd"][1:]))
    if args.dry_run or not pending:
        return 0

    log_dir = (args.runs_dir or ROOT / "runs") / "_logs"
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        for i, (job, code, secs) in enumerate(pool.map(lambda j: run_job(j, log_dir), pending), 1):
            status = "ok" if code == 0 else f"FALLÓ (código {code})"
            print(f"[{i}/{len(pending)}] {level_name(job['level'])} {job['algo']} seed {job['seed']}: "
                  f"{status} en {fmt_dec(secs / 60)} min", flush=True)
            if code:
                failed.append(job)
    if failed:
        print(f"\n{len(failed)} ejecuciones fallaron; mira los logs en {log_dir}/")
        return 1
    print("\nTodas las ejecuciones terminaron.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
