"""Matriz de sensibilidad de ``exploration_fraction`` para la línea DQN de Mauro.

Ejecuta combinaciones de fracción de exploración y semillas independientes
mediante la infraestructura compartida de entrenamiento, sin modificar train.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence


DEFAULT_FRACTIONS = (0.1, 0.2, 0.4)


def fraction_label(value: float) -> str:
    """Convierte 0.1 en un nombre seguro para carpetas."""
    return f"{value:.3g}".replace(".", "p")


def build_commands(
    fractions: Sequence[float],
    seeds: Sequence[int],
    level: str,
    steps: int | None,
    runs_root: Path,
) -> list[list[str]]:
    """Construye una ejecución por combinación, separada por fracción."""
    commands = []
    for fraction in fractions:
        out_root = runs_root / f"exploration_fraction_{fraction_label(fraction)}"
        command = [
            sys.executable,
            "run_matrix.py",
            "--algos",
            "dqn",
            "--levels",
            level,
            "--seeds",
            *[str(seed) for seed in seeds],
            "--runs-dir",
            str(out_root),
            "--parallel",
            "1",
            "--",
            "--hp",
            f"exploration_fraction={fraction}",
        ]
        if steps is not None:
            command.extend(["--steps", str(steps)])
        commands.append(command)
    return commands


def run_sensitivity(
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    seeds: Sequence[int] = (0, 1),
    level: str = "v3",
    steps: int | None = None,
    runs_root: Path = Path("runs/dqn_sensitivity"),
) -> int:
    """Lanza la matriz y devuelve el código combinado."""
    if not fractions:
        raise ValueError("Se necesita al menos una fracción")
    if not seeds:
        raise ValueError("Se necesita al menos una semilla")
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Las fracciones de exploración deben estar en (0, 1]")

    root = Path(__file__).resolve().parent
    for command in build_commands(fractions, seeds, level, steps, runs_root):
        completed = subprocess.run(command, cwd=root, check=False)
        if completed.returncode:
            return completed.returncode
    return 0


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fractions", nargs="+", type=float, default=list(DEFAULT_FRACTIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--level", default="v3")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/dqn_sensitivity"))
    args = parser.parse_args(argv)
    return run_sensitivity(args.fractions, args.seeds, args.level, args.steps, args.runs_dir)


if __name__ == "__main__":
    raise SystemExit(main())
