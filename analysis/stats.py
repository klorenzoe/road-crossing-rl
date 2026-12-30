"""Estadística reproducible para los resultados de entrenamiento y evaluación.

No usa paquetes estadísticos externos: bootstrap por percentiles e IQM se
implementan con NumPy, que ya es una dependencia del proyecto.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def bootstrap_mean_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    samples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Devuelve (media, límite inferior, límite superior) con bootstrap."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("No hay valores para calcular el intervalo")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1")
    if samples < 1:
        raise ValueError("samples debe ser mayor que cero")
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(data, size=(samples, data.size), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(bootstrap, [alpha, 1 - alpha])
    return float(data.mean()), float(lo), float(hi)


def bootstrap_iqm_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    samples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Devuelve (IQM, límite inferior, límite superior) con bootstrap."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("No hay valores para calcular el intervalo")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1")
    if samples < 1:
        raise ValueError("samples debe ser mayor que cero")
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(data, size=(samples, data.size), replace=True)
    estimates = np.fromiter((iqm(sample) for sample in bootstrap), dtype=float, count=samples)
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(estimates, [alpha, 1 - alpha])
    return iqm(data), float(lo), float(hi)


def iqm(values: Sequence[float]) -> float:
    """Media intercuartílica: ordena y recorta el 25 % de cada extremo."""
    data = np.sort(np.asarray(values, dtype=float))
    if data.size == 0:
        raise ValueError("No hay valores para calcular el IQM")
    trimmed = int(0.25 * data.size)
    return float(data[trimmed:data.size - trimmed].mean())


def read_eval_csv(path: Path) -> list[dict]:
    """Lee una evaluación C5 y convierte los números a float."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {key: float(value) if key != "step" else int(value) for key, value in row.items()}
        for row in rows
    ]


def discover_final_metrics(runs_root: Path) -> list[dict]:
    """Descubre ``eval_final.json`` y omite los niveles que no concuerdan con la carpeta."""
    results = []
    for path in sorted(Path(runs_root).glob("*/*/seed_*/*_final.json")):
        row = _read_final_metrics(path)
        if row is not None:
            results.append(row)
    # También permite una búsqueda directa para pruebas o ejecutores personalizados.
    for path in sorted(Path(runs_root).glob("*/*/seed_*/eval_final.json")):
        if not any(row["run"] == str(path.parent) for row in results):
            row = _read_final_metrics(path)
            if row is not None:
                results.append(row)
    return results


def _read_final_metrics(path: Path) -> dict | None:
    row = json.loads(path.read_text(encoding="utf-8"))
    level = path.parent.parent.parent.name
    if row.get("level", level) != level:
        return None
    return {**row, "level": level, "run": str(path.parent)}


def summarize_success(runs_root: Path) -> dict:
    """Resume las tasas de éxito por nivel y algoritmo."""
    by_level_algo: dict[tuple[str, str], list[float]] = {}
    for row in discover_final_metrics(runs_root):
        parts = Path(row["run"]).parts
        level = parts[-3] if len(parts) >= 3 else "desconocido"
        algo = parts[-2] if len(parts) >= 2 else "desconocido"
        by_level_algo.setdefault((level, algo), []).append(float(row["success_rate"]))

    summary = {}
    for (level, algo), values in sorted(by_level_algo.items()):
        mean, lo, hi = bootstrap_mean_ci(values)
        summary.setdefault(level, {})[algo] = {
            "n": len(values),
            "mean": mean,
            "ci95_low": lo,
            "ci95_high": hi,
            "iqm": iqm(values),
        }
    return summary


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="raíz de ejecuciones")
    parser.add_argument("--output", type=Path, default=None, help="escribe el resumen JSON")
    args = parser.parse_args(argv)
    summary = summarize_success(args.runs)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
