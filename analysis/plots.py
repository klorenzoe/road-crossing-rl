"""Generación de las gráficas previstas en el informe.

Las funciones leen únicamente archivos C4/C5 (``runs/*/*/seed_*``), así que
pueden ejecutarse con datos reales o sintéticos.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np

from analysis.stats import bootstrap_iqm_ci, bootstrap_mean_ci, discover_final_metrics, read_eval_csv

BASELINE_ALGOS = {"random", "heuristic", "heuristic_d4"}
BASELINE_COLORS = {
    "random": "#2ca02c",
    "heuristic": "#d62728",
    "heuristic_d4": "#9467bd",
}


def _level_algo(row: dict) -> tuple[str, str]:
    parts = Path(row["run"]).parts
    level = parts[-3] if len(parts) >= 3 else "desconocido"
    algo = parts[-2] if len(parts) >= 2 else "desconocido"
    return level, algo


def _matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError("Instala matplotlib para generar las gráficas (Mauro).") from exc


def _runs(runs_root: Path) -> list[tuple[str, str, list[dict]]]:
    found = []
    root = Path(runs_root)
    for csv_path in sorted(root.glob("*/*/seed_*/eval.csv")):
        algo = csv_path.parent.parent.name
        level = csv_path.parent.parent.parent.name
        found.append((level, algo, read_eval_csv(csv_path)))
    return found


def plot_learning_curves(runs_root: Path, output: Path) -> Path:
    """Curvas por nivel, con las baselines del mismo nivel como líneas horizontales."""
    plt = _matplotlib()
    groups: dict[tuple[str, str], list[list[dict]]] = {}
    for level, algo, rows in _runs(runs_root):
        groups.setdefault((level, algo), []).append(rows)
    levels = sorted({level for level, _ in groups}) or ["sin curvas"]

    baselines: dict[tuple[str, str], list[float]] = {}
    for row in discover_final_metrics(runs_root):
        level, algo = _level_algo(row)
        if algo in BASELINE_ALGOS and level in levels:
            baselines.setdefault((level, algo), []).append(float(row["success_rate"]))

    ncols = min(2, len(levels))
    nrows = (len(levels) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(8 * ncols, 4.5 * nrows),
        sharey=True,
        squeeze=False,
    )
    for index, level in enumerate(levels):
        ax = axes.flat[index]
        if level == "sin curvas":
            ax.set_title(level)
            ax.axis("off")
            continue
        for (group_level, algo), runs in sorted(groups.items()):
            if group_level != level:
                continue
            steps = sorted({int(row["step"]) for rows in runs for row in rows})
            means = []
            lows = []
            highs = []
            for step in steps:
                values = [
                    float(row["success_rate"])
                    for rows in runs
                    for row in rows
                    if int(row["step"]) == step
                ]
                if values:
                    mean, lo, hi = bootstrap_mean_ci(values, seed=step)
                    means.append(mean)
                    lows.append(lo)
                    highs.append(hi)
            if means:
                ax.plot(steps[:len(means)], means, marker="o", markersize=2, label=algo)
                ax.fill_between(steps[:len(means)], lows, highs, alpha=0.15)
        for (baseline_level, algo), values in sorted(baselines.items()):
            if baseline_level == level:
                ax.axhline(
                    float(np.mean(values)),
                    color=BASELINE_COLORS[algo],
                    linestyle="--",
                    alpha=0.8,
                    label=f"{algo} baseline",
                )
        ax.set_title(level)
        ax.set_xlabel("Pasos totales")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        if index % ncols == 0:
            ax.set_ylabel("Tasa de éxito")
        if ax.lines:
            ax.legend()
    for ax in axes.flat[len(levels):]:
        ax.set_visible(False)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_iqm_bars(runs_root: Path, output: Path) -> Path:
    """Barras IQM de la tasa final con IC bootstrap entre semillas."""
    plt = _matplotlib()
    rows = discover_final_metrics(runs_root)
    by_group: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        group = _level_algo(row)
        by_group.setdefault(group, []).append(float(row["success_rate"]))
    groups = sorted(by_group)
    labels = [f"{level}\n{algo}" for level, algo in groups]
    estimates = []
    lower_errors = []
    upper_errors = []
    for group in groups:
        estimate, lo, hi = bootstrap_iqm_ci(by_group[group], seed=100)
        estimates.append(estimate)
        lower_errors.append(max(0.0, estimate - lo))
        upper_errors.append(max(0.0, hi - estimate))

    fig, ax = plt.subplots(figsize=(8, 5))
    yerr = np.asarray([lower_errors, upper_errors]) if groups else None
    ax.bar(labels, estimates, yerr=yerr, capsize=5)
    ax.set_ylabel("Tasa de éxito")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_death_causes(runs_root: Path, output: Path) -> Path:
    """Causas de muerte apiladas por nivel y algoritmo."""
    plt = _matplotlib()
    rows = discover_final_metrics(runs_root)
    causes = ("death_car", "death_truck", "death_camera", "timeout")
    labels = ("Coche", "Camión", "Cámara", "Timeout")
    by_group: dict[tuple[str, str], dict[str, list[float]]] = {}
    for row in rows:
        group = _level_algo(row)
        values = by_group.setdefault(group, {cause: [] for cause in causes})
        for cause in causes:
            values[cause].append(float(row.get(cause, 0)))

    groups = sorted(by_group)
    names = [f"{level}\n{algo}" for level, algo in groups]
    fig, ax = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(names))
    for cause, label in zip(causes, labels):
        values = [
            np.mean(by_group[group][cause]) if by_group[group][cause] else 0
            for group in groups
        ]
        ax.bar(names, values, bottom=bottom, label=label)
        bottom += np.asarray(values)
    ax.set_ylabel("Fracción de episodios")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_max_row_histogram(runs_root: Path, output: Path) -> Path:
    """Histogramas de fila máxima separados por nivel y algoritmo."""
    plt = _matplotlib()
    rows = discover_final_metrics(runs_root)
    by_level_algo: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        group = _level_algo(row)
        by_level_algo.setdefault(group, []).append(float(row["mean_max_row"]))

    levels = sorted({level for level, _ in by_level_algo}) or ["sin datos"]
    all_values = [value for values in by_level_algo.values() for value in values]
    bins = (
        np.histogram_bin_edges(all_values, bins=min(10, max(1, len(all_values))))
        if all_values
        else [0, 1]
    )
    fig, axes = plt.subplots(
        1,
        len(levels),
        figsize=(4 * len(levels), 5),
        sharey=True,
        squeeze=False,
    )
    for index, level in enumerate(levels):
        ax = axes[0, index]
        algos = sorted(algo for group_level, algo in by_level_algo if group_level == level)
        if algos:
            ax.hist(
                [by_level_algo[(level, algo)] for algo in algos],
                bins=bins,
                label=algos,
                edgecolor="black",
                alpha=0.65,
            )
            ax.legend()
        ax.set_title(level)
        ax.set_xlabel("Fila máxima media")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Número de ejecuciones")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_success_by_level(runs_root: Path, output: Path) -> Path:
    """Tasa de éxito por nivel y algoritmo."""
    plt = _matplotlib()
    groups: dict[tuple[str, str], list[float]] = {}
    for row in discover_final_metrics(runs_root):
        level, algo = _level_algo(row)
        groups.setdefault((level, algo), []).append(float(row["success_rate"]))

    algos = sorted({algo for _, algo in groups})
    levels = sorted({level for level, _ in groups})
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / max(1, len(algos))
    for i, algo in enumerate(algos):
        means = []
        lows = []
        highs = []
        for level in levels:
            values = groups.get((level, algo), [])
            if values:
                mean, lo, hi = bootstrap_mean_ci(values, seed=100)
                means.append(mean)
                lows.append(mean - lo)
                highs.append(hi - mean)
            else:
                means.append(0)
                lows.append(0)
                highs.append(0)
        x = np.arange(len(levels)) + (i - (len(algos) - 1) / 2) * width
        ax.bar(x, means, width=width, yerr=[lows, highs], capsize=3, label=algo)
    ax.set_xticks(np.arange(len(levels)), levels)
    ax.set_ylabel("Tasa de éxito")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_ppo_vs_maskable(runs_root: Path, output: Path) -> Path:
    """Curvas comparadas entre PPO y MaskablePPO en v3."""
    plt = _matplotlib()
    fig, ax = plt.subplots(figsize=(9, 5))
    for algo in ("ppo", "ppo_tuned", "maskable_ppo"):
        runs = [
            (level, rows)
            for level, name, rows in _runs(runs_root)
            if level == "v3" and name == algo
        ]
        rows_by_step: dict[int, list[float]] = {}
        for _, rows in runs:
            for row in rows:
                rows_by_step.setdefault(int(row["step"]), []).append(float(row["success_rate"]))
        if not rows_by_step:
            continue
        steps = sorted(rows_by_step)
        means = []
        lows = []
        highs = []
        for step in steps:
            mean, lo, hi = bootstrap_mean_ci(rows_by_step[step], seed=step)
            means.append(mean)
            lows.append(lo)
            highs.append(hi)
        ax.plot(steps, means, marker="o", markersize=2, label=algo)
        ax.fill_between(steps, lows, highs, alpha=0.15)
    ax.set_xlabel("Pasos totales")
    ax.set_ylabel("Tasa de éxito")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def make_all(runs_root: Path, output_dir: Path) -> list[Path]:
    """Genera las seis gráficas principales."""
    output_dir = Path(output_dir)
    return [
        plot_learning_curves(runs_root, output_dir / "01_learning_curves.png"),
        plot_iqm_bars(runs_root, output_dir / "02_iqm_success.png"),
        plot_death_causes(runs_root, output_dir / "03_death_causes.png"),
        plot_max_row_histogram(runs_root, output_dir / "04_max_row_histogram.png"),
        plot_success_by_level(runs_root, output_dir / "05_success_by_level.png"),
        plot_ppo_vs_maskable(runs_root, output_dir / "06_ppo_vs_maskable.png"),
    ]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="raíz de ejecuciones")
    parser.add_argument("--output", type=Path, default=Path("analysis/plots"), help="carpeta de salida")
    args = parser.parse_args(argv)
    paths = make_all(args.runs, args.output)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
