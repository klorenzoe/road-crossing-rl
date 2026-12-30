"""Pruebas del trabajo independiente de Mauro: evaluación, estadísticas y sensibilidad DQN."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

import dqn_sensitivity
import evaluate
from analysis import plots, stats


class SuccessPolicy:
    def predict(self, obs, deterministic=True, **kwargs):
        return np.int64(1), None


class FixedDeathPolicy:
    def predict(self, obs, deterministic=True, **kwargs):
        return np.int64(2), None


class FixedCrossingEnv(gym.Env):
    action_space = spaces.Discrete(5)
    observation_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.row = 0
        self.steps = 0
        return np.zeros(2, dtype=np.float32), {"map_seed": seed}

    def step(self, action):
        self.steps += 1
        if int(action) == 2:
            terminated = True
            truncated = False
            return np.zeros(2, dtype=np.float32), -1.0, terminated, truncated, {
                "is_success": False,
                "max_row": self.row,
                "death_reason": "car",
            }
        self.row += 1
        success = self.row >= 3
        terminated = success
        truncated = not success and self.steps >= 3
        return np.zeros(2, dtype=np.float32), 0.1 if not success else 1.0, terminated, truncated, {
            "is_success": success,
            "max_row": self.row,
            "death_reason": None,
        }


@pytest.fixture
def fake_evaluate(monkeypatch):
    monkeypatch.setattr("training.common.make_env", lambda level: FixedCrossingEnv())


def test_evaluate_model_fixed_seeds(fake_evaluate):
    result = evaluate.evaluate_model(SuccessPolicy(), "fake", [10_000, 10_001])
    assert result["success_rate"] == 1.0
    assert result["mean_max_row"] == 3.0
    assert result["mean_len"] == 3.0
    assert result["timeout"] == 0.0
    assert set(result) == {
        "success_rate", "mean_max_row", "mean_return", "mean_len",
        "death_car", "death_truck", "death_camera", "timeout",
    }


def test_evaluate_model_counts_deaths(fake_evaluate):
    result = evaluate.evaluate_model(FixedDeathPolicy(), "fake", [10_000, 10_001])
    assert result["success_rate"] == 0.0
    assert result["death_car"] == 1.0
    assert result["timeout"] == 0.0


def test_bootstrap_ci_and_iqm_are_reproducible():
    values = [0.1, 0.2, 0.8, 0.9]
    first = stats.bootstrap_mean_ci(values, seed=7)
    second = stats.bootstrap_mean_ci(values, seed=7)
    assert first == second
    assert 0 <= first[1] <= first[0] <= first[2] <= 1
    assert stats.iqm(values) == pytest.approx(0.5)
    repeated = [0, 0, 0, 1, 1]
    assert stats.iqm(repeated) == pytest.approx(1 / 3)
    iqm_first = stats.bootstrap_iqm_ci(values, seed=7)
    iqm_second = stats.bootstrap_iqm_ci(values, seed=7)
    assert iqm_first == iqm_second
    assert iqm_first[0] == pytest.approx(0.5)
    assert stats.bootstrap_iqm_ci(repeated, seed=7)[0] == pytest.approx(1 / 3)


def test_read_eval_csv_and_summarize(tmp_path):
    run = tmp_path / "v3" / "dqn" / "seed_100"
    run.mkdir(parents=True)
    with (run / "eval.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "step", "success_rate", "mean_max_row", "mean_return", "mean_len",
            "death_car", "death_truck", "death_camera", "timeout",
        ])
        writer.writerow([25000, 0.4, 20, 2.0, 100, 0.2, 0.1, 0.1, 0.2])
    (run / "eval_final.json").write_text(
        json.dumps({
            "level": "v3",
            "success_rate": 0.4,
            "mean_max_row": 20,
        }),
        encoding="utf-8",
    )
    rows = stats.read_eval_csv(run / "eval.csv")
    assert rows[0]["success_rate"] == 0.4
    assert stats.summarize_success(tmp_path)["v3"]["dqn"]["n"] == 1


def test_summarize_success_does_not_pool_levels(tmp_path):
    for level, success_rate in (("v0", 0.2), ("v3", 0.8)):
        run = tmp_path / level / "dqn" / "seed_0"
        run.mkdir(parents=True)
        (run / "eval_final.json").write_text(
            json.dumps({"level": level, "success_rate": success_rate}),
            encoding="utf-8",
        )

    summary = stats.summarize_success(tmp_path)
    assert summary["v0"]["dqn"]["mean"] == pytest.approx(0.2)
    assert summary["v3"]["dqn"]["mean"] == pytest.approx(0.8)


def test_final_metrics_with_level_mismatch_are_ignored(tmp_path):
    run = tmp_path / "v3" / "ppo" / "seed_100"
    run.mkdir(parents=True)
    (run / "eval_final.json").write_text(
        json.dumps({"level": "v0", "success_rate": 1.0}),
        encoding="utf-8",
    )

    assert stats.discover_final_metrics(tmp_path) == []
    assert stats.summarize_success(tmp_path) == {}


def _write_final(run_root, level, algo, seed, metrics):
    run = run_root / level / algo / f"seed_{seed}"
    run.mkdir(parents=True)
    (run / "eval_final.json").write_text(
        json.dumps({"level": level, **metrics}),
        encoding="utf-8",
    )


def _write_eval_csv(run_root, level, algo, seed, success_rate):
    run = run_root / level / algo / f"seed_{seed}"
    run.mkdir(parents=True)
    with (run / "eval.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "success_rate"])
        writer.writerow([25_000, success_rate])


def _capture_plot_close(monkeypatch):
    plt = plots._matplotlib()
    closed_figures = []
    original_close = plt.close
    monkeypatch.setattr(plots, "_matplotlib", lambda: plt)
    monkeypatch.setattr(plt, "close", lambda figure: closed_figures.append(figure))
    return plt, closed_figures, original_close


def test_iqm_plot_uses_iqm_and_keeps_levels_separate(tmp_path, monkeypatch):
    for seed, success_rate in enumerate((0.0, 0.1, 0.2, 0.9, 1.0)):
        _write_final(tmp_path, "v3", "dqn", seed, {"success_rate": success_rate})
    _write_final(tmp_path, "v0", "dqn", 0, {"success_rate": 0.7})
    plt, figures, original_close = _capture_plot_close(monkeypatch)

    plots.plot_iqm_bars(tmp_path, tmp_path / "iqm.png")

    try:
        bars = figures[0].axes[0].patches
        assert [bar.get_height() for bar in bars] == pytest.approx([0.7, 0.4])
        assert [tick.get_text() for tick in figures[0].axes[0].get_xticklabels()] == [
            "v0\ndqn",
            "v3\ndqn",
        ]
    finally:
        plt.close = original_close
        original_close(figures[0])


def test_learning_curves_include_per_level_baseline_lines(tmp_path, monkeypatch):
    _write_eval_csv(tmp_path, "v0", "ppo", 0, 0.4)
    _write_eval_csv(tmp_path, "v3", "ppo", 0, 0.5)
    _write_final(tmp_path, "v0", "random", 0, {"success_rate": 0.1})
    _write_final(tmp_path, "v3", "heuristic", 0, {"success_rate": 0.6})
    _write_final(tmp_path, "v1", "heuristic_d4", 0, {"success_rate": 0.8})
    plt, figures, original_close = _capture_plot_close(monkeypatch)

    plots.plot_learning_curves(tmp_path, tmp_path / "curves.png")

    try:
        axes = {axis.get_title(): axis for axis in figures[0].axes}
        assert set(axes) == {"v0", "v3"}
        v0_labels = axes["v0"].get_legend_handles_labels()[1]
        v3_labels = axes["v3"].get_legend_handles_labels()[1]
        assert "random baseline" in v0_labels
        assert "heuristic baseline" in v3_labels
        assert axes["v0"].lines[-1].get_color() == plots.BASELINE_COLORS["random"]
        assert axes["v3"].lines[-1].get_color() == plots.BASELINE_COLORS["heuristic"]
    finally:
        plt.close = original_close
        original_close(figures[0])


def test_death_causes_plot_keeps_levels_separate(tmp_path, monkeypatch):
    _write_final(
        tmp_path,
        "v0",
        "dqn",
        0,
        {"death_car": 1.0, "death_truck": 0.0, "death_camera": 0.0, "timeout": 0.0},
    )
    _write_final(
        tmp_path,
        "v3",
        "dqn",
        0,
        {"death_car": 0.0, "death_truck": 1.0, "death_camera": 0.0, "timeout": 0.0},
    )
    plt, figures, original_close = _capture_plot_close(monkeypatch)

    plots.plot_death_causes(tmp_path, tmp_path / "deaths.png")

    try:
        labels = [tick.get_text() for tick in figures[0].axes[0].get_xticklabels()]
        assert labels == ["v0\ndqn", "v3\ndqn"]
        assert all(tick.get_rotation() == 35 for tick in figures[0].axes[0].get_xticklabels())
    finally:
        plt.close = original_close
        original_close(figures[0])


def test_max_row_histogram_has_one_panel_per_level(tmp_path, monkeypatch):
    _write_final(tmp_path, "v0", "dqn", 0, {"mean_max_row": 4.0})
    _write_final(tmp_path, "v3", "dqn", 0, {"mean_max_row": 20.0})
    plt, figures, original_close = _capture_plot_close(monkeypatch)

    plots.plot_max_row_histogram(tmp_path, tmp_path / "max-row.png")

    try:
        assert [axis.get_title() for axis in figures[0].axes] == ["v0", "v3"]
    finally:
        plt.close = original_close
        original_close(figures[0])


def test_ppo_comparison_uses_only_v3_runs(tmp_path, monkeypatch):
    _write_eval_csv(tmp_path, "v0", "ppo", 0, 0.2)
    _write_eval_csv(tmp_path, "v3", "ppo", 0, 0.8)
    plt, figures, original_close = _capture_plot_close(monkeypatch)

    plots.plot_ppo_vs_maskable(tmp_path, tmp_path / "ppo.png")

    try:
        lines = figures[0].axes[0].lines
        assert len(lines) == 1
        assert list(lines[0].get_ydata()) == pytest.approx([0.8])
    finally:
        plt.close = original_close
        original_close(figures[0])


def test_dqn_sensitivity_build_commands(tmp_path):
    commands = dqn_sensitivity.build_commands(
        [0.1, 0.2],
        [0, 1],
        "v3",
        20_000,
        tmp_path,
    )
    assert len(commands) == 2
    assert "--hp" in commands[0]
    assert "exploration_fraction=0.1" in commands[0]
    assert "exploration_fraction=0.2" in commands[1]
    assert dqn_sensitivity.fraction_label(0.1) == "0p1"
