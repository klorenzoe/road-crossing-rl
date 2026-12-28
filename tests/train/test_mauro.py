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
    assert stats.summarize_success(tmp_path)["dqn"]["n"] == 1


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
