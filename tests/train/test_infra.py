"""Tests de la infraestructura de entrenamiento (train.py, evaluación, matriz, Optuna).

Usan CartPole y un entorno falso pequeño, así que no dependen de RoadCrossingEnv.
Tardan unos segundos: los entrenamientos son de unos pocos miles de pasos.
"""

from __future__ import annotations

import csv
import json

import gymnasium as gym
import numpy as np
import optuna
import pytest
from gymnasium import spaces

import run_matrix
import train as train_mod
import training.common as common
import training.evaluation as evaluation
from training.common import (
    EVAL_MAP_SEEDS,
    REPORT_SEEDS,
    TUNING_MAP_SEEDS,
    TUNING_SEEDS,
    AlgoConfig,
    parse_overrides,
    run_dir,
)
from training.eval_run import evaluate_run

C4_META_KEYS = {"algo", "level", "obs_version", "n_actions", "seed", "total_steps", "git_commit", "sb3", "created"}


# ---------------------------------------------------------------------------
# Entorno falso con las claves de info de RoadCrossingEnv (contrato C1)
# ---------------------------------------------------------------------------
class FakeCrossingEnv(gym.Env):
    """Acción 1 avanza una fila (meta en la fila 3); acción 2 muere atropellado;
    el resto no hace nada. Límite de 10 pasos. La acción 4 nunca es válida."""

    OBS_VERSION = "fake-v1"
    observation_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
    action_space = spaces.Discrete(5)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.row, self.t = 0, 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        action = int(action)
        dead = action == 2
        if action == 1:
            self.row += 1
        success = self.row >= 3
        terminated = dead or success
        truncated = not terminated and self.t >= 10
        info = {"max_row": self.row, "is_success": success, "death_reason": "car" if dead else None}
        reward = (0.1 if action == 1 else 0.0) + (1.0 if success else 0.0) - (1.0 if dead else 0.0)
        return self._obs(), reward, terminated, truncated, info

    def action_masks(self):
        return np.array([True, True, True, True, False])

    def _obs(self):
        return np.array([self.row / 3, self.t / 10, 0, 0], dtype=np.float32)


class FixedPolicy:
    def __init__(self, action):
        self.action = action

    def predict(self, obs, deterministic=True, **kwargs):
        return np.int64(self.action), None


@pytest.fixture
def fake_level(monkeypatch):
    def make_env(level):
        if level == "fake":
            return FakeCrossingEnv()
        return original(level)

    original = common.make_env
    for module in (common, evaluation, train_mod):
        monkeypatch.setattr(module, "make_env", make_env)
    monkeypatch.setattr(train_mod, "level_config_dict", lambda level: {"name": level})
    return "fake"


# ---------------------------------------------------------------------------
# Configuración y semillas
# ---------------------------------------------------------------------------
def test_seed_ranges_do_not_overlap():
    assert not set(TUNING_SEEDS) & set(REPORT_SEEDS)
    assert not set(EVAL_MAP_SEEDS) & set(TUNING_MAP_SEEDS)
    assert len(EVAL_MAP_SEEDS) == 50 and EVAL_MAP_SEEDS[0] == 10_000


@pytest.mark.parametrize("name", ["ppo", "ppo_ent", "ppo_ent_ft", "maskable_ppo", "dqn"])
def test_algo_configs_load_and_are_consistent(name):
    cfg = AlgoConfig.load(name)
    assert cfg.name == name
    train_mod.check_hyperparams(cfg)  # rollout múltiplo de batch_size


def test_ppo_defaults_match_design():
    hp = AlgoConfig.load("ppo").hyperparams
    assert AlgoConfig.load("ppo").n_envs == 8
    assert hp["n_steps"] == 256 and hp["batch_size"] == 256 and hp["n_epochs"] == 10
    assert hp["learning_rate"] == 3e-4 and hp["gamma"] == 0.99 and hp["gae_lambda"] == 0.95
    assert hp["clip_range"] == 0.2 and hp["ent_coef"] == 0.01
    assert hp["policy_kwargs"]["net_arch"] == [256, 256]


def test_tune_space_respects_batch_size():
    sc = optuna_config()
    base = AlgoConfig.load(sc["base"])
    for n_steps in sc["space"]["n_steps"]["choices"]:
        train_mod.check_hyperparams(base.with_overrides({"n_steps": n_steps}))


def test_bad_batch_size_is_rejected():
    cfg = AlgoConfig.load("ppo").with_overrides({"n_steps": 100})
    with pytest.raises(ValueError):
        train_mod.check_hyperparams(cfg)


def test_unknown_algo_config_is_explained():
    with pytest.raises(FileNotFoundError, match="disponibles"):
        AlgoConfig.load("no_existe")


def test_parse_overrides_types():
    assert parse_overrides(["learning_rate=1e-4", "n_epochs=5", "policy_kwargs={net_arch: [64, 64]}"]) == {
        "learning_rate": 1e-4,
        "n_epochs": 5,
        "policy_kwargs": {"net_arch": [64, 64]},
    }


def test_run_dir_follows_c4(tmp_path):
    assert run_dir("v3", "ppo", 101, tmp_path) == tmp_path / "v3" / "ppo" / "seed_101"
    assert run_dir("configs/levels/v2.yaml", "dqn", 0, tmp_path) == tmp_path / "v2" / "dqn" / "seed_0"


# ---------------------------------------------------------------------------
# Evaluación provisional (C5)
# ---------------------------------------------------------------------------
def test_provisional_evaluate_counts_outcomes(fake_level):
    always_forward = evaluation.provisional_evaluate(FixedPolicy(1), fake_level, [1, 2, 3])
    assert always_forward["success_rate"] == 1.0
    assert always_forward["mean_max_row"] == 3 and always_forward["mean_len"] == 3
    assert always_forward["timeout"] == 0 and always_forward["death_car"] == 0

    always_die = evaluation.provisional_evaluate(FixedPolicy(2), fake_level, [1, 2])
    assert always_die["success_rate"] == 0 and always_die["death_car"] == 1.0

    idle = evaluation.provisional_evaluate(FixedPolicy(0), fake_level, [1])
    assert idle["timeout"] == 1.0 and idle["mean_len"] == 10
    assert set(idle) == set(evaluation.C5_COLUMNS) - {"step"}


def test_describe_uses_spanish_number_format():
    text = evaluation.describe(
        {"success_rate": 0.832, "mean_max_row": 41.25, "mean_return": 4.5, "mean_len": 120.0}, 50
    )
    assert "83,2 % en 50 mapas" in text


def test_final_success_is_mean_of_last_three():
    history = [{"success_rate": x} for x in (0.0, 0.2, 0.4, 0.6, 0.8)]
    assert evaluation.final_success(history) == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# train.py de punta a punta
# ---------------------------------------------------------------------------
def test_train_cartpole_writes_c4(tmp_path):
    out = train_mod.train(
        "ppo", "cartpole", seed=0, steps=2048, n_envs=2, eval_every=1024, eval_maps=2,
        runs_root=tmp_path, subproc=False, verbose=0,
    )
    assert out == tmp_path / "cartpole" / "ppo" / "seed_0"
    assert {p.name for p in out.iterdir()} >= {"model.zip", "config.json", "eval.csv", "meta.json", "tb"}

    meta = json.loads((out / "meta.json").read_text())
    assert C4_META_KEYS <= set(meta)
    assert meta["algo"] == "ppo" and meta["n_actions"] == 2 and meta["seed"] == 0
    assert meta["total_steps"] >= 2048

    rows = list(csv.reader((out / "eval.csv").open()))
    assert rows[0] == evaluation.C5_COLUMNS
    assert [int(r[0]) for r in rows[1:]] == [1024, 2048]

    config = json.loads((out / "config.json").read_text())
    assert config["hyperparams"]["n_steps"] == 256 and config["pip_freeze"]

    with pytest.raises(FileExistsError):
        train_mod.train("ppo", "cartpole", seed=0, steps=512, runs_root=tmp_path, subproc=False, verbose=0)


def test_train_maskable_ppo_and_eval_run(tmp_path, fake_level):
    out = train_mod.train(
        "maskable_ppo", fake_level, seed=1, steps=1024, n_envs=2, eval_every=512, eval_maps=3,
        overrides={"n_steps": 128, "batch_size": 64}, runs_root=tmp_path, subproc=False, verbose=0,
    )
    meta = json.loads((out / "meta.json").read_text())
    assert meta["algo"] == "maskable_ppo" and meta["obs_version"] == "fake-v1" and meta["n_actions"] == 5

    result = evaluate_run(out, n_maps=3)
    assert 0.0 <= result["success_rate"] <= 1.0
    assert (out / "eval_final.json").exists()


def test_ent_schedule_is_linear_then_constant():
    sched = evaluation.EntCoefSchedule(start=0.1, final=0.01, decay_steps=500_000)
    assert sched.value(0) == pytest.approx(0.1)
    assert sched.value(250_000) == pytest.approx(0.055)
    assert sched.value(500_000) == sched.value(1_000_000) == 0.01


def test_train_applies_ent_schedule_on_every_update(tmp_path, monkeypatch):
    from stable_baselines3 import PPO

    used = []
    original = PPO.train

    def spy(self):
        used.append((self.num_timesteps, self.ent_coef))
        original(self)

    monkeypatch.setattr(PPO, "train", spy)
    out = train_mod.train(
        "ppo", "cartpole", seed=0, steps=2048, n_envs=2, eval_every=2048, eval_maps=1,
        overrides={"ent_coef": 0.1}, ent_final=0.01, ent_decay_steps=1024,
        runs_root=tmp_path, subproc=False, verbose=0,
    )
    assert [step for step, _ in used] == [512, 1024, 1536, 2048]
    assert [ent for _, ent in used] == pytest.approx([0.055, 0.01, 0.01, 0.01])
    config = json.loads((out / "config.json").read_text())
    assert config["ent_schedule"] == {"start": 0.1, "final": 0.01, "decay_steps": 1024}


def test_ppo_ent_is_ppo_with_ent_schedule():
    ppo, ent = AlgoConfig.load("ppo"), AlgoConfig.load("ppo_ent")
    assert ent.hyperparams == {**ppo.hyperparams, "ent_coef": 0.1}
    assert (ent.algo, ent.n_envs, ent.policy) == (ppo.algo, ppo.n_envs, ppo.policy)
    expected = {"start": 0.1, "final": 0.01, "decay_steps": 500_000}
    assert train_mod.ent_schedule_config(ent, None, None) == expected
    assert train_mod.ent_schedule_config(ent.with_overrides({"n_epochs": 5}), None, None) == expected
    assert train_mod.ent_schedule_config(ent, 0.02, 1000) == {"start": 0.1, "final": 0.02, "decay_steps": 1000}


def test_ent_schedule_rejects_bad_options():
    ppo = AlgoConfig.load("ppo")
    assert train_mod.ent_schedule_config(ppo, None, None) is None
    with pytest.raises(ValueError, match="juntos"):
        train_mod.ent_schedule_config(ppo, 0.01, None)
    with pytest.raises(ValueError, match="PPO"):
        train_mod.ent_schedule_config(AlgoConfig.load("dqn"), 0.01, 1000)
    with pytest.raises(ValueError, match="positivo"):
        train_mod.ent_schedule_config(ppo, 0.01, 0)


def short_run(root, algo="ppo", seed=0, **kwargs):
    return train_mod.train(
        algo, "cartpole", seed=seed, steps=1024, n_envs=2, eval_every=1024, eval_maps=1,
        runs_root=root, subproc=False, verbose=0, **kwargs,
    )


def test_init_from_starts_with_the_weights_of_the_other_run(tmp_path, monkeypatch):
    from stable_baselines3 import PPO

    base = short_run(tmp_path / "base", seed=7)
    start = {}
    original = PPO.learn

    def spy(self, *args, **kwargs):
        start.update(params=self.get_parameters(), ent_coef=self.ent_coef, steps=self.num_timesteps)
        start["params"]["policy"] = {k: v.clone() for k, v in start["params"]["policy"].items()}
        start["adam_steps"] = float(next(iter(start["params"]["policy.optimizer"]["state"].values()))["step"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(PPO, "learn", spy)
    out = short_run(
        tmp_path / "ft", seed=7, overrides={"ent_coef": 0.02},
        init_from=str(tmp_path / "base" / "cartpole" / "ppo" / "seed_{seed}"),
    )
    saved = PPO.load(base / "model.zip", device="cpu").get_parameters()
    assert all((start["params"]["policy"][k] == v).all() for k, v in saved["policy"].items())
    assert start["adam_steps"] == float(next(iter(saved["policy.optimizer"]["state"].values()))["step"]) > 0
    assert start["ent_coef"] == 0.02 and start["steps"] == 0  # hiperparámetros y cuenta, los de esta ejecución

    meta = json.loads((out / "meta.json").read_text())
    config = json.loads((out / "config.json").read_text())
    assert meta["total_steps"] == 1024
    assert config["init_from"] == meta["init_from"]
    assert config["init_from"]["run"] == base.as_posix() and config["init_from"]["total_steps"] == 1024
    assert json.loads((base / "config.json").read_text())["init_from"] is None


def test_init_from_is_checked_before_touching_the_output(tmp_path, fake_level):
    base = short_run(tmp_path)
    with pytest.raises(ValueError, match="misma carpeta"):
        short_run(tmp_path, init_from=str(base), overwrite=True)
    with pytest.raises(FileNotFoundError, match="falta model.zip"):
        short_run(tmp_path, init_from=str(tmp_path / "no_existe"), overwrite=True)
    with pytest.raises(ValueError, match="algo es 'ppo'"):
        short_run(tmp_path, algo="dqn", init_from=str(base))
    with pytest.raises(ValueError, match="obs_version es 'gym:CartPole-v1'"):
        train_mod.train("ppo", fake_level, seed=0, steps=512, init_from=str(base),
                        runs_root=tmp_path, subproc=False, verbose=0)
    assert (base / "model.zip").exists()
    assert [p.name for p in tmp_path.iterdir()] == ["cartpole"]


def test_ppo_ent_ft_is_ppo_starting_from_v1():
    ppo, ft = AlgoConfig.load("ppo"), AlgoConfig.load("ppo_ent_ft")
    assert ft.hyperparams == ppo.hyperparams  # ent_coef 0,01, donde acaba el calendario de ppo_ent
    assert (ft.algo, ft.n_envs, ft.policy, ft.ent_schedule) == (ppo.algo, ppo.n_envs, ppo.policy, None)
    assert ft.with_overrides({"n_epochs": 5}).init_from == ft.init_from == "runs/v1/ppo_ent/seed_{seed}"


def test_train_subproc_vec_env(tmp_path):
    """Con SubprocVecEnv (spawn), como en un entrenamiento real."""
    out = train_mod.train(
        "ppo", "cartpole", seed=3, steps=1024, n_envs=2, eval_every=1024, eval_maps=1,
        runs_root=tmp_path, subproc=True, verbose=0,
    )
    assert (out / "model.zip").exists()


# ---------------------------------------------------------------------------
# run_matrix.py y tune_optuna.py
# ---------------------------------------------------------------------------
def test_parse_seeds():
    assert run_matrix.parse_seeds(["100-104"]) == [100, 101, 102, 103, 104]
    assert run_matrix.parse_seeds(["0", "1"]) == [0, 1]
    assert run_matrix.parse_seeds(["0,2-3"]) == [0, 2, 3]


def test_matrix_uses_level_budget_and_skips_finished(tmp_path, capsys):
    jobs = run_matrix.build_jobs(["ppo", "dqn"], ["v1", "v3"], [100, 101], None, [], tmp_path)
    assert len(jobs) == 8
    assert {j["steps"] for j in jobs if j["level"] == "v3"} == {2_000_000}
    assert {j["steps"] for j in jobs if j["level"] == "v1"} == {1_000_000}

    finished = run_dir("v3", "ppo", 100, tmp_path)
    finished.mkdir(parents=True)
    (finished / "meta.json").write_text("{}")
    run_matrix.main(["--algos", "ppo", "--levels", "v3", "--seeds", "100-101", "--runs-dir", str(tmp_path), "--dry-run"])
    assert "1 ya terminadas, 1 pendientes" in capsys.readouterr().out


def optuna_config():
    import tune_optuna

    return tune_optuna.load_study_config(common.ALGOS_DIR / "tune_ppo.yaml")


def test_optuna_study_config_matches_design():
    sc = optuna_config()
    assert sc["level"] == "v3" and sc["n_trials"] == 20
    assert sc["chunks"] == 5 and sc["chunk_steps"] == 100_000
    assert tuple(sc["seeds"]) == TUNING_SEEDS
    assert range(*sc["eval_map_seeds"]) == range(TUNING_MAP_SEEDS[0], TUNING_MAP_SEEDS[-1] + 1)


def test_optuna_suggest_and_tuned_yaml(tmp_path):
    import tune_optuna

    sc = optuna_config()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(lambda t: tune_optuna.suggest(t, sc["space"])["learning_rate"], n_trials=3)
    out = tmp_path / "ppo_tuned.yaml"
    tune_optuna.write_tuned_config(study, AlgoConfig.load("ppo"), sc, "v3", out)
    tuned = AlgoConfig.load(str(out))
    assert tuned.name == "ppo_tuned" and tuned.algo == "ppo"
    assert 1e-5 <= tuned.hyperparams["learning_rate"] <= 1e-3
    assert tuned.hyperparams["batch_size"] == 256  # lo no ajustado se hereda de ppo.yaml
