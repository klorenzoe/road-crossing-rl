"""Tests de tools/eval_baselines.py (issue #11), siempre en mapas de ajuste."""

import pytest

from analysis.stats import discover_final_metrics
from evaluate import evaluate_model
from tools.eval_baselines import POLICIES, evaluate_policy, write_baseline
from training.common import TUNING_MAP_SEEDS

MAPS = TUNING_MAP_SEEDS[:8]


@pytest.mark.parametrize("name", POLICIES)
def test_mapa_a_mapa_da_lo_mismo_que_evaluate_model(name):
    metrics = evaluate_policy(POLICIES[name](), "v1", MAPS)
    metrics.pop("max_success_len")
    assert metrics == pytest.approx(evaluate_model(POLICIES[name](), "v1", MAPS))


def test_exito_mas_lento():
    slowest = evaluate_policy(POLICIES["heuristic"](), "v0", MAPS)["max_success_len"]
    assert 50 <= slowest <= 300  # 50 filas: al menos 50 saltos
    assert evaluate_policy(POLICIES["random"](), "v0", MAPS)["max_success_len"] is None


def test_stats_lee_el_resultado(tmp_path):
    result = write_baseline("heuristic", "v0", MAPS, root=tmp_path)
    (row,) = discover_final_metrics(tmp_path)
    assert row.pop("run") == str(tmp_path / "v0" / "heuristic" / "seed_0")
    assert row == result
    assert row["n_maps"] == len(MAPS)
