"""Tests del simulador por sí solo (sin JS): reglas básicas y contratos."""

from __future__ import annotations

import numpy as np
import pytest

from sim import CrossingSim, LevelConfig, load_level
from sim.hitboxes import STEP_TICKS, TILE_SIZE
from sim.rng import js_round


def test_js_round_ties_go_up():
    assert [js_round(x) for x in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)] == [-2, -1, 0, 1, 2, 3]
    assert js_round(-0.4) == 0 and js_round(3.49) == 3


def test_levels_load():
    for level in ("v0", "v1", "v2", "v3"):
        cfg = load_level(level)
        assert cfg.name == level
        assert cfg.episode["target_row"] == 50
    assert load_level("v0").vehicleSpeedScale == 0.6
    assert load_level("v3").cameraScroll is True


def test_phase_2_mechanics_are_refused():
    with pytest.raises(NotImplementedError):
        CrossingSim(LevelConfig(trains=True), 0)


def test_jump_is_exactly_twelve_ticks():
    sim = CrossingSim("v0", 3)  # la fila 0 siempre es hierba: moverse de lado es seguro
    sim.step(4)
    assert sim.tick_count == STEP_TICKS
    assert sim.px == TILE_SIZE and sim.tile == 1 and sim.move is None


def test_invalid_moves_act_as_idle():
    sim = CrossingSim("v1", 0)
    mask = sim.valid_actions()
    assert mask[0] and not mask[2]  # la fila -1 está fuera del tablero
    ev = sim.step(2)
    assert not ev.moved and sim.row == 0 and sim.tick_count == STEP_TICKS


def test_border():
    sim = CrossingSim("v1", 0)
    for _ in range(8):
        assert sim.step(3).moved
    assert sim.tile == -8
    assert not sim.valid_actions()[3]
    assert not sim.step(3).moved


def test_reset_reproduces_the_episode():
    sim = CrossingSim("v2", 11)
    actions = [1, 0, 1, 3, 1, 1, 4, 1] * 5
    first = [sim.step(a) for a in actions]
    s1 = sim.state()
    sim.reset(11)
    second = [sim.step(a) for a in actions]
    assert first == second and sim.state() == s1


def test_state_contract_c2():
    s = CrossingSim("v3", 4).state()
    assert set(s) == {"t", "time", "seed", "player", "camera", "speed_multiplier", "rows", "dead", "death_reason"}
    assert [r["index"] for r in s["rows"]] == list(range(-1, 6))
    assert s["rows"][0]["type"] == "grass"
    assert s["camera"]["enabled"] is True


def test_valid_actions_is_a_bool_mask():
    mask = CrossingSim("v1", 0).valid_actions()
    assert mask.dtype == np.bool_ and mask.shape == (5,)


def test_ascii_drawing():
    from sim.ascii import render_ascii

    text = render_ascii(CrossingSim("v3", 3))
    assert "P" in text and "fila   0 hierba" in text and "cámara" in text


def test_replay_file_records_the_ending(tmp_path):
    import json

    from sim.replay import save_replay

    data = save_replay("v1", 1000, [1] * 50, tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text()) == data
    sim = CrossingSim("v1", 1000)
    for a in data["actions"]:
        sim.step(a)
    assert data["expected"]["dead"] == sim.game_over
    assert data["expected"]["max_row"] == sim.max_row
    assert len(data["actions"]) <= 50  # se para al morir
