"""Busca los casos límite dirigidos de la batería de paridad.

    python tools/find_edge_cases.py   # escribe tests/parity/edge_cases.json

El diseño pide probar situaciones raras concretas (atropello a mitad de
salto, roce con un camión...). En vez de montarlas a mano, este script
juega muchas partidas en Python y se queda con la primera que muestra cada
situación. Cada caso guarda nivel, semilla y acciones, y un bloque `expect`
que test_parity.py vuelve a comprobar, para que un caso no deje de mostrar
lo que se buscaba sin que nadie se entere.

Todo usa semillas fijas: ejecutarlo otra vez produce exactamente el mismo
archivo. Solo hace falta volver a ejecutarlo si cambian las reglas del juego.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from action_policies import random_actions, survivor_actions  # noqa: E402
from sim import load_level  # noqa: E402
from sim.debug import DebugSim  # noqa: E402

OUT = ROOT / "tests" / "parity" / "edge_cases.json"


def play(cfg, seed, actions):
    """Juega las acciones hasta morir. Devuelve el simulador y las acciones jugadas."""
    sim = DebugSim(cfg, seed)
    played = []
    for a in actions:
        played.append(a)
        if sim.step(a).dead:
            break
    return sim, played


def find_death(levels, condition, max_seeds=3000):
    """Primera partida aleatoria que termina en una muerte que cumple `condition`."""
    for seed in range(max_seeds):
        for level in levels:
            actions = random_actions(np.random.default_rng(seed), 200)
            sim, played = play(load_level(level), seed, actions)
            if sim.game_over and condition(sim.death_info):
                return level, seed, played, sim
    raise RuntimeError("No se encontró ningún caso")


def case(name, level, cfg, seed, actions, expect, note):
    return {"name": name, "level": level, "cfg": cfg.game_dict(), "seed": seed,
            "actions": actions, "expect": expect, "note": note}


def main() -> None:
    cases = []
    v1, v3 = load_level("v1"), load_level("v3")

    # 1. Atropello en la fila de destino a mitad de un salto hacia delante
    level, seed, actions, sim = find_death(
        ["v1", "v2"], lambda info: info.get("destination_row") and info.get("move") == "forward"
    )
    cases.append(case(
        "atropello_fila_destino", level, load_level(level), seed, actions,
        {"dead": True, "death_info": {"destination_row": True, "move": "forward"}},
        "Muere a mitad de un salto hacia delante por un vehículo de la fila de destino.",
    ))

    # 2. Roce lateral con un camión: el menor solapamiento que encontremos
    best = None
    for seed in range(1500):
        for level in ("v1", "v2"):
            actions = random_actions(np.random.default_rng(seed), 200)
            sim, played = play(load_level(level), seed, actions)
            if sim.death_reason == "truck":
                overlap = sim.death_info["overlap_x"]
                if best is None or overlap < best[0]:
                    best = (overlap, level, seed, played)
    overlap, level, seed, actions = best
    cases.append(case(
        "roce_lateral_camion", level, load_level(level), seed, actions,
        {"dead": True, "reason": "truck", "max_overlap_x": 3.0},
        f"Atropello por camión con un solapamiento horizontal de solo {overlap:.3f} px.",
    ))

    # 3. Un vehículo recién reaparecido atropella al jugador. No puede
    # reaparecer justo encima: reaparece en x = ±420, su caja llega como
    # mucho a ±370 y el jugador nunca pasa de ±343,5.
    level, seed, actions, sim = find_death(
        ["v1", "v2", "v0"], lambda info: 0 <= info.get("ticks_since_wrap", 10**9) <= 30
    )
    cases.append(case(
        "reaparicion_y_atropello", level, load_level(level), seed, actions,
        {"dead": True, "max_ticks_since_wrap": 30},
        f"Un vehículo reaparece en el extremo y atropella al jugador "
        f"{sim.death_info['ticks_since_wrap']} ticks después.",
    ))

    # 4. Movimientos contra el borde y hacia la fila -1 (la fila 0 es hierba: segura)
    cases.append(case(
        "movimiento_contra_borde", "v1", v1, 3, [3] * 10 + [4] * 18 + [2, 2] + [3] * 8,
        {"dead": False, "invalid_moves_min": 6},
        "En la fila 0: 10 a la izquierda (2 contra el borde), 18 a la derecha "
        "(2 contra el borde), 2 atrás (fila -1).",
    ))

    # 5. Movimientos contra un árbol: una semilla cuya fila 1 tenga árbol en la casilla 0
    seed = next(s for s in range(200) if 0 in DebugSim(v1, s)._row_at(1).tree_tiles)
    cases.append(case(
        "movimiento_contra_arbol", "v1", v1, seed, [1, 1, 1, 3, 1, 4, 4, 1],
        {"invalid_moves_min": 3},
        "La fila 1 es bosque con un árbol en la casilla 0: los primeros 'adelante' se ignoran.",
    ))

    # 6. Muerte por cámara: quieto en v3 hasta que la cámara lo alcanza
    for seed in range(200):
        sim, actions = play(v3, seed, [0] * 200)
        if sim.death_reason == "camera":
            break
    cases.append(case(
        "muerte_por_camara_quieto", "v3", v3, seed, actions,
        {"dead": True, "reason": "camera"},
        "Quieto en la fila 0 hasta que la cámara lo alcanza (tick exacto del límite).",
    ))

    # 7. Muerte por cámara después de avanzar (la cámara sigue al jugador y acelera)
    rng = np.random.default_rng(7)
    for seed in range(300):
        moves = survivor_actions(v3, seed, rng, 40, forward_bias=0.9) + [0] * 120
        sim, actions = play(v3, seed, moves)
        if sim.death_reason == "camera" and sim.max_row >= 15:
            break
    cases.append(case(
        "muerte_por_camara_tras_avanzar", "v3", v3, seed, actions,
        {"dead": True, "reason": "camera", "max_row_min": 15},
        "Avanza más de 15 filas (la cámara lo sigue y acelera) y luego se queda quieto.",
    ))

    # 8. Speedup en su tope: v2 con un speedup muy fuerte para llegar pronto al tope
    cap = load_level("v2")
    cap.name = "v2-tope"
    cap.speedupPerRow = 0.1  # x2 ya en la fila 10
    rng = np.random.default_rng(8)
    for seed in range(300):
        moves = survivor_actions(cap, seed, rng, 120, forward_bias=0.8, target_row=16)
        sim, actions = play(cap, seed, moves + [0] * 20)
        if sim.max_row >= 12:
            break
    cases.append(case(
        "speedup_en_el_tope", "v2-tope", cap, seed, actions,
        {"max_row_min": 12, "mult_at_end": 2.0},
        "v2 con speedupPerRow=0,1: el multiplicador llega a su tope (x2) en la fila 10 y sigue jugando.",
    ))

    # 9. Partida larga: genera filas nuevas y borra las que quedan atrás
    rng = np.random.default_rng(9)
    for seed in range(300):
        sim, actions = play(v1, seed, survivor_actions(v1, seed, rng, 300, forward_bias=0.75))
        if sim.max_row >= 40:
            break
    cases.append(case(
        "partida_larga_limpieza_filas", "v1", v1, seed, actions,
        {"max_row_min": 40},
        "Supera la fila 40: genera filas nuevas y elimina las que quedan 20 filas por detrás.",
    ))

    OUT.write_text(json.dumps({"cases": cases}, indent=1) + "\n", encoding="utf-8")
    for c in cases:
        print(f"{c['name']:32s} {c['level']:8s} semilla={c['seed']:<6} pasos={len(c['actions'])}")


if __name__ == "__main__":
    main()
