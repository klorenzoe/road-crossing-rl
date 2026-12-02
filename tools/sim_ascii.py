"""Ver una partida del simulador en la terminal, paso a paso.

    python tools/sim_ascii.py --level v3 --seed 7 --policy survivor [--delay 0.2]
    python tools/sim_ascii.py --replay environment_JS/replays/demo_v1.json

Mismas políticas que tools/export_replay.py. Con --delay 0 imprime todos los pasos de golpe.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from action_policies import random_actions, survivor_actions  # noqa: E402
from sim import CrossingSim, LevelConfig, load_level  # noqa: E402
from sim.ascii import render_ascii  # noqa: E402

ACTION_NAMES = ["quieto", "adelante", "atrás", "izquierda", "derecha"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policy", choices=["survivor", "random", "forward"], default="survivor")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--replay", help="JSON escrito por tools/export_replay.py")
    parser.add_argument("--delay", type=float, default=0.2, help="segundos entre pasos (0.2 = tiempo real)")
    args = parser.parse_args()

    if args.replay:
        data = json.loads(Path(args.replay).read_text(encoding="utf-8"))
        cfg = LevelConfig.from_dict({**data["cfg"], "name": data["level"]})
        seed, actions = data["seed"], data["actions"]
    else:
        cfg, seed = load_level(args.level), args.seed
        rng = np.random.default_rng(seed)
        if args.policy == "survivor":
            actions = survivor_actions(cfg, seed, rng, args.steps)
        elif args.policy == "random":
            actions = random_actions(rng, args.steps)
        else:
            actions = [1] * args.steps

    sim = CrossingSim(cfg, seed)
    live = args.delay > 0 and sys.stdout.isatty()
    frames = [("inicio", render_ascii(sim))]
    for a in actions:
        sim.step(a)
        frames.append((ACTION_NAMES[a], render_ascii(sim)))
        if sim.game_over:
            break

    for action, frame in frames:
        if live:
            print("\033[2J\033[H", end="")  # borra la terminal
        print(f"{cfg.name} · semilla {seed} · acción: {action}\n{frame}\n")
        if live:
            time.sleep(args.delay)


if __name__ == "__main__":
    main()
