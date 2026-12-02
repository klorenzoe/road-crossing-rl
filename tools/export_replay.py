"""Juega una partida en el simulador de Python y la guarda para verla en el navegador.

    python tools/export_replay.py --level v1 --seed 7 --policy survivor
    make serve   # y abre la URL que imprime

Políticas de prueba (hasta que haya agentes entrenados):
  survivor  casi siempre avanza y mira dos pasos por delante (hace trampa: ver action_policies.py)
  random    acciones al azar, con más probabilidad de "adelante"
  forward   siempre adelante
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from action_policies import random_actions, survivor_actions  # noqa: E402
from sim import load_level  # noqa: E402
from sim.replay import save_replay  # noqa: E402

REPLAYS = ROOT / "environment_JS" / "replays"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", default="v1")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--policy", choices=["survivor", "random", "forward"], default="survivor")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out", help="por defecto: environment_JS/replays/<nivel>_<política>_<semilla>.json")
    args = parser.parse_args()

    cfg = load_level(args.level)
    rng = np.random.default_rng(args.seed)
    if args.policy == "survivor":
        actions = survivor_actions(cfg, args.seed, rng, args.steps)
    elif args.policy == "random":
        actions = random_actions(rng, args.steps)
    else:
        actions = [1] * args.steps

    out = Path(args.out).resolve() if args.out else REPLAYS / f"{args.level}_{args.policy}_{args.seed}.json"
    data = save_replay(cfg, args.seed, actions, out, label=f"política {args.policy}")
    exp = data["expected"]
    end = f"muere ({exp['reason']})" if exp["dead"] else "sigue vivo"
    print(f"{out.relative_to(ROOT)}: {exp['steps']} pasos, fila máx {exp['max_row']}, {end}")
    try:
        rel = out.resolve().relative_to(ROOT / "environment_JS")
        print(f"Ábrelo con `make serve` en: http://127.0.0.1:8000/?replay={rel.as_posix()}")
    except ValueError:
        print("Guárdalo dentro de environment_JS/ para poder abrirlo en el navegador.")


if __name__ == "__main__":
    main()
