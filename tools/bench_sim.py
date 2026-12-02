"""Velocidad del simulador: decisiones (pasos de 0,2 s = 12 ticks) por segundo.

    python tools/bench_sim.py [--steps 50000] [--min 5000]    # o: make bench

Juega acciones aleatorias en cada nivel, reiniciando con otra semilla al
morir, y falla (código de salida 1) si algún nivel no llega a --min pasos/s.
El diseño pide superar 5.000 pasos/s en un solo proceso (subtarea F0.2).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim import CrossingSim  # noqa: E402


def bench(level: str, steps: int) -> tuple:
    rng = np.random.default_rng(0)
    actions = rng.choice(5, size=steps, p=[0.2, 0.4, 0.1, 0.15, 0.15]).tolist()
    sim = CrossingSim(level, 0)
    episodes, seed = 1, 0
    t0 = time.perf_counter()
    for a in actions:
        if sim.step(a).dead:
            seed += 1
            episodes += 1
            sim.reset(seed)
    elapsed = time.perf_counter() - t0
    return steps / elapsed, episodes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--min", type=float, default=5_000)
    args = parser.parse_args()

    ok = True
    for level in ("v0", "v1", "v2", "v3"):
        rate, episodes = bench(level, args.steps)
        flag = "OK" if rate >= args.min else "LENTO"
        ok &= rate >= args.min
        print(f"{level}: {rate:8.0f} pasos/s  ({episodes} episodios)  {flag}")
    print(f"Objetivo: {args.min:.0f} pasos/s por proceso")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
