"""Números aleatorios idénticos a los de core.js.

El juego genera el mapa con mulberry32, un generador pequeño que, dada una
semilla, produce siempre la misma secuencia de números en [0, 1). Si Python
saca exactamente los mismos números que JavaScript, los dos generan el mismo
mapa con la misma semilla.

La dificultad: JavaScript hace las operaciones de bits (`| 0`, `>>> 0`,
`Math.imul`) con enteros de 32 bits, y Python tiene enteros sin límite. Por
eso aquí, después de cada operación, nos quedamos con los 32 bits bajos con
`& 0xFFFFFFFF`. Así salen los mismos bits que en JavaScript.
"""

from __future__ import annotations

import math

MASK32 = 0xFFFFFFFF  # 32 bits a 1: "x & MASK32" se queda con los 32 bits bajos


def imul(a: int, b: int) -> int:
    """Math.imul de JavaScript: multiplica y se queda con los 32 bits bajos."""
    return (a * b) & MASK32


class Mulberry32:
    """Generador con semilla. Cada llamada devuelve un float en [0, 1)."""

    def __init__(self, seed: int):
        self.state = seed & MASK32  # JS: seed >>> 0

    def __call__(self) -> float:
        # Cada línea es la traducción de la línea de JS del comentario
        # JS: state = (state + 0x6d2b79f5) | 0
        self.state = (self.state + 0x6D2B79F5) & MASK32
        s = self.state
        # JS: t = Math.imul(state ^ (state >>> 15), 1 | state)
        t = imul(s ^ (s >> 15), 1 | s)
        # JS: t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & MASK32) ^ t
        # JS: return ((t ^ (t >>> 14)) >>> 0) / 4294967296
        return ((t ^ (t >> 14)) & MASK32) / 4294967296


def runtime_seed(seed: int) -> int:
    """Semilla del segundo generador de core.js (tiempos de los trenes)."""
    return ((seed & MASK32) ^ 0x9E3779B9) & MASK32


# Ayudantes con los mismos nombres y fórmulas que en core.js.
# `rand` es cualquier función que devuelva un float en [0, 1).


def rand_int(rand, lo: int, hi: int) -> int:
    """Entero aleatorio entre lo y hi, ambos incluidos."""
    return lo + math.floor(rand() * (hi - lo + 1))


def random_element(rand, items):
    """Un elemento aleatorio de la lista."""
    return items[math.floor(rand() * len(items))]


def js_round(x: float) -> int:
    """Math.round de JavaScript: los empates (x.5) redondean hacia arriba.

    No vale round() de Python: redondea los empates al par (round(2.5) == 2).
    """
    f = math.floor(x)
    return f + 1 if x - f >= 0.5 else f
