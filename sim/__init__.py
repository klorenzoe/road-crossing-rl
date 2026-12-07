"""Port a Python, sin gráficos, del juego Road Crossing (fase 0).

    from sim import CrossingSim
    sim = CrossingSim("v1", seed=7)   # nivel (configs/levels/) y semilla del mapa
    eventos = sim.step(1)             # 0 quieto, 1 adelante, 2 atrás, 3 izq., 4 der.
    sim.state()                       # estado crudo (contrato C2)

Archivos:
    crossing_sim.py  el simulador (las reglas del juego)
    rows.py          generación del mapa
    rng.py           números aleatorios idénticos a los de JavaScript
    hitboxes.py      constantes del tablero, el tiempo y las hitboxes
    config.py        configuración de los niveles (YAML)
    trace.py         trazas para los tests de paridad
    debug.py         simulador que anota cómo murió el jugador (casos límite)
    ascii.py         dibujo del estado en texto
    replay.py        guarda una partida para verla en el navegador
"""

from .config import LevelConfig, load_level
from .crossing_sim import CrossingSim, StepEvents

__all__ = ["CrossingSim", "LevelConfig", "StepEvents", "load_level"]
