"""Generación del mapa: copia de la sección "Map generation" de core.js.

Cada fila nueva es, con la misma probabilidad, de coches, de camiones o de
bosque. El ORDEN en que se piden números aleatorios es parte del contrato:
los colores de los vehículos y la altura de los árboles no le sirven de nada
al simulador, pero hay que sacarlos igualmente. Si no, todos los números
siguientes se desplazan y, a partir de la primera fila, el mapa sería otro.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import LevelConfig
from .hitboxes import MAX_TILE, MIN_TILE, TILE_SIZE
from .rng import Mulberry32, rand_int, random_element

VEHICLE_COLORS = (0xA52523, 0xBDB638, 0x78B14B)
TREE_HEIGHTS = (20, 45, 60)
LANE_SPEEDS = (125, 156, 188)  # px/s


@dataclass
class Row:
    """Una fila del mapa. La fila de índice r está en y = r * 42 px."""

    type: str  # "car", "truck" o "forest"
    direction: bool = True  # True: los vehículos van hacia +x (derecha)
    speed: float = 0.0  # velocidad base en px/s
    vehicles: list = field(default_factory=list)  # [(casilla inicial, color)]
    trees: list = field(default_factory=list)  # [(casilla, altura)]
    tree_tiles: frozenset = frozenset()  # casillas con árbol, para buscar rápido
    removed: bool = False  # True cuando la fila queda muy atrás y se borra
    # Posición de los vehículos de esta fila en los arrays del simulador:
    # sus x están en CrossingSim._vx[v_start:v_end]
    v_start: int = 0
    v_end: int = 0

    def to_json(self) -> dict:
        """Misma forma que los metadatos de core.js (para el test de mapas)."""
        if self.type == "forest":
            return {"type": "forest", "trees": [{"tileIndex": t, "height": h} for t, h in self.trees]}
        return {
            "type": self.type,
            "direction": self.direction,
            "speed": self.speed,
            "vehicles": [
                {"initialTileIndex": tile, "color": color, "x": tile * TILE_SIZE}
                for tile, color in self.vehicles
            ],
        }


def _random_free_tile(rand, occupied: set) -> int:
    """Casilla aleatoria que no esté ocupada (JS: do { ... } while (occupied.has(tile)))."""
    while True:
        tile = rand_int(rand, MIN_TILE, MAX_TILE)
        if tile not in occupied:
            return tile


def _forest(rand) -> Row:
    """Fila de bosque con 4 árboles en casillas distintas."""
    occupied = set()
    trees = []
    for _ in range(4):
        tile = _random_free_tile(rand, occupied)
        occupied.add(tile)
        height = random_element(rand, TREE_HEIGHTS)  # no se usa, pero hay que sacarlo
        trees.append((tile, height))
    return Row(type="forest", trees=trees, tree_tiles=frozenset(t for t, _ in trees))


def _lane(rand, kind: str, count: int, gap: int) -> Row:
    """Carril con `count` vehículos separados al menos `gap` casillas libres."""
    direction = random_element(rand, (True, False))
    speed = random_element(rand, LANE_SPEEDS)
    occupied = set()
    vehicles = []
    for _ in range(count):
        tile = _random_free_tile(rand, occupied)
        occupied.update(range(tile - gap, tile + gap + 1))  # la casilla y su margen
        color = random_element(rand, VEHICLE_COLORS)  # no se usa, pero hay que sacarlo
        vehicles.append((tile, color))
    return Row(type=kind, direction=direction, speed=speed, vehicles=vehicles)


def generate_row(rand, cfg: LevelConfig) -> Row:
    # En core.js, si hay trenes o ríos, se sacan números extra antes de elegir
    # el tipo de fila. Aquí aún no están (fase 2).
    if cfg.water or cfg.trains:
        raise NotImplementedError("Trenes y ríos llegan en la fase 2")
    kind = random_element(rand, ("car", "truck", "forest"))
    if kind == "car":
        return _lane(rand, "car", count=3, gap=1)
    if kind == "truck":
        return _lane(rand, "truck", count=2, gap=2)
    return _forest(rand)


def generate_rows(rand, cfg: LevelConfig, amount: int) -> list:
    return [generate_row(rand, cfg) for _ in range(amount)]


def generate_map(cfg: LevelConfig, seed: int, amount: int) -> list:
    """Las primeras `amount` filas del mapa de una semilla (para el test de mapas)."""
    return generate_rows(Mulberry32(seed), cfg, amount)
