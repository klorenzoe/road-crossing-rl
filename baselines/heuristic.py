"""Heurística: la referencia que PPO tiene que superar (sección 5 del diseño).

Solo usa el vector de observación (361 valores), nunca el simulador ni `info`.
Por eso también sirve de diagnóstico: si cruza, la observación basta para cruzar.

En cada paso, sin memoria de los anteriores:

1. Lee de la rejilla los árboles y los vehículos (posición en px y velocidad).
2. Ordena las acciones por la ruta más corta entre los árboles hasta la última
   fila visible. A igualdad: adelante, esperar y el lado más cercano al centro.
3. Elige la primera que sobrevive `depth` saltos de 0,2 s, suponiendo que los
   vehículos mantienen su velocidad.

`depth=2` (+0,2 y +0,4 s) es la heurística oficial. `depth=4` es una referencia
extra, más fuerte.

Lo que no sabe:
- La cámara de v3 (obs[357]) no se tiene en cuenta.
- Los vehículos fuera del tablero no se ven hasta que entran, así que en las
  columnas ±8 puede llegar uno sin aviso.
- Con speedup, la velocidad sube un 2 % por fila durante la predicción.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from envs.obs import BLOCKED, GRID_SHAPE, N_COLS, N_ROWS, OCCUPANCY, ROWS_BEHIND, SPEED, SPEED_SCALE
from sim.hitboxes import DT, MAX_TILE, PLAYER_HALF_X, PLAYER_HALF_Y, STEP_TICKS, TILE_SIZE, VEHICLE_HALF

# (filas, columnas) que mueve cada acción: quieto, adelante, atrás, izquierda, derecha
MOVES = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1))
IDLE, FORWARD = 0, 1

PLAYER_ROW, PLAYER_COL = ROWS_BEHIND, N_COLS // 2
GRID_VALUES = N_ROWS * N_COLS * len((BLOCKED, OCCUPANCY, SPEED))
COLUMN = GRID_VALUES + 3  # obs[360]: columna absoluta / 8

MARGIN = 1.0  # px de holgura lateral
# La observación no dice si es coche o camión: se usa el más profundo de los dos
REACH_Y = PLAYER_HALF_Y + max(half_y for _, half_y in VEHICLE_HALF.values())
UNREACHABLE = N_ROWS * N_COLS

_TICKS = np.arange(1, STEP_TICKS + 1)
_PROGRESS = _TICKS / STEP_TICKS


def _vehicle_intervals(occupancy: np.ndarray, blocked: np.ndarray) -> list:
    """[(izquierda, derecha)] de los vehículos de una fila, en px desde el jugador.

    Un grupo de casillas ocupadas seguidas cuenta como un solo bloque, y las
    fracciones de sus extremos dan los bordes exactos. Donde el vehículo puede
    seguir fuera de lo visible se da la casilla entera por ocupada.
    """
    intervals = []
    col = 0
    while col < N_COLS:
        if occupancy[col] <= 0:
            col += 1
            continue
        first = col
        while col < N_COLS and occupancy[col] > 0:
            col += 1
        last = col - 1

        left = (first - PLAYER_COL + 0.5 - occupancy[first]) * TILE_SIZE
        right = (last - PLAYER_COL - 0.5 + occupancy[last]) * TILE_SIZE
        if first == last or first == 0 or blocked[first - 1]:
            left = (first - PLAYER_COL - 0.5) * TILE_SIZE
        if first == last or last == N_COLS - 1 or blocked[last + 1]:
            right = (last - PLAYER_COL + 0.5) * TILE_SIZE
        intervals.append((left, right))
    return intervals


def _row_speed(speeds: np.ndarray) -> float:
    """Velocidad con signo de la fila, en px/s (0 si no hay tráfico)."""
    return float(speeds[np.abs(speeds).argmax()]) * SPEED_SCALE


def _route_distance(blocked: np.ndarray) -> np.ndarray:
    """Saltos que faltan desde cada casilla hasta la última fila visible, sin contar el tráfico."""
    distance = np.full(blocked.shape, UNREACHABLE)
    queue = deque()
    for col in np.flatnonzero(~blocked[-1]):
        distance[-1, col] = 0
        queue.append((N_ROWS - 1, int(col)))
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in MOVES[1:]:
            r, c = row + d_row, col + d_col
            if 0 <= r < N_ROWS and 0 <= c < N_COLS and not blocked[r, c] and distance[r, c] == UNREACHABLE:
                distance[r, c] = distance[row, col] + 1
                queue.append((r, c))
    return distance


class _Scene:
    """Lo que la heurística entiende de una observación."""

    def __init__(self, obs: np.ndarray):
        obs = np.asarray(obs, dtype=np.float64)
        grid = obs[:GRID_VALUES].reshape(GRID_SHAPE)
        self.blocked = grid[:, :, BLOCKED] > 0.5
        self.speeds = [_row_speed(row[:, SPEED]) for row in grid]
        self.vehicles = [_vehicle_intervals(row[:, OCCUPANCY], row[:, BLOCKED] > 0.5) for row in grid]
        self.tile = round(obs[COLUMN] * MAX_TILE)

    def land(self, row: int, col: int, jump: int, action: int):
        """Casilla donde acaba el salto número `jump` (0 = ahora), o None si choca."""
        d_row, d_col = MOVES[action]
        to_row, to_col = row + d_row, col + d_col
        if not (0 <= to_row < N_ROWS and 0 <= to_col < N_COLS) or self.blocked[to_row, to_col]:
            return None

        x = (col - PLAYER_COL + d_col * _PROGRESS) * TILE_SIZE
        time = (jump * STEP_TICKS + _TICKS) * DT
        for r in {row, to_row}:
            in_reach = np.abs((r - row - d_row * _PROGRESS) * TILE_SIZE) <= REACH_Y
            shift = self.speeds[r] * time
            for left, right in self.vehicles[r]:
                hit = (x + PLAYER_HALF_X + MARGIN >= left + shift) & (x - PLAYER_HALF_X - MARGIN <= right + shift)
                if (in_reach & hit).any():
                    return None
        return to_row, to_col

    def survives(self, row: int, col: int, jump: int, action: int, depth: int) -> bool:
        """¿Hay alguna forma de seguir vivo `depth` saltos empezando por `action`?"""
        landing = self.land(row, col, jump, action)
        if landing is None:
            return False
        return depth <= 1 or any(self.survives(*landing, jump + 1, a, depth - 1) for a in range(len(MOVES)))

    def actions_by_route(self) -> list:
        """Acciones que no chocan con árboles ni bordes, de mejor a peor ruta."""
        distance = _route_distance(self.blocked)
        ranked = []
        for action, (d_row, d_col) in enumerate(MOVES):
            cell = PLAYER_ROW + d_row, PLAYER_COL + d_col
            if not self.blocked[cell]:
                key = (distance[cell], action != FORWARD, action != IDLE, abs(self.tile + d_col))
                ranked.append((key, action))
        return [action for _, action in sorted(ranked)]


class HeuristicPolicy:
    """Avanza si el hueco seguirá libre; si no, espera o se aparta. Interfaz `predict` de SB3."""

    def __init__(self, depth: int = 2):
        if depth < 1:
            raise ValueError(f"depth debe ser al menos 1, no {depth}")
        self.depth = depth

    def predict(self, obs, state=None, episode_start=None, deterministic: bool = True):
        """`deterministic` se acepta por compatibilidad: siempre es determinista."""
        scene = _Scene(obs)
        actions = scene.actions_by_route()
        # Si nada sobrevive `depth` saltos, se conforma con aguantar menos
        for depth in range(self.depth, 0, -1):
            for action in actions:
                if scene.survives(PLAYER_ROW, PLAYER_COL, 0, action, depth):
                    return action, None
        return actions[0], None  # sin salida: sigue la ruta
