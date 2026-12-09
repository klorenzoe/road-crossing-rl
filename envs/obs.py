"""Observación del MDP: rejilla egocéntrica 7 × 17 × 3 + 4 extras (decisión D6).

    obs = build_obs(sim.state(), cfg)     # np.ndarray (361,) float32 en [-1, 1]

La usan RoadCrossingEnv y el adaptador del navegador, así que la política ve
lo mismo al entrenar que al jugar. Por eso build_obs es una función PURA sobre
el estado crudo (contrato C2): no usa CrossingSim, solo el dict/JSON.

Disposición del vector (el adaptador y la heurística dependen de ella):

    obs[:357] = grid.ravel()  con grid[i, j, k] (orden C):
        i = 0..6   fila del mapa  player.row - 1 + i   (el jugador está en i = 1)
        j = 0..16  casilla        player.tile - 8 + j  (el jugador está en j = 8)
        k = 0      bloqueado: árbol, fuera del tablero o fila inaccesible -> 1
        k = 1      ocupación: fracción de la casilla cubierta por hitboxes (0-1)
        k = 2      velocidad efectiva con signo de la fila / 500 px/s (0 sin tráfico)
    obs[357] margen hasta la zona mortal de la cámara, 0-1 (1 si está desactivada)
    obs[358] multiplicador de speedup normalizado, 0-1 (0 si está desactivado)
    obs[359] fracción de pasos restantes, 0-1
    obs[360] columna absoluta del jugador / 8, de -1 a 1

Si cambias cualquier cosa de esta lista, cambia también OBS_VERSION: el
adaptador se niega a cargar un modelo entrenado con otra versión.
"""

from __future__ import annotations

import numpy as np

from sim.config import load_level
from sim.hitboxes import MAX_TILE, MIN_TILE, TILE_SIZE

OBS_VERSION = "grid-7x17x3+4-v1"

ROWS_BEHIND = 1
ROWS_AHEAD = 5
N_ROWS = ROWS_BEHIND + 1 + ROWS_AHEAD  # 7
N_COLS = MAX_TILE - MIN_TILE + 1  # 17
N_CHANNELS = 3
GRID_SHAPE = (N_ROWS, N_COLS, N_CHANNELS)
N_EXTRAS = 4
OBS_SIZE = N_ROWS * N_COLS * N_CHANNELS + N_EXTRAS  # 361

BLOCKED, OCCUPANCY, SPEED = 0, 1, 2
SPEED_SCALE = 500.0  # px/s; la máxima real en fase 1 es 188 x 2 = 376
TRAFFIC_ROWS = ("car", "truck")

# Desplazamiento de cada columna de la rejilla respecto a la casilla del jugador
_COL_OFFSETS = np.arange(-(N_COLS // 2), N_COLS // 2 + 1)  # -8..8


def _row_lookup(raw_state: dict) -> dict:
    """{índice de fila: fila}. C2 garantiza "como mínimo" r-1..r+5, en cualquier orden."""
    return {row["index"]: row for row in raw_state.get("rows", [])}


def _occupancy(vehicles: list, tiles: np.ndarray) -> np.ndarray:
    """Fracción de cada casilla de `tiles` cubierta por alguna hitbox (0-1)."""
    centers = tiles * float(TILE_SIZE)
    lo = centers - TILE_SIZE / 2
    hi = centers + TILE_SIZE / 2
    covered = np.zeros(len(tiles))
    for v in vehicles:
        x, half = float(v["x"]), float(v["half_len"])
        covered += np.clip(np.minimum(hi, x + half) - np.maximum(lo, x - half), 0.0, None)
    return np.clip(covered / TILE_SIZE, 0.0, 1.0)


def _fill_row(cell: np.ndarray, row: dict | None, row_index: int, tiles: np.ndarray, on_board: np.ndarray):
    """Rellena cell[17, 3] con los tres canales de una fila del mapa."""
    cell[~on_board, BLOCKED] = 1.0
    # Fila inaccesible: detrás de la salida, ya borrada o sin datos
    if row_index < 0 or row is None or row.get("removed") or row["type"] == "unknown":
        cell[:, BLOCKED] = 1.0
        return
    kind = row["type"]
    if kind == "forest":
        cell[np.isin(tiles, row.get("trees", [])), BLOCKED] = 1.0
    elif kind in TRAFFIC_ROWS:
        cell[on_board, OCCUPANCY] = _occupancy(row.get("vehicles", []), tiles[on_board])
        cell[:, SPEED] = row["direction"] * row["speed"] / SPEED_SCALE
    # "grass": nada que marcar


def build_obs(raw_state: dict, cfg) -> np.ndarray:
    """Vector de observación (361,) float32 en [-1, 1] a partir del estado crudo C2.

    `cfg` es un LevelConfig (o cualquier cosa que acepte load_level: 'v0'..'v3'
    o la ruta a un YAML; mejor pasar el LevelConfig ya cargado, que es más
    rápido). Se usa para max_steps y para normalizar el speedup.
    """
    cfg = load_level(cfg)
    player = raw_state["player"]
    row, tile = int(player["row"]), int(player["tile"])

    rows = _row_lookup(raw_state)
    tiles = tile + _COL_OFFSETS
    on_board = (tiles >= MIN_TILE) & (tiles <= MAX_TILE)

    grid = np.zeros(GRID_SHAPE, dtype=np.float64)
    for i in range(N_ROWS):
        r = row - ROWS_BEHIND + i
        _fill_row(grid[i], rows.get(r), r, tiles, on_board)

    # --- extras
    camera = raw_state.get("camera") or {}
    if camera.get("enabled"):
        death_rows = float(camera["death_rows"])
        death_line = float(camera["y_rows"]) - death_rows
        cam_margin = (row - death_line) / death_rows
    else:
        cam_margin = 1.0

    if cfg.speedup and cfg.speedupMax > 1:
        speedup = (float(raw_state["speed_multiplier"]) - 1.0) / (cfg.speedupMax - 1.0)
    else:
        speedup = 0.0

    max_steps = cfg.episode["max_steps"]
    steps_left = 1.0 - raw_state["t"] / max_steps

    column = tile / MAX_TILE

    extras = np.clip([cam_margin, speedup, steps_left], 0.0, 1.0)
    obs = np.concatenate([grid.ravel(), extras, [column]])
    return np.clip(obs, -1.0, 1.0).astype(np.float32)
