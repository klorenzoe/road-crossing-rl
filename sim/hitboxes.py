"""Constantes del tablero, del tiempo y de las hitboxes.

Son copia exacta de las del principio de environment_JS/core.js.
Si cambias una aquí, cámbiala también allí (y al revés).
"""

# --- Tablero -----------------------------------------------------------------
# El tablero tiene 17 casillas de ancho, de la -8 a la 8, y cada casilla mide
# 42 px. Las posiciones se guardan en píxeles: casilla 3 -> x = 3 * 42 = 126.
TILE_SIZE = 42
MIN_TILE = -8
MAX_TILE = 8

# Las filas que quedan más de 20 por detrás de la fila máxima se borran
ROWS_KEPT_BEHIND = 20
# Las filas nuevas se generan de 20 en 20
ROWS_PER_CHUNK = 20

# --- Tiempo ------------------------------------------------------------------
# El juego avanza en "ticks" fijos de 1/60 s. Un salto dura exactamente 12
# ticks (0,2 s). Se cuentan con un entero: sumar 1/60 doce veces en coma
# flotante no da exactamente 0,2 y podría salir un tick de más.
DT = 1 / 60
STEP_TICKS = 12

# --- Vehículos ---------------------------------------------------------------
# Un vehículo que sale por un lado (más allá de x = ±420) reaparece en el otro
ROW_BEGIN = (MIN_TILE - 2) * TILE_SIZE  # -420
ROW_END = (MAX_TILE + 2) * TILE_SIZE  # 420

# Hitboxes: media anchura (x) y media profundidad (y) en px, medidas de las
# mallas 3D del juego original.
PLAYER_HALF_X = 7.5  # el pollo mide 15 x 15
PLAYER_HALF_Y = 7.5
VEHICLE_HALF = {
    "car": (30, 16.5),  # coche: 60 x 33
    "truck": (50, 17.5),  # camión: 100 x 35
}

# --- Acciones ----------------------------------------------------------------
# Discrete(5): el número de la acción es su posición en esta tupla
ACTIONS = ("idle", "forward", "backward", "left", "right")
