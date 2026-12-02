"""Simulador sin gráficos: el port a Python de environment_JS/core.js.

Contrato C1:

    sim = CrossingSim("v1", seed=7)
    eventos = sim.step(1)       # 0 quieto, 1 adelante, 2 atrás, 3 izq., 4 der.
    sim.state()                 # estado crudo (contrato C2)
    sim.valid_actions()         # máscara de acciones válidas

REGLA DE ORO: cada cuenta con decimales se escribe EXACTAMENTE en el mismo
orden que en core.js. En coma flotante, (a * b) * c puede no dar lo mismo
que a * (b * c) en el último decimal, y esa diferencia, repetida miles de
veces, acabaría separando las dos versiones del juego. Si cambias una
fórmula aquí, cámbiala igual en core.js y ejecuta `make parity`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import load_level
from .hitboxes import (
    ACTIONS,
    DT,
    MAX_TILE,
    MIN_TILE,
    PLAYER_HALF_X,
    PLAYER_HALF_Y,
    ROW_BEGIN,
    ROW_END,
    ROWS_KEPT_BEHIND,
    ROWS_PER_CHUNK,
    STEP_TICKS,
    TILE_SIZE,
    VEHICLE_HALF,
)
from .rng import Mulberry32, js_round
from .rows import generate_rows


@dataclass
class StepEvents:
    """Lo que pasó durante un step()."""

    new_rows: int  # filas nuevas superadas (lo que sube la fila máxima)
    dead: bool
    death_reason: Optional[str]  # "car", "truck", "camera" o None
    moved: bool  # False si la acción era "quieto" o un movimiento inválido


def _lerp(x: float, y: float, t: float) -> float:
    """Interpolación lineal, misma fórmula que THREE.MathUtils.lerp."""
    return (1 - t) * x + t * y


def _overlaps(ax, ay, ahx, ahy, bx, by, bhx, bhy) -> bool:
    """¿Se tocan dos cajas? (centro y media anchura/profundidad de cada una).

    Tocarse justo en el borde ya cuenta como choque, igual que en el juego
    original (THREE.Box3).
    """
    return not (
        ax + ahx < bx - bhx  # a está entera a la izquierda de b
        or ax - ahx > bx + bhx  # a está entera a la derecha de b
        or ay + ahy < by - bhy  # a está entera por debajo de b
        or ay - ahy > by + bhy  # a está entera por encima de b
    )


class CrossingSim:
    """Un pollo cruzando una carretera infinita. Mecánicas de la fase 1."""

    def __init__(self, cfg="v1", seed: int = 0):
        self.cfg = load_level(cfg)
        if self.cfg.trains or self.cfg.water:
            raise NotImplementedError("Trenes y ríos llegan en la fase 2")
        self.seed = seed
        self.reset(seed)

    # ------------------------------------------------------------- reinicio

    def reset(self, seed: Optional[int] = None) -> dict:
        """Empieza una partida nueva. Sin semilla, repite la de la última."""
        if seed is not None:
            self.seed = seed & 0xFFFFFFFF
        self._rand = Mulberry32(self.seed)

        # Mapa. rows[i] es la fila i + 1; la fila 0 y las negativas son
        # hierba sin nada, así que no se guardan.
        self.rows = []
        self.first_active_row = 0  # índice en rows de la primera fila no borrada

        # Vehículos. En vez de guardar cada coche en su fila, sus datos van en
        # arrays de numpy para moverlos todos de golpe en cada tick (mucho más
        # rápido que un bucle de Python). Cada fila sabe qué tramo es suyo
        # (row.v_start:row.v_end). Como las filas se añaden al final y se
        # borran por el principio, los vehículos vivos son siempre el final de
        # los arrays: desde _v_active_from hasta el último.
        self._vx = np.empty(0)  # posición x de cada vehículo (px)
        self._vspeed = np.empty(0)  # velocidad base con signo (+ derecha, - izquierda)
        self._vfwd = np.empty(0, dtype=bool)  # True si va hacia la derecha
        self._v_active_from = 0

        # Jugador
        self.px = 0.0  # posición en px (cambia suavemente durante el salto)
        self.py = 0.0
        self.row = 0  # fila y casilla: solo cambian al terminar el salto
        self.tile = 0
        self.max_row = 0  # la puntuación
        self.move = None  # dirección del salto en curso, o None si está parado
        self.move_tick = 0  # ticks que lleva el salto (1..12)
        self.start_x = 0.0  # desde dónde empezó el salto
        self.start_y = 0.0

        # Cámara (solo importa si cameraScroll está activado)
        self.cam_y = 0.0  # centro de la cámara, en px
        self.game_time = 0.0

        self.tick_count = 0  # ticks de 1/60 s desde el reinicio
        self.steps = 0  # llamadas a step() desde el reinicio
        self.game_over = False
        self.death_reason = None

        self._add_rows()
        return self.state()

    # ---------------------------------------------------------------- filas

    def _row_at(self, row_index: int):
        """La fila row_index, o None si es hierba (<= 0) o aún no existe.

        Ojo: en Python rows[-1] devuelve la ÚLTIMA fila, mientras que en JS
        metadata[-1] es undefined. Por eso se comprueba el rango a mano.
        """
        if row_index < 1 or row_index > len(self.rows):
            return None
        return self.rows[row_index - 1]

    def _add_rows(self) -> None:
        """Genera 20 filas más y añade sus vehículos a los arrays."""
        new_rows = generate_rows(self._rand, self.cfg, ROWS_PER_CHUNK)
        xs, speeds, fwds = [], [], []
        n = len(self._vx)
        for row in new_rows:
            row.v_start = n
            for tile, _color in row.vehicles:
                xs.append(float(tile * TILE_SIZE))
                speeds.append(row.speed if row.direction else -row.speed)
                fwds.append(row.direction)
                n += 1
            row.v_end = n
        self.rows.extend(new_rows)
        self._vx = np.concatenate([self._vx, xs])
        self._vspeed = np.concatenate([self._vspeed, speeds])
        self._vfwd = np.concatenate([self._vfwd, np.array(fwds, dtype=bool)])

    def _cleanup_rows(self) -> None:
        """Borra las filas que quedan más de 20 por detrás de la fila máxima."""
        keep_from = self.max_row - ROWS_KEPT_BEHIND
        while self.first_active_row < len(self.rows) and self.first_active_row + 1 < keep_from:
            self.rows[self.first_active_row].removed = True
            self.first_active_row += 1
            # Sus vehículos dejan de moverse: avanza el inicio del tramo vivo
            if self.first_active_row < len(self.rows):
                self._v_active_from = self.rows[self.first_active_row].v_start
            else:
                self._v_active_from = len(self._vx)

    # ---------------------------------------------------------- movimientos

    def speed_multiplier(self) -> float:
        """Con speedup, todo va un 2 % más rápido por fila máxima, con un tope."""
        if not self.cfg.speedup:
            return 1
        return min(self.cfg.speedupMax, 1 + self.cfg.speedupPerRow * self.max_row)

    def _is_valid_move(self, direction: str) -> bool:
        """Mismas reglas que el juego: no salirse del tablero ni atravesar árboles."""
        row, tile = self.row, self.tile
        if direction == "forward":
            row += 1
        elif direction == "backward":
            row -= 1
        elif direction == "left":
            tile -= 1
        elif direction == "right":
            tile += 1
        else:
            return False

        if row == -1 or tile < MIN_TILE or tile > MAX_TILE:
            return False  # fila -1 o borde del tablero
        target = self._row_at(row)
        if target is not None and target.removed:
            return False  # fila ya borrada
        if target is not None and target.type == "forest" and tile in target.tree_tiles:
            return False  # árbol
        return True

    def request_move(self, direction: str) -> bool:
        """Empieza un salto si es posible. Un solo salto a la vez: no hay cola."""
        if self.game_over or self.move is not None:
            return False
        if not self._is_valid_move(direction):
            return False
        self.move = direction
        self.move_tick = 0
        self.start_x = self.px
        self.start_y = self.row * TILE_SIZE
        return True

    def valid_actions(self) -> np.ndarray:
        """bool[5]: qué acciones tendrían efecto. "Quieto" siempre es válida."""
        mask = np.zeros(len(ACTIONS), dtype=bool)
        mask[0] = True
        if not self.game_over and self.move is None:
            for i in range(1, len(ACTIONS)):
                mask[i] = self._is_valid_move(ACTIONS[i])
        return mask

    def _end_game(self, reason: str) -> None:
        if self.game_over:
            return  # solo cuenta la primera causa de muerte
        self.game_over = True
        self.death_reason = reason
        self.move = None
        self.move_tick = 0

    # ------------------------------------------------- un tick (1/60 s)

    def _animate_vehicles(self, delta: float) -> None:
        """Mueve todos los vehículos vivos a la vez; los que salen reaparecen."""
        a = self._v_active_from
        x = self._vx[a:]
        fwd = self._vfwd[a:]
        # JS: distance = rowData.speed * scale * multiplier * delta
        # La velocidad ya lleva el signo de la dirección: restar d es
        # exactamente lo mismo que sumar -d, también en coma flotante.
        d = self._vspeed[a:] * self.cfg.vehicleSpeedScale * self.speed_multiplier() * delta
        # JS (hacia la derecha):   x = x > ROW_END ? ROW_BEGIN : x + distance
        # JS (hacia la izquierda): x = x < ROW_BEGIN ? ROW_END : x - distance
        # Se mira la x ANTES de moverla, como en el juego.
        wrap_right = fwd & (x > ROW_END)
        wrap_left = ~fwd & (x < ROW_BEGIN)
        new_x = x + d
        new_x[wrap_right] = ROW_BEGIN
        new_x[wrap_left] = ROW_END
        self._vx[a:] = new_x

    def _animate_player(self) -> None:
        """Avanza el salto en curso un tick (1/12 del salto)."""
        if self.move is None:
            return
        self.move_tick += 1
        progress = self.move_tick / STEP_TICKS  # de 1/12 a 12/12

        # Destino: siempre el centro de una casilla
        end_x = js_round(self.start_x / TILE_SIZE) * TILE_SIZE
        end_y = self.start_y
        if self.move == "left":
            end_x -= TILE_SIZE
        if self.move == "right":
            end_x += TILE_SIZE
        if self.move == "forward":
            end_y += TILE_SIZE
        if self.move == "backward":
            end_y -= TILE_SIZE

        self.px = _lerp(self.start_x, end_x, progress)
        self.py = _lerp(self.start_y, end_y, progress)

        if self.move_tick >= STEP_TICKS:
            self._step_completed()

    def _step_completed(self) -> None:
        """Fin del salto: actualiza fila, casilla y fila máxima."""
        direction = self.move
        self.move = None
        self.move_tick = 0
        if direction == "forward":
            self.row += 1
        if direction == "backward":
            self.row -= 1
        self.tile = js_round(self.px / TILE_SIZE)
        self.max_row = max(self.max_row, self.row)
        if self.row > len(self.rows) - 10:  # quedan menos de 10 filas por delante
            self._add_rows()

    def _update_camera(self, delta: float) -> None:
        cfg = self.cfg
        if not cfg.cameraScroll:
            self.cam_y = self.py  # sin cámara que avanza, simplemente sigue al jugador
            return

        self.game_time += delta
        # Pasado el periodo de gracia, avanza sola
        if self.game_time > cfg.cameraGrace:
            self.cam_y += cfg.cameraSpeed * TILE_SIZE * self.speed_multiplier() * delta
        # Si el jugador va por delante, lo alcanza poco a poco
        if self.py > self.cam_y:
            self.cam_y += (self.py - self.cam_y) * min(1, delta * 4)
        # Si el jugador se queda demasiado atrás, muere
        if self.py < self.cam_y - cfg.cameraDeathRows * TILE_SIZE:
            self._end_game("camera")

    def _rows_to_check(self) -> list:
        """Filas donde puede haber choque: la actual y, si salta, la de destino."""
        rows = [self.row]
        if self.move == "forward":
            rows.append(self.row + 1)
        if self.move == "backward":
            rows.append(self.row - 1)
        return rows

    def _hit_test(self) -> None:
        """¿Toca el pollo algún vehículo?"""
        for row_index in self._rows_to_check():
            row = self._row_at(row_index)
            if row is None or row.removed or row.type == "forest":
                continue
            half_x, half_y = VEHICLE_HALF[row.type]
            row_y = row_index * TILE_SIZE
            for k in range(row.v_start, row.v_end):
                vx = float(self._vx[k])
                if _overlaps(self.px, self.py, PLAYER_HALF_X, PLAYER_HALF_Y, vx, row_y, half_x, half_y):
                    self._end_game(row.type)
                    return

    def tick(self) -> None:
        """Un tick de 1/60 s. El orden es el mismo que en core.js: no lo cambies."""
        if self.game_over:
            return
        self.tick_count += 1
        self._animate_vehicles(DT)
        self._animate_player()
        self._update_camera(DT)
        self._hit_test()
        self._cleanup_rows()

    # ------------------------------------------------- una decisión (C1)

    def step(self, action: int) -> StepEvents:
        """Una decisión del agente: 12 ticks (0,2 s), o menos si muere antes.

        Un movimiento inválido cuenta como "quieto", igual que en el juego.
        """
        before = self.max_row
        moved = False
        if not self.game_over:
            self.steps += 1
            action = int(action)
            if action != 0:
                moved = self.request_move(ACTIONS[action])
            ticks = STEP_TICKS if (moved or self.move is not None) else self.cfg.idleTicks
            for _ in range(ticks):
                if self.game_over:
                    break
                self.tick()
        return StepEvents(self.max_row - before, self.game_over, self.death_reason, moved)

    # ------------------------------------------------- estado crudo (C2)

    def _row_state(self, row_index: int) -> dict:
        if row_index <= 0:
            return {"index": row_index, "type": "grass"}
        row = self._row_at(row_index)
        if row is None:
            return {"index": row_index, "type": "unknown"}
        out = {"index": row_index, "type": row.type}
        if row.removed:
            out["removed"] = True
        if row.type == "forest":
            out["trees"] = [tile for tile, _height in row.trees]
        else:
            out["direction"] = 1 if row.direction else -1
            # Velocidad efectiva: base x escala x multiplicador (px/s)
            out["speed"] = row.speed * self.cfg.vehicleSpeedScale * self.speed_multiplier()
            half_len = VEHICLE_HALF[row.type][0]
            out["vehicles"] = [
                {"x": float(self._vx[k]), "half_len": half_len} for k in range(row.v_start, row.v_end)
            ]
        return out

    def state(self, behind: int = 1, ahead: int = 5) -> dict:
        """Estado crudo (contrato C2), con las mismas claves que game.state() de core.js.

        Por defecto incluye las filas de r-1 a r+5, las que verá el agente.
        """
        return {
            "t": self.steps,
            "time": self.tick_count / 60,
            "seed": self.seed,
            "player": {
                "row": self.row,
                "tile": self.tile,
                "max_row": self.max_row,
                "x": self.px,
                "moving": self.move is not None,
            },
            "camera": {
                "enabled": bool(self.cfg.cameraScroll),
                "y_rows": self.cam_y / TILE_SIZE,
                "death_rows": self.cfg.cameraDeathRows,
            },
            "speed_multiplier": self.speed_multiplier(),
            "rows": [self._row_state(r) for r in range(self.row - behind, self.row + ahead + 1)],
            "dead": self.game_over,
            "death_reason": self.death_reason,
        }

    def trace_vehicles(self, behind: int = 2, ahead: int = 7) -> list:
        """[[fila, x], ...] de los vehículos cerca del jugador (para las trazas C6)."""
        out = []
        for r in range(self.row - behind, self.row + ahead + 1):
            row = self._row_at(r)
            if row is None or row.removed or row.type == "forest":
                continue
            out.extend([r, float(self._vx[k])] for k in range(row.v_start, row.v_end))
        return out
