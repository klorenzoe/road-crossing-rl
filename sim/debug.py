"""CrossingSim que además anota CÓMO murió el jugador.

Solo lo usan el buscador de casos límite (tools/find_edge_cases.py) y su
test, para saber, por ejemplo, si el atropello fue en la fila de destino o
cuánto se solapaban las cajas. Va aparte para que crossing_sim.py tenga
solo las reglas del juego.

Tras una muerte, `sim.death_info` es un dict con:
    reason             causa ("car", "truck", "camera")
    move               dirección del salto en curso al morir, o None
    destination_row    True si el vehículo estaba en la fila de destino del salto
    overlap_x          cuántos px se solapaban horizontalmente las cajas
    ticks_since_wrap   ticks desde que ese vehículo reapareció por el borde
"""

from __future__ import annotations

import numpy as np

from .crossing_sim import CrossingSim, _overlaps
from .hitboxes import PLAYER_HALF_X, PLAYER_HALF_Y, ROW_BEGIN, ROW_END, TILE_SIZE, VEHICLE_HALF


class DebugSim(CrossingSim):
    def reset(self, seed=None):
        self.death_info = None
        self._wrap_tick = {}  # índice del vehículo -> último tick en que reapareció
        return super().reset(seed)

    def _animate_vehicles(self, delta):
        # Antes de moverlos: ¿cuáles van a reaparecer en este tick?
        a = self._v_active_from
        x, fwd = self._vx[a:], self._vfwd[a:]
        wrapping = (fwd & (x > ROW_END)) | (~fwd & (x < ROW_BEGIN))
        for k in np.flatnonzero(wrapping):
            self._wrap_tick[int(k) + a] = self.tick_count
        super()._animate_vehicles(delta)

    def _hit_test(self):
        # Lo que hay que mirar se decide antes: al morir, move se pone a None
        move, rows = self.move, self._rows_to_check()
        was_dead = self.game_over
        super()._hit_test()
        if self.game_over and not was_dead:
            self.death_info = self._describe_hit(move, rows)

    def _update_camera(self, delta):
        move, was_dead = self.move, self.game_over
        super()._update_camera(delta)
        if self.game_over and not was_dead:
            self.death_info = {"reason": "camera", "move": move}

    def _describe_hit(self, move, rows):
        """Busca el vehículo que atropelló al jugador y describe el choque."""
        for row_index in rows:
            row = self._row_at(row_index)
            if row is None or row.removed or row.type == "forest":
                continue
            half_x, half_y = VEHICLE_HALF[row.type]
            for k in range(row.v_start, row.v_end):
                vx = float(self._vx[k])
                hit = _overlaps(
                    self.px, self.py, PLAYER_HALF_X, PLAYER_HALF_Y, vx, row_index * TILE_SIZE, half_x, half_y
                )
                if hit:
                    overlap = min(self.px + PLAYER_HALF_X, vx + half_x) - max(self.px - PLAYER_HALF_X, vx - half_x)
                    return {
                        "reason": row.type,
                        "move": move,
                        "destination_row": row_index != self.row,
                        "overlap_x": overlap,
                        "ticks_since_wrap": self.tick_count - self._wrap_tick.get(k, -(10**9)),
                    }
        return {"reason": self.death_reason, "move": move}
