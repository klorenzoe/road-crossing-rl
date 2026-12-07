"""Dibujo en texto del estado del simulador, para depurar en la terminal.

    from sim.ascii import render_ascii
    print(render_ascii(sim))

    P pollo   X pollo muerto   c coche   C camión   T árbol   . libre
    Las flechas indican hacia dónde va cada carril.
"""

from __future__ import annotations

from .hitboxes import MAX_TILE, MIN_TILE, TILE_SIZE

ROW_NAMES = {"forest": "bosque", "car": "coches", "truck": "camiones", "grass": "hierba"}


def render_ascii(sim, behind: int = 1, ahead: int = 6) -> str:
    """Devuelve el dibujo de las filas de r-behind a r+ahead, de arriba (lejos) a abajo."""
    s = sim.state(behind=behind, ahead=ahead)
    width = MAX_TILE - MIN_TILE + 1
    half_tile = TILE_SIZE / 2
    lines = []
    for r in reversed(s["rows"]):
        cells = ["."] * width
        kind = r["type"]
        if kind == "forest":
            for tile in r["trees"]:
                cells[tile - MIN_TILE] = "T"
        elif kind in ("car", "truck"):
            mark = "c" if kind == "car" else "C"
            for v in r["vehicles"]:
                # Marca las casillas que el vehículo cubre aunque sea en parte
                lo, hi = v["x"] - v["half_len"], v["x"] + v["half_len"]
                for i in range(width):
                    cx = (i + MIN_TILE) * TILE_SIZE
                    if cx + half_tile > lo and cx - half_tile < hi:
                        cells[i] = mark
        if r["index"] == s["player"]["row"]:
            # Si está a mitad de un salto lateral, se dibuja en la casilla más cercana
            tile = round(s["player"]["x"] / TILE_SIZE)
            cells[tile - MIN_TILE] = "X" if s["dead"] else "P"
        arrow = {1: "→", -1: "←"}.get(r.get("direction"), " ")
        speed = f'{r["speed"]:6.1f} px/s' if "speed" in r else ""
        name = ROW_NAMES.get(kind, kind)
        lines.append(f'fila {r["index"]:3d} {name:9s}{arrow} |{" ".join(cells)}| {speed}')

    status = f'MUERTO ({s["death_reason"]})' if s["dead"] else "vivo"
    lines.append(
        f'paso {s["t"]} · {s["time"]:.1f} s · fila {s["player"]["row"]} · '
        f'máx {s["player"]["max_row"]} · x{s["speed_multiplier"]:.2f} · {status}'
    )
    if s["camera"]["enabled"]:
        margin = s["player"]["row"] - (s["camera"]["y_rows"] - s["camera"]["death_rows"])
        lines.append(f'cámara: el jugador muere si queda {margin:.2f} filas más atrás')
    return "\n".join(lines)
