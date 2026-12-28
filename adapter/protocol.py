"""Mensajes entre el juego (navegador) y Python. No se ejecuta solo: lo importa server.py.

Cada mensaje es un JSON con un campo "type". Orden de una conexión:

    juego  -> Python   hello        "hola, quiero jugar" (una vez por conexión)
    Python -> juego    ready        "vale": reglas del nivel y datos del modelo
    juego  -> Python   state        el estado del juego y las acciones válidas
    Python -> juego    action       la acción elegida   (state/action se repite)
    juego  -> Python   episode_end  la partida terminó
    cualquiera         error        algo falló, con el motivo

Definido en el diseño del proyecto (docs/diseno_proyecto.html, sección 8, C7).
"""

from __future__ import annotations

import json

# Versión del formato de mensajes. Si cambias los mensajes, súbela:
# así un juego y un servidor desactualizados se rechazan en vez de fallar raro.
PROTOCOL = 1

# Campos obligatorios de cada tipo de mensaje
_REQUIRED = {
    "hello": ("protocol",),
    "ready": ("algo", "obs_version", "cfg", "episode"),
    "state": ("episode", "step", "state"),
    "action": ("episode", "step", "action"),
    "episode_end": ("episode", "max_row"),
    "error": ("msg",),
}


class ProtocolError(ValueError):
    """Mensaje mal formado: no es JSON, no tiene tipo conocido o le faltan campos."""


def decode(raw: str | bytes) -> dict:
    """Convierte el texto recibido en un diccionario y comprueba que está completo."""
    # 1. Tiene que ser JSON
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"JSON inválido: {exc}") from exc

    # 2. Tiene que ser un objeto con un "type" que conocemos
    if not isinstance(msg, dict) or msg.get("type") not in _REQUIRED:
        raise ProtocolError(f"mensaje desconocido: {str(raw)[:80]}")

    # 3. Tiene que traer todos los campos de ese tipo
    missing = [k for k in _REQUIRED[msg["type"]] if k not in msg]
    if missing:
        raise ProtocolError(f"a '{msg['type']}' le faltan campos: {missing}")
    return msg


def encode(type_: str, **fields) -> str:
    """Crea un mensaje: encode("action", episode=0, step=3, action=1)."""
    return json.dumps({"type": type_, **fields})
