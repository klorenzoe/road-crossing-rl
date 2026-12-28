"""Servidor para ver un modelo entrenado jugando en el navegador.

Uso (dos terminales, o `make demo RUN=...`):

    1. python -m adapter.server --run runs/v3/maskable_ppo/seed_101
    2. make serve        (sirve el juego en http://127.0.0.1:8000)
    3. abrir http://127.0.0.1:8000/?agent=ws://127.0.0.1:8765&level=v3&seed=42

--run es la carpeta que escribe train.py (con model.zip y meta.json).
level y seed de la URL eligen el mapa; level tiene que ser el del modelo.
Sin ?agent en la URL, el juego se controla con el teclado como siempre.
Si el modelo se entrenó con otra versión de la observación, no arranca.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from envs.obs import OBS_VERSION, build_obs
from sim import load_level
from training.common import algo_class, read_json

from .protocol import PROTOCOL, ProtocolError, decode, encode

log = logging.getLogger("adapter")

N_ACTIONS = 5  # quieto, adelante, atrás, izquierda, derecha


class AdapterError(RuntimeError):
    """El modelo no se puede servir (falta un archivo o es de otra versión)."""


class Agent:
    """El modelo entrenado: recibe el estado del juego y devuelve una acción."""

    def __init__(self, run_dir):
        run = Path(run_dir)

        # meta.json lo escribió train.py junto al modelo: dice qué algoritmo y nivel son
        try:
            self.meta = read_json(run / "meta.json")
        except FileNotFoundError as exc:
            raise AdapterError(f"{run}/meta.json no existe: ¿es una carpeta de train.py?") from exc

        # El modelo solo entiende la observación con la que se entrenó
        if self.meta.get("obs_version") != OBS_VERSION:
            raise AdapterError(
                f"obs_version distinta: el modelo usa {self.meta.get('obs_version')!r} y "
                f"envs/obs.py es {OBS_VERSION!r}. Hay que reentrenar."
            )
        if self.meta.get("n_actions") != N_ACTIONS:
            raise AdapterError(f"el modelo tiene {self.meta.get('n_actions')} acciones; el juego tiene {N_ACTIONS}")
        if not (run / "model.zip").exists():
            raise AdapterError(f"{run}/model.zip no existe")

        self.algo = self.meta["algo"]  # "ppo", "maskable_ppo" o "dqn"
        self.level = self.meta["level"]  # "v0".."v3"
        self.cfg = load_level(self.level)  # las reglas de ese nivel
        # La clase (PPO, MaskablePPO, DQN) depende del algoritmo; el archivo es el mismo formato
        self.model = algo_class(self.algo).load(run / "model.zip", device="cpu")

    @property
    def episode_limits(self) -> dict:
        """Cuándo termina un episodio: fila meta o máximo de pasos (como al entrenar)."""
        return {"target_row": int(self.cfg.episode["target_row"]), "max_steps": int(self.cfg.episode["max_steps"])}

    def act(self, raw_state: dict, valid) -> int:
        """Estado del juego -> número de acción (0 a 4)."""
        # Misma función que usa el entorno al entrenar: el modelo ve lo mismo
        obs = build_obs(raw_state, self.cfg)

        if self.algo == "maskable_ppo":
            # `valid` dice qué acciones sirven; MaskablePPO descarta las demás
            mask = np.asarray(valid, dtype=bool)
            action, _ = self.model.predict(obs, deterministic=True, action_masks=mask)
        else:
            action, _ = self.model.predict(obs, deterministic=True)
        # deterministic=True: la mejor acción, sin azar (como en la evaluación)
        return int(action)


async def _fail(ws, msg: str) -> None:
    """Avisa del error al juego y cierra la conexión."""
    log.warning("%s", msg)
    await ws.send(encode("error", msg=msg))
    await ws.close()


def make_handler(agent: Agent):
    """Crea la función que atiende cada conexión del navegador."""

    async def handler(ws) -> None:
        try:
            # --- 1. Saludo: el primer mensaje de una conexión tiene que ser "hello"
            hello = decode(await ws.recv())  # recv() espera UN mensaje y lo devuelve
            if hello["type"] != "hello":
                return await _fail(ws, "el primer mensaje tiene que ser 'hello'")
            if hello["protocol"] != PROTOCOL:
                return await _fail(ws, f"protocolo {hello['protocol']} no soportado (aquí es el {PROTOCOL})")
            if hello.get("level", agent.level) != agent.level:
                return await _fail(ws, f"el modelo es de {agent.level}, no de {hello['level']}")
            log.info("conexión: nivel %s, semilla %s", agent.level, hello.get("seed"))

            # --- 2. Respuesta: le damos al juego las reglas del nivel y los límites
            await ws.send(
                encode(
                    "ready",
                    algo=agent.algo,
                    obs_version=OBS_VERSION,
                    level=agent.level,
                    cfg=agent.cfg.game_dict(),
                    episode=agent.episode_limits,
                )
            )

            # --- 3. Partida: cada mensaje que llegue, en el orden en que llega
            async for raw in ws:
                msg = decode(raw)

                if msg["type"] == "state":
                    valid = msg.get("valid")  # acciones válidas, calculadas por el juego
                    if agent.algo == "maskable_ppo" and valid is None:
                        return await _fail(ws, "MaskablePPO necesita 'valid' en cada 'state'")
                    action = agent.act(msg["state"], valid)
                    # Devolvemos episode y step tal cual: así el juego sabe a qué estado responde
                    await ws.send(encode("action", episode=msg["episode"], step=msg["step"], action=action))

                elif msg["type"] == "episode_end":
                    log.info("episodio %s terminado: fila máxima %s (%s)", msg["episode"], msg["max_row"], msg.get("reason"))

                elif msg["type"] == "error":
                    log.warning("error del juego: %s", msg["msg"])

                else:
                    return await _fail(ws, f"mensaje inesperado: {msg['type']}")

        except ProtocolError as exc:  # mensaje mal formado
            await _fail(ws, str(exc))
        except ConnectionClosed:  # el navegador cerró la pestaña: es normal
            pass

    return handler


async def run_server(agent: Agent, host: str, port: int) -> None:
    async with serve(make_handler(agent), host, port):
        log.info("%s en %s escuchando en ws://%s:%s", agent.algo, agent.level, host, port)
        await asyncio.get_running_loop().create_future()  # espera para siempre (Ctrl+C para parar)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Servidor del adaptador navegador <-> modelo")
    p.add_argument("--run", required=True, help="carpeta de train.py, p. ej. runs/v3/maskable_ppo/seed_101")
    p.add_argument("--host", default="127.0.0.1", help="solo esta máquina por defecto")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        agent = Agent(args.run)
    except AdapterError as exc:
        raise SystemExit(f"error: {exc}") from exc
    try:
        asyncio.run(run_server(agent, args.host, args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
