"""Adaptador de punta a punta: core.js en Node (como "navegador") frente al servidor.

La partida dirigida por el adaptador tiene que coincidir, acción por acción, con
la misma política jugada en Python sobre RoadCrossingEnv (contrato C6/C7).
"""

import asyncio
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("websockets")
pytest.importorskip("sb3_contrib")

from websockets.asyncio.client import connect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402

from adapter.protocol import PROTOCOL, ProtocolError, decode, encode  # noqa: E402
from adapter.server import AdapterError, Agent, make_handler  # noqa: E402
from envs import OBS_VERSION  # noqa: E402
from envs.road_crossing import RoadCrossingEnv  # noqa: E402
from training.common import write_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")


def save_run(tmp_path, algo: str, level: str = "v1", **meta) -> Path:
    """Una carpeta C4 con un modelo apenas entrenado y un meta.json válido."""
    from training.common import algo_class

    env = RoadCrossingEnv(level)
    model = algo_class(algo)("MlpPolicy", env, seed=0, n_steps=64, batch_size=64) if algo != "dqn" else algo_class(algo)(
        "MlpPolicy", env, seed=0, learning_starts=0
    )
    model.learn(256)
    # Sin esto, un modelo casi sin entrenar repite siempre "quieto" y el test no distingue nada
    head = model.q_net.q_net[-1] if algo == "dqn" else model.policy.action_net
    torch.manual_seed(0)
    head.weight.data = torch.randn_like(head.weight) * 5
    head.bias.data.zero_()
    run = tmp_path / algo
    run.mkdir()
    model.save(run / "model.zip")
    write_json(
        run / "meta.json",
        {"algo": algo, "level": level, "obs_version": OBS_VERSION, "n_actions": 5, "seed": 0, **meta},
    )
    return run


def play_in_python(agent: Agent, seed: int) -> dict:
    env = RoadCrossingEnv(agent.cfg)
    env.reset(seed=seed)
    actions, done = [], False
    while not done:
        state = env.sim.state()
        action = agent.act(state, env.action_masks())
        actions.append(action)
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    return {"actions": actions, "max_row": info["max_row"], "steps": len(actions)}


async def run_node(url: str, level: str, seed: int) -> dict:
    proc = await asyncio.create_subprocess_exec(
        NODE,
        str(ROOT / "tools" / "node_agent.mjs"),
        url,
        level,
        str(seed),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    assert proc.returncode == 0, err.decode()
    return json.loads(out)


async def with_server(agent: Agent, fn):
    async with serve(make_handler(agent), "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        return await fn(f"ws://127.0.0.1:{port}")


# ---------------------------------------------------------------- protocolo


def test_decode_valida_tipo_y_campos():
    assert decode(encode("hello", protocol=PROTOCOL, seed=1))["seed"] == 1
    with pytest.raises(ProtocolError):
        decode("no es json")
    with pytest.raises(ProtocolError):
        decode('{"type": "otro"}')
    with pytest.raises(ProtocolError, match="faltan"):
        decode('{"type": "state", "episode": 0}')


# ------------------------------------------------------------ carga de modelo


def test_se_niega_con_obs_version_distinta(tmp_path):
    run = save_run(tmp_path, "ppo", obs_version="grid-otra-v0")
    with pytest.raises(AdapterError, match="obs_version"):
        Agent(run)


def test_se_niega_sin_meta(tmp_path):
    with pytest.raises(AdapterError, match="meta.json"):
        Agent(tmp_path)


# ------------------------------------------------------------------ servidor


def test_hello_de_otro_nivel_da_error(tmp_path):
    agent = Agent(save_run(tmp_path, "ppo", level="v1"))

    async def fn(url):
        async with connect(url) as ws:
            await ws.send(encode("hello", protocol=PROTOCOL, level="v3", seed=0))
            return decode(await ws.recv())

    reply = asyncio.run(with_server(agent, fn))
    assert reply["type"] == "error" and "v1" in reply["msg"]


def test_ready_lleva_cfg_y_limites(tmp_path):
    agent = Agent(save_run(tmp_path, "ppo", level="v1"))

    async def fn(url):
        async with connect(url) as ws:
            await ws.send(encode("hello", protocol=PROTOCOL, seed=0))
            return decode(await ws.recv())

    ready = asyncio.run(with_server(agent, fn))
    assert ready["obs_version"] == OBS_VERSION
    assert ready["episode"] == {"target_row": 50, "max_steps": 300}
    assert ready["cfg"] == agent.cfg.game_dict()


def test_state_sin_valid_con_maskable_ppo_da_error(tmp_path):
    agent = Agent(save_run(tmp_path, "maskable_ppo"))
    state = RoadCrossingEnv("v1").sim.state()

    async def fn(url):
        async with connect(url) as ws:
            await ws.send(encode("hello", protocol=PROTOCOL, seed=0))
            await ws.recv()
            await ws.send(encode("state", episode=0, step=0, state=state))
            return decode(await ws.recv())

    assert asyncio.run(with_server(agent, fn))["type"] == "error"


# ------------------------------------------------------------ punta a punta


@pytest.mark.skipif(NODE is None, reason="hace falta Node >= 22")
@pytest.mark.parametrize("algo", ["maskable_ppo", "ppo", "dqn"])
@pytest.mark.parametrize("seed", [42, 10_000])
def test_partida_del_adaptador_igual_que_en_python(tmp_path, algo, seed):
    agent = Agent(save_run(tmp_path, algo, level="v1"))
    expected = play_in_python(agent, seed)

    got = asyncio.run(with_server(agent, lambda url: run_node(url, "v1", seed)))

    assert got["actions"] == expected["actions"]
    assert got["max_row"] == expected["max_row"]
    assert got["steps"] == expected["steps"]
    assert np.sum(np.array(got["actions"]) != 0) > 0  # la política se movió: el test no es trivial
