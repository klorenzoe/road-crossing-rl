"""Entorno de RL (Gymnasium) sobre el simulador de sim/.

Al importar el paquete se registran RoadCrossingV0-v0 .. RoadCrossingV3-v0, así
que gym.make("RoadCrossingV2-v0") funciona tras `import envs`. El nivel
(configs/levels/vN.yaml) va en el nombre y el sufijo -v0 es la versión del
entorno, como manda Gymnasium: con RoadCrossing-v0..v3 cada gym.make de v0-v2
avisaba de que estaba "out of date". Si cambia el MDP (p. ej. OBS_VERSION),
se sube a -v1. No se añade TimeLimit: el entorno ya trunca solo a
episode.max_steps.
"""

import gymnasium as gym

from .obs import OBS_SIZE, OBS_VERSION, build_obs
from .rewards import REWARD_KEYS, compute_reward, is_success, reward_weights
from .road_crossing import RoadCrossingEnv

LEVELS = ("v0", "v1", "v2", "v3")

for _level in LEVELS:
    _env_id = f"RoadCrossing{_level.upper()}-v0"
    if _env_id not in gym.registry:  # importar dos veces no debe avisar
        gym.register(id=_env_id, entry_point="envs.road_crossing:RoadCrossingEnv", kwargs={"level": _level})

__all__ = [
    "LEVELS",
    "OBS_SIZE",
    "OBS_VERSION",
    "REWARD_KEYS",
    "RoadCrossingEnv",
    "build_obs",
    "compute_reward",
    "is_success",
    "reward_weights",
]
