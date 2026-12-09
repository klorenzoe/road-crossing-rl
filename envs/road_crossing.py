"""Entorno Gymnasium sobre el simulador (contrato C1, secciones 4 y 7 del diseño).

    env = RoadCrossingEnv(level="v0")         # "v0".."v3", ruta a un YAML o LevelConfig
    obs, info = env.reset(seed=10_000)        # con semilla: ese mapa exacto
    obs, r, terminated, truncated, info = env.step(1)
    env.action_masks()                        # bool[5], para MaskablePPO

También registrado como RoadCrossingV0-v0 .. RoadCrossingV3-v0 (gym.make tras
`import envs`): el nivel va en el nombre y -v0 es la versión del entorno.

Es una capa fina: el simulador pone las reglas, envs/obs.py la observación y
envs/rewards.py la recompensa.

    Acción        Discrete(5): 0 quieto, 1 adelante, 2 atrás, 3 izquierda, 4 derecha.
                  Una acción inválida cuenta como "quieto" (lo hace el simulador).
    Observación   Box(-1, 1, (361,), float32) = build_obs(sim.state(), cfg).
    Un paso       0,2 s de juego (CrossingSim.step: 12 ticks de 1/60 s).
    terminated    al morir o al llegar a episode.target_row.
    truncated     al llegar a episode.max_steps sin haber terminado (no es éxito).
    info          max_row, is_success, death_reason ("car", "truck", "camera" o
                  None), action_mask, speed_multiplier. También en reset().

Semillas:
    reset(seed=s)  -> el mapa es el de la semilla s, el mismo que da el juego del
                      navegador o tools/ con esa semilla. La evaluación usa así
                      los mapas 10.000-10.049.
    reset()        -> mapa aleatorio sacado de self.np_random (domain
                      randomization). Como SB3 siembra la copia i con seed + i
                      en su primer reset, el entrenamiento es reproducible.

Llamar a step() con el episodio terminado, sin reset(), lanza RuntimeError: es
un fallo del bucle que lo llama, y es mejor verlo que contar pasos fantasma.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim import CrossingSim, load_level
from sim.ascii import render_ascii

from .obs import OBS_SIZE, OBS_VERSION, build_obs
from .rewards import compute_reward, is_success, reward_weights

N_ACTIONS = 5


class RoadCrossingEnv(gym.Env):
    """Un pollo cruzando una carretera infinita (mecánicas de la fase 1)."""

    metadata = {"render_modes": ["ansi"], "render_fps": 5}  # un paso = 0,2 s de juego
    obs_version = OBS_VERSION  # lo escribe train.py en meta.json y lo comprueba el adaptador

    def __init__(self, level="v1", render_mode=None):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode '{render_mode}' no soportado; usa {self.metadata['render_modes']}")
        self.render_mode = render_mode

        self.cfg = load_level(level)
        self._weights = reward_weights(self.cfg)
        self._target_row = int(self.cfg.episode["target_row"])
        self._max_steps = int(self.cfg.episode["max_steps"])

        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)

        self.sim = CrossingSim(self.cfg, seed=0)
        self._done = True  # obliga a llamar a reset() antes del primer step()

    # ------------------------------------------------------------ Gymnasium

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        map_seed = seed if seed is not None else int(self.np_random.integers(0, 2**32))
        self.sim.reset(map_seed)
        self._done = False
        return self._obs(), self._info(success=False)

    def step(self, action):
        if self._done:
            raise RuntimeError("El episodio ya terminó: llama a reset() antes de step().")
        events = self.sim.step(int(action))
        success = is_success(self.sim.max_row, events.dead, self.cfg)
        reward = compute_reward(events, success, self._weights)

        terminated = events.dead or self.sim.max_row >= self._target_row
        truncated = not terminated and self.sim.steps >= self._max_steps
        self._done = terminated or truncated
        return self._obs(), reward, terminated, truncated, self._info(success)

    def action_masks(self) -> np.ndarray:
        """bool[5]: qué acciones tienen efecto ahora. "Quieto" siempre es válida."""
        return self.sim.valid_actions()

    def render(self):
        if self.render_mode == "ansi":
            return render_ascii(self.sim)
        return None

    # -------------------------------------------------------------- internos

    def _obs(self) -> np.ndarray:
        return build_obs(self.sim.state(), self.cfg)

    def _info(self, success: bool) -> dict:
        return {
            "max_row": self.sim.max_row,
            "is_success": success,
            "death_reason": self.sim.death_reason,
            "action_mask": self.sim.valid_actions(),
            "speed_multiplier": float(self.sim.speed_multiplier()),
        }
