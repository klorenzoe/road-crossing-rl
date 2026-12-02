# Road Crossing RL

Proyecto de aprendizaje por refuerzo en Python donde un agente aprende a cruzar la carretera esquivando coches. El entorno se implementa con [Gymnasium](https://gymnasium.farama.org/) y está inspirado en el juego de [`environment_example/`](environment_example) (Crossy Road).

## Requisitos

- Python 3.10+

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install gymnasium numpy stable-baselines3 matplotlib pygame
pip freeze > requirements.txt
```

## Estructura propuesta

```
road-crossing-rl/
├── environment_example/   # Juego web original de referencia
├── envs/
│   └── road_crossing.py   # Entorno gymnasium.Env
├── train.py               # Entrenamiento del agente
├── evaluate.py            # Evaluación / visualización
├── requirements.txt
└── README.md
```

## Diseño del entorno (Gymnasium)

- **Observación**: posición del agente y de los coches cercanos.
- **Acciones**: `0` quieto, `1` adelante, `2` atrás, `3` izquierda, `4` derecha.
- **Recompensa**: positiva al avanzar, pequeña penalización por paso, fuerte negativa al ser atropellado.
- **Fin de episodio**: el agente es atropellado (`terminated`) o se alcanza el máximo de pasos (`truncated`).

Esqueleto mínimo:

```python
import gymnasium as gym
from gymnasium import spaces

class RoadCrossingEnv(gym.Env):
    def __init__(self):
        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(low=0, high=1, shape=(10,))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ...
        return obs, {}

    def step(self, action):
        ...
        return obs, reward, terminated, truncated, {}
```

## Uso

```bash
python train.py      # entrenar
python evaluate.py   # evaluar
```

## Referencias

- [Gymnasium](https://gymnasium.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
