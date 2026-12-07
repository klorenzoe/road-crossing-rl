# Road Crossing RL

Proyecto de aprendizaje por refuerzo en Python donde un agente aprende a cruzar la carretera esquivando coches. El punto de partida es el juego tipo Crossy Road de [`environment_JS/`](environment_JS). El diseño completo está en [`docs/diseno_proyecto.html`](docs/diseno_proyecto.html).

## Estado

- **Fase 0 (port a Python + paridad): hecha.** La lógica del juego está separada del render (`core.js`), es determinista y está portada a Python (`sim/`). Los tests de paridad comparan los dos paso a paso y coinciden bit a bit.
- Fase 1 (entorno Gymnasium, PPO, MaskablePPO, DQN): pendiente.

## Requisitos

- Python 3.10+ (probado con 3.12)
- Node 18+ (solo para regenerar las trazas de referencia y para el test de determinismo del JS)

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

```bash
make test        # todos los tests
make parity      # solo los tests de paridad JS frente a Python
make bench       # velocidad del simulador (objetivo: > 5.000 pasos/s)
make traces      # regenera las trazas de referencia con Node (tras cambiar core.js)
make serve       # juego en http://127.0.0.1:8000
```

```python
from sim import CrossingSim

sim = CrossingSim("v1", seed=7)    # niveles v0..v3 en configs/levels/
events = sim.step(1)               # 0 quieto, 1 adelante, 2 atrás, 3 izquierda, 4 derecha
events.dead, events.death_reason, events.new_rows
sim.state()                        # estado crudo (contrato C2), igual que core.js
sim.valid_actions()                # máscara bool[5] para MaskablePPO
```

Cada `step` avanza 0,2 s: 12 subpasos de 1/60 s, comprobando colisiones en cada uno.

## Ver el juego y el simulador

El simulador no dibuja nada. Hay tres formas de ver lo que pasa en él:

| Qué | Cómo |
|---|---|
| **Jugar tú** en el navegador | `make serve` y abre http://127.0.0.1:8000 (admite `?difficulty=1..5`, `?seed=42`, …) |
| **Ver en 3D una partida del sim** | `python tools/export_replay.py --level v3 --seed 3` guarda la partida en `environment_JS/replays/` e imprime la URL, por ejemplo http://127.0.0.1:8000/?replay=replays/demo_v3.json&speed=2. El navegador la reproduce y al final comprueba que termina igual que en Python. |
| **Ver el sim en la terminal** | `python tools/sim_ascii.py --level v3 --seed 3` (o `--replay environment_JS/replays/demo_v1.json`) |

Las repeticiones son posibles porque `core.js` y `sim/` coinciden bit a bit: con la misma semilla y las mismas acciones, es la misma partida. Para guardar una partida desde código (por ejemplo, la de un agente entrenado):

```python
from sim.replay import save_replay
save_replay("v1", seed=7, actions=acciones, path="environment_JS/replays/mi_agente.json")
```

Mientras no haya agentes entrenados, `--policy` elige entre `survivor` (avanza mirando dos pasos por delante), `random` y `forward`.

## Estructura

```
road-crossing-rl/
├── environment_JS/   juego web: core.js (lógica), render.js (Three.js), index.html
├── sim/                   port Python: crossing_sim.py, rng.py, rows.py, hitboxes.py, config.py, trace.py, debug.py
├── configs/levels/        v0.yaml … v3.yaml (mismas claves que DEFAULT_CONFIG de core.js)
├── tools/                 node_trace.mjs (arnés de Node), gen_parity.py, find_edge_cases.py, bench_sim.py
├── tests/parity/          test_parity.py, edge_cases.json, traces/*.jsonl.gz
├── tests/sim/             tests unitarios del simulador
├── docs/                  diseno_proyecto.html
├── DIARIO.md              hipótesis, resultados e interpretación de cada iteración
└── Makefile  requirements.txt  pytest.ini
```

## Cómo se comprueba la paridad

1. `tools/node_trace.mjs` ejecuta `core.js` en Node con una configuración, una semilla y una lista de acciones, y escribe una traza JSONL (contrato C6).
2. `tests/parity/test_parity.py` repite las mismas acciones en `sim/` y compara cada paso: fila, casilla, fila máxima, muerte, causa y acciones válidas de forma exacta; posiciones del jugador, cámara, multiplicador y vehículos con tolerancia 1e-6. Un test adicional exige igualdad bit a bit.
3. La batería incluye mulberry32 (8 semillas × 1.000 valores), mapas (100 semillas × 200 filas), trayectorias (60 por nivel v0–v3: 50 aleatorias y 10 largas) y 9 casos límite dirigidos.

Si cambias `core.js` o `sim/`, cambia los dos y ejecuta `make traces && make parity`.

## Referencias

- [Gymnasium](https://gymnasium.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
