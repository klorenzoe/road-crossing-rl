# Road Crossing RL

Proyecto de aprendizaje por refuerzo en Python donde un agente aprende a cruzar la carretera esquivando coches. El punto de partida es el juego tipo Crossy Road de [`environment_JS/`](environment_JS). El diseño completo está en [`docs/diseno_proyecto.html`](docs/diseno_proyecto.html).

## Estado

- **Fase 0 (port a Python + paridad): hecha.** La lógica del juego está separada del render (`core.js`), es determinista y está portada a Python (`sim/`). Los tests de paridad comparan los dos paso a paso y coinciden bit a bit.
- **Infraestructura de entrenamiento: hecha** (`setup.sh`, `train.py`, `run_matrix.py`, `tune_optuna.py`, `Makefile`). Probada con CartPole en Linux y macOS (54 tests en verde; PPO a unos 7.700 pasos/s con 8 entornos en el Mac de Alberto) a la espera del entorno.
- Fase 1 (entorno Gymnasium, PPO, MaskablePPO, DQN): en curso.

## Requisitos

- Python 3.10+ (probado con 3.12)
- Node 18+ (solo para regenerar las trazas de referencia y para el test de determinismo del JS)

## Instalación

```bash
./setup.sh              # crea .venv/, instala requirements.txt y hace una prueba rápida
./setup.sh --tests      # además pasa todos los tests
source .venv/bin/activate
```

### Windows

`setup.sh` no funciona en Windows: PowerShell no ejecuta scripts `.sh` y, en Windows, el Python del entorno está en `.venv\Scripts\` y no en `.venv/bin/`. En su lugar, desde PowerShell en la raíz del repo:

```powershell
.\setup.ps1              # crea .venv\, instala requirements.txt y hace la misma prueba rápida
.\setup.ps1 -Tests       # además pasa todos los tests
.\setup.ps1 -Recreate    # borra .venv\ y lo crea de nuevo (p. ej. si se creó con otro Python)
.\setup.ps1 -Python C:\Python312\python.exe   # elegir el intérprete
.\.venv\Scripts\Activate.ps1
```

- Si PowerShell no deja ejecutar scripts, lánzalo con `powershell -ExecutionPolicy Bypass -File .\setup.ps1`.
- Hace falta Python 3.12 o superior (numpy 2.5.5 lo exige). El script busca primero `py -3.12`, porque el `python` de Anaconda suele ser 3.11; si conda está activo (`(base)` en el prompt), haz `conda deactivate` antes de activar `.venv`.
- En Windows no hay `make`. En su lugar está `make.ps1`, con los mismos objetivos y variables que el `Makefile`: en todos los comandos de este README basta con cambiar `make` por `.\make.ps1`. Usa `.venv\Scripts\python.exe` si existe, así que no hace falta activar el entorno.

## Uso

```bash
make test        # todos los tests
make parity      # solo los tests de paridad JS frente a Python
make bench       # velocidad del simulador (objetivo: > 5.000 pasos/s)
make traces      # regenera las trazas de referencia con Node (tras cambiar core.js)
make serve       # juego en http://127.0.0.1:8000
make report      # compila el informe de latex_report/ a PDF
make help        # todos los objetivos
```

```powershell
.\make.ps1 test        # todos los tests
.\make.ps1 parity      # solo los tests de paridad JS frente a Python
.\make.ps1 bench       # velocidad del simulador (objetivo: > 5.000 pasos/s)
.\make.ps1 traces      # regenera las trazas de referencia con Node (tras cambiar core.js)
.\make.ps1 serve       # juego en http://127.0.0.1:8000
.\make.ps1 report      # compila el informe de latex_report/ a PDF
.\make.ps1 help        # todos los objetivos
```

## Entrenar y evaluar

```bash
make smoke                                   # PPO 50k pasos en CartPole: comprueba la infraestructura
make train ALGO=ppo LEVEL=v0 SEED=0          # = python train.py --algo ppo --level v0 --seed 0
make train ALGO=ppo LEVEL=v3 SEED=0 STEPS=50000
make eval RUN=runs/v3/ppo/seed_100           # 50 mapas fijos, política determinista
make matrix ALGOS="ppo dqn" LEVELS=v3 SEEDS=100-104
make tune                                    # Optuna para PPO en v3 (20 trials)
make ppo-report                              # PPO por defecto frente a ajustado, semillas 100-104
make dqn-report                              # DQN en v3 con semillas 100-104
make dqn-sensitivity                         # DQN: 3 valores × 2 semillas
make stats                                   # IQM e IC 95 % por algoritmo
make plots                                   # seis gráficas en analysis/plots/
make tb                                      # TensorBoard
```
```powershell
.\make.ps1 smoke                                   # PPO 50k pasos en CartPole: comprueba la infraestructura
.\make.ps1 train ALGO=ppo LEVEL=v0 SEED=0          # = python train.py --algo ppo --level v0 --seed 0
.\make.ps1 train ALGO=ppo LEVEL=v3 SEED=0 STEPS=50000
.\make.ps1 eval RUN=runs/v3/ppo/seed_100           # 50 mapas fijos, política determinista
.\make.ps1 matrix ALGOS="ppo dqn" LEVELS=v3 SEEDS=100-104
.\make.ps1 tune                                    # Optuna para PPO en v3 (20 trials)
.\make.ps1 ppo-report                              # PPO por defecto frente a ajustado, semillas 100-104
.\make.ps1 tb                                      # TensorBoard
```

- `--algo` es un archivo de `configs/algos/` (`ppo`, `ppo_tuned`, `maskable_ppo`, `dqn`). La clase de SB3 sale de su campo `algo`.
- Sin `--steps`, cada nivel usa el presupuesto del diseño: 1M en v0–v2 y 2M en v3.
- Cualquier hiperparámetro se cambia sin tocar el YAML: `--hp learning_rate=1e-4 --hp n_epochs=5`.
- Cada ejecución se guarda en `runs/<versión>/<algo>/seed_<n>/` (contrato C4): `model.zip`, `config.json` (incluye `pip freeze`), `eval.csv` (C5, una evaluación cada 25k pasos en los mapas 10.000–10.049), `tb/` y `meta.json`.
- De `runs/` solo van a git los resultados ligeros: `config.json`, `eval.csv` y `meta.json` de las semillas 100–104, y todos los `eval_final.json`. `model.zip` y `tb/` se quedan en local, así que ejecuta `make eval` antes de subir una ejecución y guarda una copia del modelo.
- Con resultados ya subidos, no lances `run_matrix.py` desde una rama anterior a ellos: git quita su `meta.json` al cambiar de rama y la ejecución se repetiría desde cero.
- Las baselines se evalúan igual que un modelo: `evaluate_model(HeuristicPolicy(), "v0", map_seeds)`, con `from baselines import HeuristicPolicy, RandomPolicy`. `python tools/eval_baselines.py` saca sus cifras oficiales en v0–v3 (unos 20 s) y las guarda en `runs/<versión>/<política>/seed_0/eval_final.json`.
- `run_matrix.py` salta las ejecuciones terminadas: si se corta, el mismo comando continúa.
- `tune_optuna.py` guarda el estudio en `runs/optuna/` (se puede cortar y continuar) y escribe los mejores hiperparámetros en `configs/algos/ppo_tuned.yaml`.

Semillas (sección 9 del diseño), en `training/common.py`:

| Uso | Semillas |
|---|---|
| Algoritmo, explorar y Optuna | 0–1 |
| Algoritmo, resultados que se reportan | 100–104 |
| Mapas de evaluación (todos los métodos) | 10.000–10.049 |
| Mapas de evaluación dentro de Optuna | 20.000–20.049 |
| Mapas de entrenamiento | aleatorios en cada episodio (no deben caer en los rangos anteriores) |

Puntos de integración: `train.py` usa `envs.road_crossing.RoadCrossingEnv(level=...)` en cuanto exista (hasta entonces, `--level cartpole`), y `evaluate.evaluate_model(model, level, map_seeds, deterministic=True)` de `evaluate.py` en cuanto exista (hasta entonces, la evaluación provisional de `training/evaluation.py`, con las mismas columnas de C5).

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
├── configs/algos/         ppo.yaml, maskable_ppo.yaml, dqn.yaml, tune_ppo.yaml (+ ppo_tuned.yaml tras Optuna)
├── train.py               entrenamiento (CLI --algo --level --seed --steps)
├── run_matrix.py          matriz algoritmo × nivel × semilla
├── tune_optuna.py         ajuste de PPO con Optuna
├── baselines/             política aleatoria y heurística (solo ven la observación)
├── training/              común (semillas, entornos, C4), evaluación (C5), eval_run
├── tools/                 node_trace.mjs (arnés de Node), gen_parity.py, find_edge_cases.py, bench_sim.py, eval_baselines.py
├── tests/baselines/       tests de la política aleatoria y la heurística
├── tests/parity/          test_parity.py, edge_cases.json, traces/*.jsonl.gz
├── tests/sim/             tests unitarios del simulador
├── tests/train/           tests de la infraestructura de entrenamiento
├── docs/                  diseno_proyecto.html
├── latex_report/          informe en LaTeX (informe.tex, secciones/, informe.pdf); ver su README.md
├── DIARIO.md              hipótesis, resultados e interpretación de cada iteración
└── Makefile  requirements.txt  setup.sh  pytest.ini
```

## Cómo se comprueba la paridad

1. `tools/node_trace.mjs` ejecuta `core.js` en Node con una configuración, una semilla y una lista de acciones, y escribe una traza JSONL (contrato C6).
2. `tests/parity/test_parity.py` repite las mismas acciones en `sim/` y compara cada paso: fila, casilla, fila máxima, muerte, causa y acciones válidas de forma exacta; posiciones del jugador, cámara, multiplicador y vehículos con tolerancia 1e-6. Un test adicional exige igualdad bit a bit.
3. La batería incluye mulberry32 (8 semillas × 1.000 valores), mapas (100 semillas × 200 filas), trayectorias (60 por nivel v0–v3: 50 aleatorias y 10 largas) y 9 casos límite dirigidos.

Si cambias `core.js` o `sim/`, cambia los dos y ejecuta `make traces && make parity`.

## Referencias

- [Gymnasium](https://gymnasium.farama.org/)
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/)
