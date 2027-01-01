# Diario del proyecto

Una entrada por iteración: hipótesis antes de lanzar, resultado e interpretación (sección 9 del diseño).

---

## 2026-12-02 · Fase 0: port a Python y paridad

**Objetivo.** Tener el juego en Python, sin gráficos y determinista, y demostrar que se comporta igual que el juego JS (subtareas F0.1–F0.4).

**Hipótesis.** Si `core.js` y `sim/` hacen las mismas operaciones en coma flotante en el mismo orden, con paso de tiempo fijo y el mismo generador con semilla, las trazas deberían coincidir **bit a bit**, no solo con tolerancia.

**Qué se hizo.**
- F0.1: `script.js` se divide en `core.js` (lógica pura) y `render.js` (Three.js). Paso fijo de 1/60 s, salto de 12 pasos contados con un entero, un solo movimiento a la vez, hitboxes AABB explícitas y trenes con un segundo generador con semilla.
- F0.2: `sim/` es el port en Python, con los vehículos en arrays de numpy.
- F0.3: `tools/node_trace.mjs` produce las trazas de referencia (C6).
- F0.4: `tests/parity/` con pytest y `make parity`.

**Resultado.**
- 32 tests en verde. Las 9.069 líneas de traza comparadas son idénticas bit a bit, incluidos todos los decimales.
- Batería: mulberry32 (8 semillas × 1.000 valores), 100 mapas × 200 filas, 240 trayectorias (v0–v3; 50 aleatorias y 10 largas por nivel; la más larga pasa de la fila 40) y 9 casos límite dirigidos.
- Velocidad: unos 18.000–20.000 pasos/s por proceso, tanto con episodios cortos como con partidas largas. El objetivo era 5.000.
- El juego sigue funcionando en el navegador. Se comprobó en Chrome headless con el baseline y con `?difficulty=5`: teclado, game over, retry con la misma semilla, trenes y ríos.

**Lo que aprendimos.**
- **Un vehículo no puede reaparecer encima del jugador.** Reaparece en x = ±420, así que su hitbox llega como mucho a ±370, y el jugador nunca pasa de ±343,5. El caso límite se sustituyó por "un vehículo recién reaparecido atropella al jugador" (8 ticks después en el caso encontrado).
- **El roce lateral con un camión tiene solapamiento 0,000 px**: tocarse cuenta como choque (igual que `THREE.Box3`). Es justo el borde que más fácilmente se rompe si alguien cambia `<` por `<=`.
- **Los colores y las alturas de los árboles consumen números aleatorios.** Python tiene que sacarlos aunque no los use; si no, todos los mapas se desfasan (lo detecta el test de mapas).
- **Python indexa listas con números negativos.** `rows[-1]` en Python devuelve la última fila, mientras que en JS `metadata[-1]` es `undefined`. Se protege con `_row_at()`, y una mutación que quita la protección hace fallar los tests.
- Probamos el propio test introduciendo errores típicos (mutaciones): no consumir el color, cámara un 0,25 % más rápida, camión 1 px más corto, quitar la protección de índices negativos y calcular el progreso del salto sumando dt. Todas hacen fallar algún test. La última solo la detecta el test estricto bit a bit (diferencias de 1e-15 px), y por eso se añadió.

**Pendiente o fuera de la fase 0.**
- Trenes y ríos en `sim/` (fase 2). `CrossingSim` se niega a arrancar si están activados.
- El test de punta a punta con el adaptador WebSocket (sección 8) llega con el adaptador.
- Preparar `sim/` para varios jugadores (fase 3): el jugador ya está aislado en unos pocos atributos, pero todavía no es una lista.

---

## 2026-12-07 · Infraestructura de entrenamiento (Alberto)

**Objetivo.** Que un clon limpio + `./setup.sh` + `make train` funcione, y que todas las líneas de RL escriban sus ejecuciones igual (contratos C4 y C5), sin esperar a `RoadCrossingEnv` ni a `evaluate.py`.

**Qué se hizo.**
- `requirements.txt` con versiones fijadas y `setup.sh` (venv, instalación, imports y una prueba rápida).
- `train.py --algo --level --seed --steps`: 8 entornos con `SubprocVecEnv` (arranque *spawn*, válido en macOS), evaluación cada 25k pasos totales en los mapas 10.000–10.049 y salida en `runs/<versión>/<algo>/seed_<n>/`.
- `configs/algos/` con los hiperparámetros de la sección 5 (PPO, MaskablePPO, DQN) y el espacio de Optuna.
- `tune_optuna.py` (TPE + MedianPruner, 5 tramos de 100k, semillas 0–1, mapas de ajuste 20.000–20.049) y `run_matrix.py` (salta lo terminado).
- Mock: CartPole-v1 (`--level cartpole`) hasta que exista el entorno. Evaluación provisional con las columnas de C5 hasta que exista `evaluate.py`.

**Resultado.** 20 tests nuevos en `tests/train/` (54 en total, en verde en Linux y en el Mac de Alberto con Python 3.14.7, en 4,6 s). `./setup.sh --tests` funciona desde cero en macOS. Medido en el Mac de Alberto:
- `make smoke` (PPO, 50k pasos en CartPole, 8 entornos): **7.712 pasos/s**; 100 % de éxito en las evaluaciones de 40k y 50k, tasa de éxito final (media de las 3 últimas) del 93,3 %. A los 20k pasos bajó al 0 %: oscilación normal de PPO al principio en CartPole.
- `make bench` (simulador, un proceso): v0 20.509, v1 20.176, v2 20.377 y v3 19.335 pasos/s, unas 4 veces el objetivo de 5.000.

**Estimación de tiempos (a confirmar con la primera ejecución real en v0).** Con el entorno real PPO irá más lento que en CartPole porque hay que construir la observación; suponiendo 3.000–5.000 pasos/s: Optuna (20 trials × 2 semillas × 500k ≈ 20M pasos, menos con el pruner) tarda 1–2 h, y el reentreno de PPO por defecto y ajustado (2 × 5 × 2M = 20M pasos) otras 1–2 h. Cabe sin problema antes de la entrega.

**Decisiones.**
- La evaluación se programa con los pasos totales (`num_timesteps`), no con llamadas al VecEnv: con 8 entornos, el `EvalCallback` de SB3 necesitaría `eval_freq = 25_000 // 8`.
- Optuna optimiza la tasa de éxito (nunca el retorno) en mapas distintos de los de reporte, para no ajustar sobre ellos.
- Los mejores hiperparámetros van a `ppo_tuned.yaml` y no sobrescriben `ppo.yaml`, porque el informe compara los dos.

**Pendiente.** Conectar `RoadCrossingEnv` (I2) y `evaluate.py` (I3); lanzar Optuna en v3 y el reentreno con 100–104.

---

## 2026-12-21 · Tests del entorno (#8, Xabi)

**Objetivo.** Demostrar que `RoadCrossingEnv` es correcto antes del primer PPO de verdad (#9), con tests automáticos en lugar de las comprobaciones a mano de #7 (requisito R5, "primero valida el entorno").

**Qué se hizo.**
- `tests/env/test_road_crossing.py`, 52 tests del entorno completo. La observación y la recompensa como funciones ya estaban probadas en `test_obs.py` (#5) y `test_rewards.py` (#6), y no se duplican.
- **check_env** de SB3 y Gymnasium en todos los niveles de `configs/levels/`, reutilizando `check_level` de #19.
- **Contrato C1:** `gym.make("RoadCrossingVN-v0")` sin avisos; el nivel como nombre, ruta o `LevelConfig`; `obs_version`; claves y tipos exactos de `info`; render `ansi`.
- **Semillas:** `reset(seed=s)` da el mismo mapa que `CrossingSim(cfg, s)`; misma semilla y mismas acciones → mismo episodio; semillas distintas → mapas distintos; `reset()` sin semilla es aleatorio pero reproducible.
- **Recompensa vía `step()`:** se reconstruye en cada paso desde `info`; sin farming; 6,0 en un episodio con éxito (1,0 con la escasa); `v1` y `v1_sparse` solo se diferencian en los 0,1 por fila.
- **Fin de episodio:** muerte por coche, camión y cámara; meta con `is_success`; truncado exacto en el paso 300 sin penalización; si coinciden meta y límite gana `terminated`; `RuntimeError` en `step()` sin `reset()`.
- **Máscara:** `action_masks()` = `info["action_mask"]` = `sim.valid_actions()`; una acción enmascarada no mueve al jugador; fila −1, bordes del tablero y árbol delante (también bloqueado en la observación).

**Resultado.** 155 tests en verde (103 + 52) en 19 s con `make test`; los de `test_road_crossing.py` tardan 4 s. `make check-env` OK en los 5 niveles.

**Lo que aprendimos.**
- **Los tests detectan errores de verdad.** Se rompió el entorno a propósito (mutaciones) de seis formas: truncar un paso tarde, marcar `truncated` aunque haya terminado, quitar el `RuntimeError`, máscara siempre `True`, semilla desplazada y una clave de más en `info`. Todas hacen fallar al menos un test.
- **Semillas de referencia** en v0 con "siempre adelante": la 3 se atasca ante un árbol en la fila 1 (trunca a 300 sin moverse), la 2 muere por un coche y la 10 por un camión en el primer salto. En v3, quedarse quieto muere por la cámara en el paso 52. Si un cambio en `sim/` las invalida, el test falla con un mensaje que lo dice.
- **Al morir, la máscara solo deja "quieto"**: el simulador no acepta movimientos con el juego terminado.

**Pendiente.** #9: PPO de 50k pasos en v0 con `train.py` y avisar al equipo de que I2 está listo.

---

## 2026-12-21 · I2: primer PPO en v0 (#9, Xabi)

**Objetivo.** Cerrar el punto de integración I2: `RoadCrossingEnv` + `train.py`, con PPO 50k pasos en v0, 8 `SubprocVecEnv` y la carpeta C4 completa. Además, medir los pasos/s reales y explicar por qué en #7 salieron ~860 pasos/s cuando la estimación del 7 dic era de 3.000–5.000. Y confirmar que MaskablePPO (máscara) y DQN (espacio de acciones) encajan con el entorno.

**Hipótesis (escrita antes de lanzar).**
- **Velocidad de punta a punta** (`train.py`, 8 Subproc, con las evaluaciones dentro): 800–1.000 pasos/s, como en #7. En ningún caso por encima de 3.000.
- **Dónde se va el tiempo:** el entorno solo (simulador + `sim.state()` + `build_obs`) irá bastante por debajo de los ~20.000 pasos/s de `make bench`, en torno a 5.000–8.000. Aun así, el cuello de botella no será el entorno: las actualizaciones de PPO (80 pasos de gradiente por cada rollout de 2.048) y las evaluaciones (50 mapas, `predict` de uno en uno) se llevarán la mayor parte. `SubprocVecEnv` con *spawn* en Windows ganará poco o nada frente a `DummyVecEnv`.
- **Aprendizaje** (v0, 50k pasos, semilla 0): tasa de éxito del 0–10 % en los 50 mapas de evaluación y fila máxima media de 5–15 (la meta está en la fila 50), por encima de una política aleatoria. Con 50k pasos esto es un smoke test, no un resultado.

**Qué se hizo.**
- Ejecución oficial: `.\make.ps1 train ALGO=ppo LEVEL=v0 SEED=0 STEPS=50000` (`ppo.yaml`, 8 `SubprocVecEnv`), en Windows 11 con un Intel de 12 hilos, Python 3.12.6, torch 2.15 CPU y SB3 2.9.2.
- Comprobación de la carpeta C4 `runs/v0/ppo/seed_0/`: `model.zip`, `config.json`, `meta.json` (`obs_version = "grid-7x17x3+4-v1"`, `n_actions = 5`, `total_steps = 51.200`) y `eval.csv` con las columnas C5 y filas en 25k y 50k. `PPO.load` carga el modelo y predice sobre una observación de v0.
- `tools/bench_train.py` (nuevo) descompone la velocidad sin tocar `train.py` ni `training/`: (A) un entorno en un proceso, por capas; (B) 8 entornos Dummy frente a Subproc; (C) PPO sin evaluación, separando recogida y actualización, con 10 hilos de torch (el valor por defecto) y con 1; (D) una evaluación del callback.
- La misma ejecución con `--no-subproc`, en una carpeta aparte, para comparar de punta a punta.
- MaskablePPO (5k pasos) y DQN (15k pasos, más que sus `learning_starts` de 10k) en v0 con `train.py`, y una comprobación de la máscara sobre el modelo MaskablePPO.
- Para comparar el aprendizaje: política aleatoria uniforme, aleatoria con las probabilidades de `bench_sim`, «siempre adelante» y el PPO entrenado, todas en los 50 mapas de evaluación.

**Resultado: velocidad.** Lo que da `train.py` de punta a punta: **795 pasos/s** (64,4 s para 51.200 pasos) con Subproc y 628 pasos/s con `--no-subproc`. Coincide con los ~860 de #7. Desglose (`tools/bench_train.py`, 50k pasos por medida):

| Medida | pasos/s |
|---|---:|
| A · `sim.step` solo (`make bench` en esta máquina: 11.406 en v0) | 10.677 |
| A · + `sim.state()` (JSON C2) | 9.135 |
| A · + `build_obs` | 4.010 |
| A · `RoadCrossingEnv.step` completo | 4.172 |
| B · 8 entornos, `DummyVecEnv`, acciones aleatorias | 3.537 |
| B · 8 entornos, `SubprocVecEnv` (spawn), acciones aleatorias (arranque aparte: 4,1 s) | 5.235 |
| C · PPO sin evaluación, Subproc, 10 hilos de torch | 1.486 |
| C · PPO sin evaluación, Subproc, **1 hilo** de torch | **1.846** |
| C · PPO sin evaluación, Dummy, 10 hilos | 930 |
| C · PPO sin evaluación, Dummy, 1 hilo | 1.470 |
| D · evaluación (50 mapas, `predict` de uno en uno) | 924 |

- Por paso del entorno: simulador 94 µs, `sim.state()` 16 µs y **`build_obs` 140 µs**. La observación cuesta más que el propio simulador.
- En C (Subproc, 10 hilos) el tiempo se reparte a medias: recogida 51 % y actualización de PPO 49 %.
- En la ejecución oficial, las dos evaluaciones tardaron 13,6 s y 13,4 s: **27 s de 64 s (42 %)**. Sin ellas, `train.py` habría ido a ~1.370 pasos/s, en línea con C.

**Resultado: aprendizaje** (50 mapas de evaluación 10.000–10.049, política determinista salvo donde se indica):

| Política | Éxito | Fila máxima media | Fin del episodio |
|---|---:|---:|---|
| Aleatoria uniforme | 0 % | 1,44 | 50 muertes |
| Aleatoria (probabilidades de `bench_sim`) | 0 % | 2,06 | 50 muertes |
| Siempre adelante | 0 % | 1,68 | 42 muertes, 8 timeouts |
| PPO 25k (`eval.csv`) | 0 % | 1,44 | 76 % timeout |
| PPO 50k (`eval.csv`) | 0 % | 1,72 | 82 % timeout |
| PPO final (51.200 pasos) | 0 % | 2,10 | 37 timeouts, 13 muertes |
| PPO final, estocástica | 0 % | 3,22 | 25 timeouts, 25 muertes |

La política determinista elige «atrás» en el 53 % de los pasos. En la fila 0 esa acción equivale a quedarse quieto.

**Resultado: MaskablePPO y DQN.** Las dos terminan sin error con 8 Subproc (MaskablePPO) y 1 entorno (DQN), y escriben la carpeta C4 con `obs_version` y `n_actions = 5` correctos. DQN carga con observación (361,), `Discrete(5)` y una red Q de 5 salidas. MaskablePPO, en 20 episodios de v0 (601 estados, el 76 % con alguna acción inválida), **nunca elige una acción enmascarada** ni en modo determinista ni en estocástico. El mismo modelo sin máscara habría elegido 135 acciones inválidas. Velocidad de punta a punta con 10 mapas de evaluación: 721 pasos/s (MaskablePPO) y 692 pasos/s (DQN).

**Interpretación.**
- **Velocidad: la hipótesis se cumple (795 pasos/s).** La diferencia con la estimación de 3.000–5.000 no tiene una sola causa: se suman cuatro.
  1. **El entorno va a ~4.200 pasos/s por proceso, no a 20.000.** Esta CPU corre el simulador a la mitad que el Mac de Alberto (11k frente a 20k), y `build_obs` más que duplica el coste del paso. Me equivoqué al suponer 5–8k.
  2. **`SubprocVecEnv` con *spawn* en Windows escala poco**: 8 procesos dan 5.235 pasos/s, solo 1,25 veces uno. La comunicación entre procesos (obs de 361 floats + `info` con la máscara en cada paso) se come casi toda la ganancia. Aun así, gana a `DummyVecEnv` (5.235 frente a 3.537), al contrario de lo que esperaba.
  3. **La actualización de PPO** (80 pasos de gradiente por cada 2.048 transiciones) se lleva la mitad del tiempo de entrenamiento.
  4. **La evaluación cuesta casi tanto como entrenar**: ~13,5 s por evaluación frente a ~17 s para los 25k pasos de entrenamiento que hay entre dos. Con una política que sobrevive (~255 pasos por episodio), los 50 mapas son ~12.800 pasos jugados uno a uno.
  - Además, torch usa por defecto 10 hilos para lotes de 8 observaciones y compite con los 8 procesos: con 1 hilo, PPO va un 24 % más rápido (Subproc) y un 58 % más rápido (Dummy).
  - En CartPole (7.712 pasos/s) nada de esto pesaba: el entorno es trivial y la evaluación muy corta.
- **Aprendizaje: la hipótesis no se cumple.** Con 50k pasos, PPO no supera a las políticas de referencia en éxito (0 % todas) y apenas en fila máxima (2,10 frente a 1,44–2,06). Lo que ha aprendido es a **no morir**: en v0 no hay cámara, así que quedarse en la fila 0 es 100 % seguro, y con `step: 0.0` no cuesta nada. Moverse arriesga un −1 a cambio de +0,1 por fila. Es un óptimo local esperable a 50k pasos (el presupuesto de v0 es 1M), pero hay que vigilarlo en #12.

**Tiempos para las líneas de RL** (esta máquina, `ppo.yaml`, evaluación cada 25k): a ~800 pasos/s, **1M pasos ≈ 21 min y 2M ≈ 42 min** por semilla. Los 20M de Optuna o del reentreno de PPO serían ~7 h en lugar de 1–2 h, o ~3 h si se aplican las propuestas de abajo. En el Mac de Alberto el simulador va el doble de rápido, así que conviene repetir allí la medida con `python tools/bench_train.py`.

**Pendiente.**
- **Propuestas para Alberto** (es su código; no se han aplicado):
  - `torch.set_num_threads(1)` en `train.py` (o una opción `--threads`): +24 % medido.
  - Una evaluación más barata para ejecuciones largas: jugar los 50 mapas en un VecEnv con `predict` por lotes, o evaluar cada 50k en lugar de cada 25k.
- **Mío (entorno):** optimizar `build_obs` (140 µs por paso; p. ej. construir la rejilla directamente desde `CrossingSim`, sin pasar por el dict C2, y dejar `build_obs(raw_state)` para el adaptador con un test de igualdad). Ganaría como mucho un 10–15 % con Subproc, porque el entorno ya no es el cuello de botella principal.
- **#12 (PPO en v0):** si a 1M pasos sigue quedándose quieto (muchos timeouts, fila máxima baja), probar una penalización por paso pequeña en v0 o documentarlo como resultado del diseño del MDP. Mirar `timeout` en `eval.csv` además de éxito y fila máxima.
- Avisar al equipo de que I2 está listo (comentario en #9).

---

## 2026-12-26 · Adaptador WebSocket: navegador ↔ modelo de Python (Katherine)

**Objetivo.** Que un modelo guardado por `train.py` (C4) juegue en el navegador en lockstep, con la misma observación que vio al entrenar (`build_obs`), y que la partida coincida con la del simulador de Python.

**Hipótesis (antes de probar).** Con `obs.py` compartido y `core.js` idéntico a `sim/`, la partida dirigida por el adaptador reproduce acción por acción la misma política jugada en `RoadCrossingEnv`, para PPO, MaskablePPO y DQN.

**Qué se hizo.**
- `adapter/protocol.py` (C7: validación de mensajes) y `adapter/server.py` (`python -m adapter.server --run <carpeta>`): lee `meta.json`, elige la clase de SB3, se niega a arrancar si `obs_version` o `n_actions` no coinciden, y decide con política determinista (con máscara en MaskablePPO).
- `environment_JS/agent-client.js` (cliente sin DOM) y modo `?agent=ws://…&level=v3&seed=42` en `render.js`. Sin `?agent`, el teclado funciona como siempre.
- `tools/node_agent.mjs`: `core.js` en Node como «navegador» para el test de punta a punta.
- Ampliaciones sobre C7: `ready` lleva `cfg` y los límites del episodio (el navegador juega con las reglas del entrenamiento sin leer el YAML) y `state` lleva `valid` (la máscara, que C2 no incluye).
- `websockets==17.4` en `requirements.txt` y en la comprobación de `setup.sh`/`setup.ps1`.

**Resultado.** `tests/adapter` (12 tests): mensajes, rechazo por `obs_version` o nivel distinto, y partida de punta a punta en v1 con semillas 42 y 10.000 para PPO, MaskablePPO y DQN, con las mismas acciones y la misma fila máxima que en Python. `make test`: 167 en verde (7 s). Prueba manual en el navegador con un MaskablePPO de v0 (4.096 pasos): conecta, el juego avanza en lockstep y muestra el estado del agente.

**Decisiones / Pendiente.**
- Si no llega acción en 2 s, el juego muestra «esperando al agente» y sigue en pausa.
- Falta la prueba con un modelo real (I5, depende de #12) y grabarla para el informe, el guion de la demo y la línea MaskablePPO (5 semillas en v3, tras I4).

---

## 2026-12-26 · evaluación y análisis de DQN (#sin issue, Mauro)

**Objetivo.**
Completar la parte asignada a Mauro: evaluación oficial en los 50 mapas fijos, estadísticas con IC bootstrap e IQM, generación de gráficas y matriz de sensibilidad de `exploration_fraction` para DQN.

**Qué se hizo.**
- Se añadió `evaluate.py` con `evaluate_model(model, level, map_seeds, deterministic=True)` y la salida C5.
- Se creó `analysis/stats.py` para IC 95 % por bootstrap e IQM, y `analysis/plots.py` para las seis gráficas principales.
- Se añadió `dqn_sensitivity.py` para lanzar 3 valores de `exploration_fraction` × 2 semillas en v3.
- Se incorporaron objetivos `make dqn-report`, `make dqn-sensitivity`, `make stats` y `make plots`, además de pruebas específicas y documentación de uso.
- Se añadió `matplotlib` a las dependencias y a la comprobación de `setup.sh`.

**Resultado.**
- Suite completa: **159 tests pasan** y 1 test de paridad Node se omite porque Node no está instalado.
- Smoke test real de DQN en CartPole: modelo guardado, `eval.csv` escrito y `eval_final.json` generado.
- Smoke test de estadísticas y gráficas: las seis imágenes PNG se generan con datos C4/C5 sintéticos.

**Decisiones.**
- La evaluación oficial usa `is_success`, `max_row`, `death_reason` y `truncated` del entorno, sin inferir éxito por el retorno.
- Las gráficas se generan solo desde `runs/` y son compatibles con datos reales y sintéticos.

**Pendiente.**
- Lanzar las cinco semillas 100–104 de DQN en v3 y la matriz 3 × 2 de sensibilidad cuando se quiera gastar el presupuesto completo de cómputo.

---

## 2026-12-28 · Esqueleto del informe en LaTeX (Katherine)

**Objetivo.** Tener el informe final montado en LaTeX dentro del repo, con el contenido que ya conocemos y lo pendiente marcado, y que cualquiera del equipo (Mac o Windows) lo pueda compilar a PDF sin instalar una distribución de LaTeX.

**Qué se hizo.**
- `latex_report/`: `informe.tex` (clase `article`, en español), una sección por archivo en `secciones/` (entorno y MDP, port y paridad, algoritmos, infraestructura, experimentos, adaptador, conclusiones y apéndices), `referencias.bib` (BibTeX) y `figuras/`. El texto sale de `README.md`, `DIARIO.md` y `docs/diseno_proyecto.html`; lo que aún no hay (resultados de v1–v3, Optuna, DQN, MaskablePPO, baselines) está como `\todo{...}`, en rojo en el PDF.
- Compilador: `tecto==0.17.0` en `requirements.txt` (Tectonic empaquetado para pip, con *wheels* para macOS Intel y ARM, Windows y Linux), así que lo instalan `setup.sh` y `setup.ps1` con el resto. Si no está, `make report` usa `tectonic` o `latexmk` del sistema.
- `make report` y `.\make.ps1 report` compilan y sobrescriben `latex_report/informe.pdf`. El PDF se versiona; los auxiliares de la compilación están en `.gitignore`.

**Resultado.** `make report` en macOS (Apple Silicon, Python 3.12) genera un PDF de 14 páginas sin errores ni referencias sin resolver; la primera compilación descarga los paquetes de LaTeX (necesita internet) y las siguientes tardan unos segundos. No se ha podido probar en Windows.

**Decisiones.**
- Tectonic en lugar de TeX Live/MacTeX/MiKTeX (varios GB) y de Overleaf (la sincronización con GitHub es de pago). `tecto` no es un paquete oficial de Tectonic, sino de un mantenedor externo; la versión fijada seguiría disponible en PyPI si dejara de publicarse.
- La bibliografía usa BibTeX clásico, que funciona igual con Tectonic y con latexmk.
- Si dos personas regeneran el PDF en ramas distintas habrá conflicto en el binario: se resuelve recompilando con `make report`.

**Pendiente.**
- Que alguien con Windows ejecute `.\setup.ps1` (o `pip install -r requirements.txt`) y `.\make.ps1 report` para confirmar que compila allí.
- Rellenar los `\todo{...}` según lleguen los resultados (`grep -rn "todo{" latex_report/`) y añadir las gráficas en `latex_report/figuras/`.

---

## 2026-12-28 · Baselines: política aleatoria y heurística (#10, Xabi)

**Objetivo.** Tener el suelo y el listón con los que se compara PPO, evaluables con la misma función que los modelos entrenados, y comprobar que la observación tiene información suficiente para cruzar.

**Qué se hizo.**
- `baselines/random_policy.py`: `RandomPolicy(seed)`, uniforme entre las 5 acciones y reproducible.
- `baselines/heuristic.py`: `HeuristicPolicy(depth=2)`. Solo usa los 361 valores de la observación. Reconstruye la posición de los vehículos en px a partir de la ocupación, busca la ruta más corta entre los árboles visibles y elige la primera acción que sobrevive `depth` saltos de 0,2 s si los vehículos mantienen su velocidad.
- Las dos tienen la interfaz `predict` de SB3, así que `evaluate_model` las acepta sin cambios.
- `tests/baselines/` (31 tests): interfaz, reproducibilidad, casos a mano (avanzar, esperar, apartarse, rodear árboles), ninguna acción contra un árbol o un borde, e intervalos reconstruidos frente a los del simulador.

**Resultado.** 203 tests en verde en total. En los 50 mapas de **ajuste** (20.000–20.049), éxito / fila máxima media:

| Política | v0 | v1 | v2 | v3 |
|---|---:|---:|---:|---:|
| Aleatoria | 0 % / 1,5 | 0 % / 1,5 | 0 % / 1,6 | 0 % / 1,4 |
| Heurística, `depth=2` | 66 % / 42,5 | 48 % / 36,1 | 4 % / 20,3 | 4 % / 20,3 |
| Heurística, `depth=4` | 68 % / 43,3 | 50 % / 36,6 | 14 % / 25,0 | 14 % / 25,0 |

No son las cifras del informe: esas salen de los mapas 10.000–10.049 en #11.

**Lo que aprendimos.**
- **La observación basta para cruzar** en v0 y v1: una regla fija, sin ver el simulador, llega a la meta en la mitad de los mapas o más.
- **Lo que más cuesta es el speedup, no la cámara.** El éxito cae del 48 % al 4 % de v1 a v2, y v3 da casi lo mismo que v2 (como mucho, 1 muerte por cámara en 50 mapas).
- **Casi todas las muertes son callejones sin salida.** En el prototipo, 45 de las 48 muertes de v3 con `depth=2` llegaron cuando ya no quedaba ninguna acción segura. Los pocos fallos de predicción que se miraron fueron en las columnas ±8, donde puede entrar un vehículo que la observación todavía no muestra.

**Decisiones.**
- `depth=2` (+0,2 y +0,4 s, lo que pide #10) es el listón oficial. `depth=4` se da como referencia extra.
- La heurística se ha probado solo en mapas de ajuste, para no diseñarla mirando los de reporte.
- No tiene en cuenta la cámara, porque apenas causa muertes.

**Pendiente.** #11: cifras oficiales en v0–v3 y `max_steps`. En el prototipo, el éxito más lento tardó 141 pasos, así que 300 parece suficiente.

---


## 2026-12-30 · Análisis por nivel y baselines (Mauro)

**Objetivo.** Evitar que las estadísticas y gráficas mezclen niveles y mostrar las políticas de referencia en las curvas de aprendizaje.

**Qué se hizo.**
- `analysis/stats.py`: resumen de éxito separado por nivel y algoritmo, e intervalo bootstrap del IQM.
- `analysis/plots.py`: IQM en la gráfica 02, causas de muerte y fila máxima separadas por nivel, comparación PPO de la gráfica 06 filtrada a v3 y líneas horizontales de baselines desde C5.
- Tests de regresión en `tests/train/test_mauro.py`.

**Resultado.** 11 tests de Mauro pasan en 4,1 s; `make test` pasa con 209 tests en 88,2 s.

**Decisiones / Pendiente.** No se generaron resultados oficiales ni se regeneraron las gráficas: las evaluaciones de #11 en las semillas 10.000–10.049 siguen pendientes.

## 2026-12-30 · Cifras oficiales de las baselines y `max_steps` (#11, Xabi)

**Objetivo.** Medir la política aleatoria y la heurística en los mapas de reporte: son las líneas de referencia de las gráficas y el listón que PPO tiene que superar en cada versión (#12). Con esas partidas, decidir si `max_steps = 300` deja margen.

**Qué se hizo.**
- `tools/eval_baselines.py`: evalúa `random`, `heuristic` (`depth=2`, el listón) y `heuristic_d4` en v0–v3, mapas 10.000–10.049, con `evaluate_model`. Tarda 19 s.
- Guarda `runs/<nivel>/<política>/seed_0/eval_final.json`, que `analysis/stats.py` ya lee. Ruta acordada con Mauro. `runs/` no va a git: las cifras quedan en esta entrada y el comando las regenera.
- Llama a `evaluate_model` mapa a mapa para saber también cuánto tarda el éxito más lento. Un test comprueba que el resultado es el mismo que evaluando todos los mapas de una vez.

**Resultado.** 208 tests en verde (5 nuevos). Dos pasadas seguidas dan las mismas cifras. 50 mapas por celda:

| Nivel | Política | Éxito | Fila máxima media | Muerte por coche | Por camión | Por cámara | Éxito más lento |
|---|---|---:|---:|---:|---:|---:|---:|
| v0 | Aleatoria | 0,0 % | 1,4 | 40,0 % | 60,0 % | 0,0 % | – |
| v0 | Heurística, `depth=2` | 54,0 % | 37,4 | 26,0 % | 20,0 % | 0,0 % | 140 pasos |
| v0 | Heurística, `depth=4` | 54,0 % | 37,4 | 26,0 % | 20,0 % | 0,0 % | 140 pasos |
| v1 | Aleatoria | 0,0 % | 1,6 | 36,0 % | 64,0 % | 0,0 % | – |
| v1 | Heurística, `depth=2` | 40,0 % | 32,6 | 28,0 % | 32,0 % | 0,0 % | 126 pasos |
| v1 | Heurística, `depth=4` | 42,0 % | 32,9 | 26,0 % | 32,0 % | 0,0 % | 126 pasos |
| v2 | Aleatoria | 0,0 % | 1,6 | 30,0 % | 70,0 % | 0,0 % | – |
| v2 | Heurística, `depth=2` | 4,0 % | 22,7 | 50,0 % | 46,0 % | 0,0 % | 91 pasos |
| v2 | Heurística, `depth=4` | 26,0 % | 28,5 | 40,0 % | 34,0 % | 0,0 % | 102 pasos |
| v3 | Aleatoria | 0,0 % | 1,3 | 40,0 % | 54,0 % | 6,0 % | – |
| v3 | Heurística, `depth=2` | 4,0 % | 22,7 | 50,0 % | 46,0 % | 0,0 % | 91 pasos |
| v3 | Heurística, `depth=4` | 26,0 % | 28,5 | 40,0 % | 34,0 % | 0,0 % | 102 pasos |

Ningún episodio llegó al límite de 300 pasos (timeout: 0,0 % en las 12 celdas).

**Lo que aprendimos.**
- **El listón de PPO es 54,0 % en v0, 40,0 % en v1 y 4,0 % en v2 y v3.** Con 50 mapas la incertidumbre es grande. El IC 95 % (Wilson, sobre mapas) va de 40,4 a 67,0 % en v0, de 27,6 a 53,8 % en v1 y de 1,1 a 13,5 % en v2 y v3.
- **Se repite el patrón de los mapas de ajuste:** el éxito se hunde con el speedup (v1 → v2), y la cámara no cambia nada para la heurística (v2 y v3 dan las mismas cifras).
- **Mirar más lejos solo se nota con speedup:** `depth=4` pasa del 4,0 % al 26,0 % en v2 y v3, y en v0 y v1 da casi lo mismo que `depth=2`. En v2 y v3, superar solo el 4,0 % es poco exigente, así que conviene comparar PPO también con `depth=4`.

**Decisiones.**
- **`max_steps` se queda en 300.** El éxito más lento tardó 140 pasos, menos de la mitad del límite, y no hay timeouts. No cambian los YAML ni la observación (que incluye los pasos restantes, divididos entre `max_steps`).

**Pendiente.** Que las gráficas pinten estas líneas (Mauro). Después, #12, empezando por v0.

---

## 2026-12-30 · Correcciones del análisis tras revisión (Mauro)

**Objetivo.** Corregir los problemas visuales y estadísticos detectados al generar las gráficas con las baselines.

**Qué se hizo.**
- `analysis/summary.json` se regeneró como `{}`: en este checkout no hay `eval_final.json` bajo `runs/` para justificar el resumen antiguo de DQN.
- Gráfica 01 en paneles por nivel, con color fijo por política y baselines solo en niveles con curvas.
- Eje X rotado en la gráfica 03; IQM recortado por posición para manejar repeticiones; los resultados cuyo `level` no coincide con su carpeta se descartan.
- Tests de regresión en `tests/train/test_mauro.py`.

**Resultado.** 12 tests de Mauro pasan en 3,4 s; `make test` pasa con 215 tests en 78,1 s.

**Pendiente.** Regenerar `analysis/summary.json` y las gráficas cuando estén disponibles en `runs/` los `eval_final.json` oficiales.

---

## 2026-12-30 · Resultados ligeros de `runs/` en git (#27, Xabi)

**Objetivo.** Que cualquiera del equipo pueda generar las gráficas del informe con las ejecuciones de los cuatro. Hasta ahora git ignoraba `runs/` entera y cada uno tenía solo las suyas.

**Qué se hizo.**
- `.gitignore`: de `runs/` se suben `config.json`, `eval.csv` y `meta.json` de las semillas de reporte (100–104), y todos los `eval_final.json`. `model.zip`, `tb/`, los logs y las pruebas con semillas 0–1 siguen en local. También se ignora `runs_*/`.
- Se suben los 12 `eval_final.json` de las baselines (#11). Esto cambia lo que decía la entrada de #11 («`runs/` no va a git»).
- Salen de git `runs_full/` y `runs_pilot/` (19 archivos, unos 7 MB). Eran pruebas con otra configuración y no valen como resultados finales. Siguen en el historial.
- README y diseño actualizados.

**Resultado.** Con las reglas nuevas aplicadas a una carpeta `runs/` completa, solo pasan los archivos previstos: ningún modelo, log ni prueba con semillas 0–1, salvo los `eval_final.json`.

**Lo que aprendimos.** Se simuló en un clon temporal qué les pasa a los resultados locales:
- Al cambiar a una rama anterior a unos resultados ya subidos, git quita su `meta.json` y deja `model.zip`. `run_matrix.py` lo tomaría por una ejecución a medias y la repetiría desde cero.
- Al hacer pull, git sobrescribe sin avisar un resultado local distinto del subido. Por eso cada ejecución la lanza y la sube una sola persona.

**Decisiones.** Propuesta en #27, aprobada por el equipo. El modelo de la demo irá en una Release de GitHub.

**Pendiente.** Subir las ejecuciones de PPO de #12 en su propio PR.

---

## 2026-12-30 · PPO en v0, primera semilla de 1M pasos (#12, Xabi)

**Objetivo.** Ver si PPO, con la configuración por defecto, aprende a cruzar en v0 y cómo queda frente a la heurística. Es la primera de las tres semillas de v0 (100–102) y cuenta para el informe salga como salga.

**Hipótesis (escrita antes de lanzar).** `ppo.yaml` sin cambios, semilla 100, 1M pasos, evaluación cada 25k en los mapas 10.000–10.049:
- **Éxito final** (media de las 3 últimas evaluaciones): en torno al 40 %, entre el 20 y el 60 %. No superará claramente a la heurística, que logra un 54,0 % (IC 95 %: 40,4–67,0 %).
- **Fila máxima media:** entre 25 y 40 (la heurística llega a 37,4).
- **Quedarse quieto:** con 50k pasos, los timeouts eran del 82–86 % (#9). Bajarán del 50 % antes de los 300k pasos y del 10 % al final, porque cada fila nueva paga +0,1 y quedarse quieto no paga nada.
- **Por qué no espero más:** el único PPO largo que tenemos (v3, 2M pasos, 1 entorno, 10 mapas) acabó con un 13 % de éxito y fila máxima de 24. v0 es más fácil (coches al 60 %, sin speedup ni cámara), pero aquí hay la mitad de pasos.
- **Tiempo:** unos 21 min, a ~800 pasos/s.

**Qué haremos según el resultado** (decidido antes de verlo):
- **Más del 67 %:** supera claramente al listón. Se lanzan las semillas 101 y 102 y, si lo confirman, se pasa a v1.
- **Entre el 40 y el 67 %:** con una semilla no se distingue de la heurística. Se lanzan 101 y 102 antes de sacar conclusiones.
- **Menos del 40 %:** se mira la causa en `eval.csv` (timeouts si se queda quieto, muertes si no cronometra). Los ajustes (`ent_coef`, penalización por paso) se prueban con las semillas 0–1, nunca con la 100.

**Qué se hizo.** `.\make.ps1 train ALGO=ppo LEVEL=v0 SEED=100`, con el commit de la hipótesis (`c42c58f`) y sin cambios locales. Después, `make eval` sobre el modelo final. Resultados en `runs/v0/ppo/seed_100/`.

**Resultado.** **57,3 % de éxito final** (media de las 3 últimas evaluaciones). Los 1.001.472 pasos tardaron 17,7 min (944 pasos/s).

| Política en v0 (50 mapas) | Éxito | Fila máxima media | Muerte por coche | Por camión | Timeout |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` (el listón) | 54,0 % | 37,4 | 26,0 % | 20,0 % | 0,0 % |
| PPO, media de las 3 últimas evaluaciones | 57,3 % | 37,0 | 23,3 % | 14,7 % | 4,7 % |
| PPO, modelo final (`eval_final.json`) | 60,0 % | 39,7 | 10,0 % | 22,0 % | 8,0 % |

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito en torno al 40 %, entre el 20 y el 60 % | 57,3 % | Dentro del rango, pero muy por encima del valor central |
| No supera claramente a la heurística (67 %) | 57,3 % | Sí |
| Fila máxima media entre 25 y 40 | 37,0 | Sí |
| Timeouts por debajo del 50 % antes de 300k | 46 % a los 75k | Sí |
| Timeouts por debajo del 10 % al final | 4,7 % | Sí |
| Unos 21 min | 17,7 min | Algo más rápido |

**Curva.** Primer éxito a los 175k pasos y primera evaluación con un 50 % a los 275k. Entre 325k y 600k la media es del 51,0 %, y entre 625k y 1M, del 59,9 %. De una evaluación a la siguiente hay saltos grandes: en las 10 últimas, el éxito va del 52 al 70 %.

**Interpretación.**
- **PPO aprende a cruzar en v0 con la configuración por defecto.** Quedarse quieto, lo que hacía con 50k pasos en #9, era una fase y no un tope. No hace falta penalización por paso.
- **Iguala a la heurística, pero no la supera claramente.** Mapa a mapa, el modelo final y la heurística aciertan los dos en 16, solo PPO en 14, solo la heurística en 11 y ninguno en 9. Con esos números, la diferencia es compatible con el azar (McNemar exacto, p = 0,69). Esta comparación se decidió después de ver el resultado.
- **Se equivocan en mapas distintos:** la mitad de los mapas los resuelve solo uno de los dos.
- **`max_steps = 300` sigue bastando.** El éxito más lento de PPO tardó 202 pasos (la heurística, 140). De los 4 timeouts del modelo final, dos dejaron de avanzar en los pasos 48 y 81, y los otros dos seguían avanzando, pero lejos de la meta (filas 17 y 32).
- **Es una sola semilla.** No dice nada de la variación entre semillas.

**Pendiente.** Según la regla de arriba (entre el 40 y el 67 %), lanzar las semillas 101 y 102 en v0 con la misma configuración antes de sacar conclusiones o pasar a v1.

---

## 2026-12-30 · PPO en v0, tres semillas (#12, Xabi)

**Objetivo.** Completar v0 con las semillas 101 y 102, como pedía la regla de la entrada anterior, y decidir si PPO supera a la heurística. La hipótesis es la misma de esa entrada.

**Qué se hizo.**
- `.\make.ps1 matrix ALGOS=ppo LEVELS=v0 SEEDS=101-102`, con el commit `8bbccc9` y sin cambios locales. La configuración es idéntica a la de la semilla 100. Tardaron 17,6 y 17,9 min.
- `make eval` sobre los dos modelos finales.
- **Medida extra, decidida después de ver los resultados:** los tres modelos finales y la heurística (`depth=2`) en 500 mapas que no se habían usado nunca (30.000–30.499), con la política determinista. Con 50 mapas no se distinguían.

**Resultado oficial** (50 mapas, 10.000–10.049). **59,3 % de éxito final**, IC 95 % por bootstrap sobre semillas: 54,7–66,0 %. La heurística logra un 54,0 %.

| Semilla | Éxito final (3 últimas evaluaciones) | Fila máxima media | Timeout | Primera evaluación con ≥ 50 % | Éxito del modelo final |
|---|---:|---:|---:|---:|---:|
| 100 | 57,3 % | 37,0 | 4,7 % | 275k | 60,0 % |
| 101 | 66,0 % | 41,0 | 2,7 % | 475k | 68,0 % |
| 102 | 54,7 % | 38,1 | 5,3 % | 400k | 76,0 % |
| **Media** | **59,3 %** | **38,7** | **4,2 %** | – | **68,0 %** |

Con 3 semillas, el bootstrap solo puede moverse entre la peor y la mejor, así que ese intervalo se queda corto. Con la t de Student sale 44,6–74,1 %.

**Resultado en 500 mapas nuevos** (modelos finales):

| Política | Éxito | Fila máxima media | Timeout | Éxito más lento | Solo acierta PPO / solo la heurística |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` | 55,0 % | 37,6 | 0,0 % | 186 pasos | – |
| PPO, semilla 100 | 67,2 % | 40,9 | 2,8 % | 257 pasos | 154 / 93 |
| PPO, semilla 101 | 67,2 % | 41,0 | 1,4 % | 248 pasos | 150 / 89 |
| PPO, semilla 102 | 67,4 % | 41,5 | 2,4 % | 292 pasos | 148 / 86 |

PPO acierta **12,3 puntos más** que la heurística (IC 95 % por bootstrap sobre mapas y semillas: 6,9–17,5). La ventaja aparece en cada semilla por separado (McNemar exacto, p < 0,001 en las tres).

**Interpretación.**
- **Con la métrica oficial no se llega al umbral del 67 %** que nos habíamos puesto para decir «supera claramente». La media se queda en el 59,3 %.
- **Con 500 mapas, PPO sí supera a la heurística**, y por un margen que no se explica por el azar. El umbral era muy exigente: pedía superar el extremo alto de un intervalo hecho con solo 50 mapas.
- **La hipótesis se quedó corta.** Esperaba en torno al 40 % y que no superase claramente a la heurística. Lo primero falla (59,3 %), y lo segundo solo se sostiene con la métrica oficial.
- **Las diferencias entre semillas son sobre todo ruido de los 50 mapas.** Los modelos finales van del 60 al 76 % en ellos, y del 67,2 al 67,4 % en los 500. En el informe no hay que leer nada en que una semilla salga mejor que otra.
- **Salir de «quedarse quieto» depende de la semilla:** la última evaluación con un 50 % o más de timeouts fue a los 50k (100), 225k (101) y 150k (102).
- **`max_steps = 300` va más justo de lo que parecía.** En 500 mapas, el éxito más lento tardó 292 pasos y hay entre un 1,4 y un 2,8 % de timeouts. Subirlo podría ganar, como mucho, esos puntos. No lo cambio: obligaría a repetir las baselines y todo lo entrenado.

**Decisiones.** La cifra del informe para v0 es la oficial (59,3 %), porque es la métrica que fijamos antes. Los 500 mapas se dan como comprobación aparte y diciendo que se decidió después.

**Pendiente.** Decidir si se pasa a v1. Propuesta: sí, porque v0 queda por encima de la heurística en la medida más precisa que tenemos. Antes de lanzar v1 (semillas 100–104) hay que escribir su hipótesis.

---

## 2026-12-30 · PPO en v1, cinco semillas (#12, Xabi)

**Objetivo.** Medir PPO en v1, donde los vehículos van a velocidad normal (en v0 van al 60 %), y ver si supera a la heurística. Es lo único que cambia entre los dos niveles. Se lanzan las semillas 100–104: las 100–102 van a la tabla por versión, y las cinco son el brazo «progreso» de la ablación (#13).

**Paso de v0 a v1.** En v0, PPO supera a la heurística en 500 mapas nuevos, aunque no llegó al umbral del 67 % con la métrica oficial (entrada anterior). Con eso se pasa a v1.

**Referencia, medida antes de lanzar** (v1, los mismos 500 mapas, 30.000–30.499):

| Política | Éxito | Fila máxima media |
|---|---:|---:|
| Heurística, `depth=2` | 53,2 % | 37,8 |
| PPO entrenado en v0, semilla 100 | 11,8 % | 21,1 |
| PPO entrenado en v0, semilla 101 | 5,6 % | 17,1 |
| PPO entrenado en v0, semilla 102 | 14,6 % | 22,7 |

- Lo aprendido en v0 no sirve tal cual en v1: PPO se ajusta a la velocidad con la que entrena.
- La heurística pierde menos de lo que parecía: 1,8 puntos respecto a v0 en 500 mapas. Con los 50 oficiales eran 14 (del 54,0 al 40,0 %).

**Hipótesis (escrita antes de lanzar).** `ppo.yaml` sin cambios, 1M pasos por semilla, evaluación cada 25k en los mapas 10.000–10.049:
- **Éxito final oficial** (media de las 3 últimas evaluaciones, cinco semillas): en torno al 45 %, entre el 30 y el 60 %. En v0 fue del 59,3 %. Baja porque con vehículos más rápidos hay menos margen para cronometrar el cruce.
- **En 500 mapas** (modelos finales): en torno al 55 %, entre el 45 y el 65 %. La ventaja sobre la heurística se reduce mucho desde los 12,3 puntos de v0, y no espero poder distinguirla de cero.
- **Aprende más despacio que en v0:** la primera evaluación con un 50 % de éxito llega después de los 400k pasos en la mayoría de las semillas (en v0, a los 275k, 475k y 400k), y alguna puede no alcanzarlo.
- **Quedarse quieto:** todas las semillas salen de esa fase antes de los 400k pasos y acaban con menos de un 10 % de timeouts.
- **Entre semillas:** menos de 10 puntos entre la mejor y la peor en los 500 mapas.
- **Tiempo:** unos 18 min por semilla, hora y media en total.

**Cómo se decide** (fijado antes de ver los resultados). La cifra del informe es la oficial. Para decidir se usa la diferencia de éxito entre PPO y la heurística en los 500 mapas, con su IC 95 % por bootstrap sobre mapas y semillas, porque en v0 vimos que con 50 mapas hay demasiado ruido:
- **Intervalo entero por encima de 0:** PPO supera a la heurística. Se pasa a v2.
- **Intervalo que incluye el 0:** empate. Se documenta y se pasa a v2 con la configuración por defecto. Aparte, se prueba en v1 un `ent_coef` mayor con las semillas 0–1.
- **Intervalo entero por debajo de 0:** no se pasa a v2 todavía. Primero se prueba `ent_coef` y, si no basta, que «quieto» dure 0,1 s, siempre con las semillas 0–1.

En ningún caso se relanzan las semillas 100–104. Los mapas 30.000–30.499 solo sirven para comparar, nunca para ajustar.

**Qué se hizo.**
- Las cinco semillas se entrenaron con el commit de la hipótesis (`e3b7b4c`) y la misma configuración: solo cambia la semilla. Tardaron entre 22 y 31 min cada una, 2 h 3 min en total.
- `make eval` sobre los cinco modelos finales.
- Los cinco modelos y la heurística (`depth=2`) en los 500 mapas (30.000–30.499), con la política determinista. La heurística repite la cifra de referencia (53,2 %, fila 37,8).

**Resultado oficial** (50 mapas, 10.000–10.049). **8,3 % de éxito final**, IC 95 % por bootstrap sobre semillas: 0,0–24,8 %. La heurística logra un 40,0 %.

| Semilla | Éxito final (3 últimas evaluaciones) | Fila máxima media | Timeout | Primer éxito | Éxito del modelo final |
|---|---:|---:|---:|---:|---:|
| 100 | 0,0 % | 7,7 | 48,7 % | nunca | 0,0 % |
| 101 | 0,0 % | 6,5 | 56,7 % | nunca | 0,0 % |
| 102 | 0,0 % | 7,6 | 53,3 % | nunca | 0,0 % |
| 103 | 41,3 % | 34,1 | 10,7 % | 375k | 28,0 % |
| 104 | 0,0 % | 10,6 | 44,7 % | nunca | 0,0 % |
| **Media** | **8,3 %** | **13,3** | **42,8 %** | – | **5,6 %** |

La tabla por versión usa las semillas 100–102: **0,0 %** en v1.

**Resultado en los 500 mapas** (modelos finales):

| Política | Éxito | Fila máxima media | Timeout | Éxito más lento | Solo acierta PPO / solo la heurística |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` | 53,2 % | 37,8 | 0,0 % | 136 pasos | – |
| PPO, semilla 100 | 0,0 % | 8,3 | 50,8 % | – | 0 / 266 |
| PPO, semilla 101 | 0,0 % | 8,0 | 54,8 % | – | 0 / 266 |
| PPO, semilla 102 | 0,0 % | 11,0 | 45,2 % | – | 0 / 266 |
| PPO, semilla 103 | 40,4 % | 32,9 | 7,6 % | 279 pasos | 87 / 151 |
| PPO, semilla 104 | 0,6 % | 13,9 | 37,6 % | 263 pasos | 0 / 263 |

PPO acierta **45,0 puntos menos** que la heurística (IC 95 % por bootstrap sobre mapas y semillas: de −56,2 a −27,6). Pierde en cada semilla por separado, también en la 103 (McNemar exacto, p < 0,001 en las cinco).

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito oficial en torno al 45 %, entre el 30 y el 60 % | 8,3 % | No |
| En 500 mapas, en torno al 55 %, entre el 45 y el 65 % | 8,2 % | No |
| No se distingue de la heurística | 45,0 puntos por debajo | No |
| Primer 50 % de éxito después de los 400k; alguna puede no llegar | Solo llega la 103, a los 950k | No: cuatro de cinco no llegan |
| Timeouts por debajo del 50 % antes de los 400k y del 10 % al final | La 103 baja del 50 % a los 325k y acaba en el 10,7 %. Las demás acaban entre el 44,7 y el 56,7 % | No |
| Menos de 10 puntos entre la mejor y la peor semilla (500 mapas) | 40,4 puntos | No |
| Unos 18 min por semilla | Entre 22 y 31 min | No |

**Interpretación.**
- **Con la configuración por defecto, PPO no aprende v1 de forma fiable en 1M pasos.** Lo único que cambia respecto a v0 es la velocidad de los vehículos, y basta para pasar del 59,3 al 8,3 %.
- **Aprender es posible, pero depende de la semilla.** La 103 llega al 41,3 %, a la altura de la heurística en los 50 mapas, aunque por debajo en los 500. Aquí las diferencias entre semillas sí son reales, al contrario que en v0. La media no describe a ninguna: hay que enseñar las cinco.
- **Las semillas malas no se quedan quietas: se mueven sin avanzar.** En sus partidas que acaban por tiempo, entre el 18 y el 43 % de las acciones son «quieto», entre el 38 y el 55 % son pasos a los lados y solo entre el 9 y el 15 %, hacia delante. No es la fase de «quieto» de #9.
- **Es posible que 1M pasos se quede corto**, pero no está probado. En las cuatro malas los timeouts bajan al final (de una media del 82–92 % en la primera mitad al 45–57 % en las 3 últimas evaluaciones) sin que eso traiga éxitos.
- **Entrenar en v0 sirve más que empezar en v1.** Los modelos de v0 logran entre un 5,6 y un 14,6 % en v1 sin haberlo visto, más que cuatro de las cinco semillas entrenadas en él. Continuar en v1 desde un modelo de v0 es una alternativa si los ajustes no bastan.

**Decisión** (con la regla fijada antes). El intervalo está entero por debajo de 0: **no se pasa a v2 todavía**. Se prueba primero un `ent_coef` mayor en v1, con las semillas 0–1. Las semillas 100–104 no se relanzan.

**Pendiente.**
- Escribir la hipótesis de `ent_coef` antes de lanzar.
- Revisar la ablación (#13): su brazo «progreso» son estas cinco semillas. Con cuatro de ellas en el 0 %, queda poco margen para que la recompensa escasa salga peor.

---

## 2026-12-30 · Hipótesis: `ent_coef` en v1 (#12, Xabi)

**Objetivo.** Ver si un `ent_coef` mayor hace que PPO aprenda v1 de forma fiable en 1M pasos. Es el primer ajuste que pedía la regla de la entrada anterior. Antes de escribir la hipótesis se ha mirado qué les pasa a las semillas malas, sin entrenar nada.

**Diagnóstico previo.** Curvas de TensorBoard y `eval.csv` de las ejecuciones ya hechas, y los modelos finales jugando v1 en los 50 mapas de ajuste (20.000–20.049):

| Modelo | Éxito | Fila máxima media | Timeout | P(adelante) con tráfico delante | Valor estimado con tráfico delante | Filas por muerte |
|---|---:|---:|---:|---:|---:|---:|
| v1, semilla 100 | 0 % | 8,2 | 44 % | 0,11 | −0,14 | 14,6 |
| v1, semilla 101 | 0 % | 8,3 | 50 % | 0,08 | −0,13 | 16,5 |
| v1, semilla 102 | 0 % | 9,4 | 46 % | 0,11 | −0,07 | 17,3 |
| v1, semilla 104 | 0 % | 14,0 | 26 % | 0,17 | 0,20 | 18,9 |
| v1, semilla 103 | 30 % | 29,4 | 8 % | 0,32 | 1,39 | 47,4 |
| v0, semillas 100–102 | 4–12 % | 14,4–20,1 | 0–2 % | 0,37–0,39 | 1,55–1,76 | 15,3–22,9 |

- **Se atascan delante del tráfico.** Las cuatro malas pasan entre el 71 y el 75 % de los pasos con una fila de coches o camiones delante, y casi nunca eligen avanzar.
- **No les falta exploración.** Entre los 200k y los 900k pasos, su entropía está entre 0,77 y 0,99 (el máximo con 5 acciones es 1,61). En las que aprenden baja a 0,39–0,51 después de despegar.
- **Lo que parece fallar es la cuenta entre riesgo y premio.** Una fila paga 0,1 y morir resta 1, así que, sin contar la meta, avanzar solo compensa si se cruzan más de 10 filas por muerte. En ese mismo tramo, el retorno de entrenamiento de las cuatro está en torno a 0 (entre −0,18 y 0,10): moverse a los lados sale igual de bien que intentarlo.
- **Las cuatro empiezan a avanzar justo al final.** La fila máxima media pasa de 5, y ya no baja de ahí, a los 900k, 975k, 975k y 925k pasos (semillas 100, 101, 102 y 104). En la 103 fue a los 325k, y en v0, entre los 100k y los 250k. Desde ese punto hasta la primera evaluación con un 30 % de éxito pasaron 300k pasos en la 103 y entre 100k y 150k en v0. Con 1M pasos, a las malas no les dio tiempo. El umbral de 5 filas se ha elegido después de ver las curvas.

**¿Ataca `ent_coef` el problema?** Creo que no. Más entropía reparte más las acciones, pero no cambia cuánto paga avanzar, y cruzar con más acciones al azar mata más. Podría incluso retrasar el despegue, que en todas las semillas buenas coincide con una bajada de la entropía. Se prueba porque la regla estaba fijada y porque descartarlo cuesta unas dos horas.

**¿Y partir de los modelos de v0?** Ataca el problema de forma más directa: esos modelos ya avanzan ante el tráfico y en v1 fallan por morir (88–94 %), no por quedarse parados. Pero no puede ser el siguiente paso sin hablarlo:
- El diseño deja el *curriculum* fuera de la fase 1 (sección 6 y decisión D2): cada versión se entrena desde cero.
- Serían 2M pasos en total, así que habría que compararlo con 2M pasos desde cero en v1, no con las cinco semillas de 1M.
- No sirve para la ablación (#13), que necesita entrenar desde cero.
- `train.py` no permite continuar desde un modelo.

**Qué se va a lanzar.** v1 con `ppo.yaml`, cambiando solo `ent_coef`. Son 1M pasos por ejecución, cuatro en total:

| `ent_coef` | Semillas | Carpeta |
|---|---|---|
| 0,03 (3 veces el actual) | 0 y 1 | `runs_ent/0.03/` |
| 0,1 (10 veces el actual) | 0 y 1 | `runs_ent/0.1/` |

- Con dos valores se ve si el efecto crece con `ent_coef`. Si solo se probara 0,03 y fallara, quedaría la duda de si era poco.
- Cada valor va en su carpeta porque, si no, los dos escribirían en `runs/v1/ppo/seed_0/`.
- La referencia con 0,01 son las cinco semillas ya entrenadas, que no se relanzan: aprende una de cinco.
- Tiempo: entre 22 y 31 min por ejecución, de 1 h 30 min a 2 h en total, una detrás de otra. Si cabe en memoria, de dos en dos.
- Se entrena con un hilo de torch (`OMP_NUM_THREADS=1`), y la referencia, con los que usa por defecto. Cambia la velocidad (#9) y, como mucho, el redondeo; no el algoritmo.

**Hipótesis (escrita antes de lanzar).**
- **Éxito:** ningún valor funciona según el criterio de abajo. Con 0,03 aprende como mucho una de las dos semillas. Con 0,1, ninguna.
- **Entropía** (media entre los 200k y los 900k pasos, en las semillas que no despeguen antes): entre 1,0 y 1,2 con 0,03, y por encima de 1,2 con 0,1.
- **Despegue** (fila máxima media de 5 o más, sin volver a bajar): con 0,03, después de los 600k pasos en al menos una semilla. Con 0,1, en ninguna antes de 1M.
- **Timeouts al final** (3 últimas evaluaciones): por encima del 40 % en las semillas que no aprendan.

Si 0,03 hace despegar a las dos semillas antes de los 400k pasos, mi explicación está mal y sí faltaba exploración.

**Cómo se decide** (fijado antes de lanzar). Se mide el éxito del modelo final, con la política determinista, en 200 mapas de ajuste (20.000–20.199). No se usan los oficiales (10.000–10.049) ni los 30.000–30.499. `eval.csv` se calcula siempre en los oficiales, así que solo sirve para describir las curvas. Una semilla **aprende** si llega al 25 % de éxito: las malas se quedan entre el 0 y el 0,6 % en 500 mapas, y la 103 logra un 40,4 %.
- **Aprenden las dos semillas de un valor:** ese valor funciona. Si pasa con los dos, se elige el de mayor éxito medio. Si con 0,01 aprende una de cada cinco semillas, que salgan dos de dos por azar tiene un 4 % de probabilidad por valor, y un 8 % de que pase en alguno de los dos. Es un indicio, no una prueba: antes de cambiar `ppo.yaml` hay que confirmarlo con semillas nuevas.
- **Aprende solo una:** no basta. Con 0,01 pasaría al menos una vez de cada tres por azar (36 %).
- **No aprende ninguna:** `ent_coef` se descarta y se queda en 0,01.

No se añaden valores ni semillas después de ver los resultados.

**Si no funciona.** La regla de la entrada anterior pasa a que «quieto» dure 0,1 s. Con este diagnóstico propongo cambiar el orden y probar antes **2M pasos desde cero** en v1, con las semillas 0–1 y sin tocar nada más (unos 45–60 min por semilla). Comprueba directamente si a las malas les faltaba tiempo, no cambia el MDP y es la referencia que haría falta para partir de v0. Está por decidir.

**Qué se hizo.**
- Las cuatro ejecuciones, con el commit de la hipótesis (`32777e0`) y sin cambios en el código. Tardaron 23,5 y 19,9 min (0,03) y 32,0 y 32,2 min (0,1), unos 45 min en total porque se solaparon.
- Las de 0,1 se lanzaron con `--no-subproc`, porque otra ejecución con 8 procesos no cabía en memoria. Antes se repitieron así los primeros 25k pasos de 0,03 con la semilla 0, y la evaluación salió idéntica.
- Los cuatro modelos finales, los cinco de referencia y la heurística, en los 200 mapas de ajuste (20.000–20.199).

**Resultado.** Ninguna semilla llega al 25 % que pedía el criterio.

| `ent_coef` | Semilla | Éxito (200 mapas) | Fila máxima media | Timeout | Despegue | Éxito en `eval.csv` (3 últimas) |
|---|---|---:|---:|---:|---:|---:|
| 0,03 | 0 | 23,0 % | 28,8 | 27,5 % | 450k | 28,0 % |
| 0,03 | 1 | 20,0 % | 27,1 | 28,5 % | 600k | 17,3 % |
| 0,1 | 0 | 20,0 % | 28,1 | 23,0 % | 100k | 21,3 % |
| 0,1 | 1 | 18,5 % | 26,6 | 27,5 % | 175k | 15,3 % |
| 0,01 (referencia) | 100, 101, 102 y 104 | 0,0 % | 8,3–13,8 | 40,5–56,0 % | 900k–975k | 0,0 % |
| 0,01 (referencia) | 103 | 35,5 % | 32,7 | 10,0 % | 325k | 41,3 % |
| Heurística, `depth=2` | – | 51,5 % | 36,5 | 0,0 % | – | – |

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Ningún valor funciona según el criterio | Ninguna semilla llega al 25 % | Sí |
| Entropía entre 1,0 y 1,2 con 0,03 | Entre 1,07 y 1,19 antes de despegar | Sí |
| Entropía por encima de 1,2 con 0,1 | 1,26 y 1,27 | Sí |
| Con 0,03, alguna semilla despega después de los 600k | A los 450k y a los 600k justos | No, por poco |
| Con 0,1, ninguna despega antes de 1M | A los 100k y a los 175k | No |
| Timeouts por encima del 40 % en las que no aprendan | Entre el 22,0 y el 28,0 % | No |

**Interpretación.**
- **La predicción principal se cumple, pero mi explicación estaba mal.** Dije que más entropía no ayudaría y podría retrasar el despegue. Ha pasado lo contrario: las cuatro despegan antes que las cuatro malas, y cuanto mayor es `ent_coef`, antes lo hacen.
- **`ent_coef` saca a PPO del atasco, pero no le enseña a llegar a la meta.** Las cuatro logran entre un 18,5 y un 23,0 %, cuando cuatro de las cinco de referencia se quedan en el 0 %. A cambio, ninguna alcanza a la 103, y todas siguen lejos de la heurística.
- **Con 0,1 despega pronto y se estanca.** La fila máxima media ya supera 20 a los 250k y 350k pasos y acaba en torno a 25–27. Es posible que tanta entropía impida afinar el cruce: la política con la que entrena sigue eligiendo muchas acciones al azar y su retorno no pasa de 0,3, frente a 1,4–1,6 con 0,03. No está probado.
- **El umbral está cerca.** Con 200 mapas, el 23,0 % de 0,03 tiene un margen de unos ±6 puntos, así que no se distingue del 25 %. No lo cambio después de ver los resultados.
- **Son dos semillas por valor.** La mejora en el despegue es consistente, pero no sirve para elegir entre 0,03 y 0,1.

**Decisión** (con la regla fijada antes). **`ent_coef` constante se descarta y `ppo.yaml` se queda en 0,01.** No se añaden valores ni semillas a este experimento.

**Pendiente.** Decidir el siguiente ajuste en v1. Hay tres opciones, y cada una necesita su hipótesis antes de lanzar:
- **`ent_coef` decreciente**, de 0,1 a 0,01 a lo largo del entrenamiento: alto para salir del atasco y bajo para afinar. Es la que sugieren estos datos, pero sale de haberlos visto, así que habría que confirmarla con semillas nuevas. Hay que añadir un *callback* a `train.py`.
- **2M pasos desde cero** con 0,01, como se proponía arriba.
- **«Quieto» de 0,1 s**, lo que decía la regla original. Cambia el MDP.

---

## 2026-12-30 · Hipótesis: `ent_coef` decreciente en v1 (#12, Xabi)

**Objetivo.** Ver si empezar con `ent_coef` alto y bajarlo durante el entrenamiento junta lo bueno de los dos extremos: salir pronto del atasco, como con 0,1, y afinar el cruce, como la semilla 103 con 0,01. La idea sale de los resultados de la entrada anterior, así que lo que se vea con las semillas 0–1 hay que confirmarlo con semillas nuevas.

**Diagnóstico previo.** Los modelos ya entrenados, en 50 mapas de ajuste (20.000–20.049). «Determinista» elige siempre la acción más probable, como en la evaluación. «Con sorteo» elige según las probabilidades, como al entrenar:

| Modelo | Entropía | Éxito determinista | Éxito con sorteo | Filas por muerte, determinista | Filas por muerte, con sorteo |
|---|---:|---:|---:|---:|---:|
| 0,1, semilla 0 | 1,2 | 28 % | 2 % | 52,2 | 13,5 |
| 0,1, semilla 1 | 1,2 | 20 % | 0 % | 51,5 | 10,4 |
| 0,03, semilla 0 | 0,8 | 22 % | 6 % | 45,2 | 27,1 |
| 0,03, semilla 1 | 0,9 | 20 % | 6 % | 38,0 | 30,9 |
| 0,01, semilla 103 | 0,5 | 30 % | 28 % | 47,4 | 43,5 |

- **Con 0,1, el sorteo de acciones mata al agente mientras entrena.** Cruza entre 10 y 14 filas por muerte, casi el punto en que avanzar deja de compensar (10), y rara vez llega lejos. Así aprende poco de las filas altas y de la meta.
- **En la 103 el sorteo apenas cuesta nada**, porque su entropía es baja.
- Esto apoya bajar `ent_coef` después del despegue, pero no prueba que baste: son 50 mapas por modelo.

**Qué se va a lanzar.** v1 con `ppo.yaml`, 1M pasos, cambiando solo `ent_coef`:
- **Calendario:** baja en línea recta de 0,1 a 0,01 durante los primeros 500k pasos y se queda en 0,01 los otros 500k. Con 0,1 constante, las dos semillas despegaron antes de los 175k; en ese punto el calendario va por 0,07. La 103 necesitó 300k pasos desde el despegue hasta el 30 % de éxito, y aquí quedan 500k con 0,01.
- **Fase 1:** semillas 0 y 1, las mismas que con 0,03 y 0,1.
- **Fase 2, solo si la 1 sale bien:** semillas 2, 3 y 4, que no se han usado nunca. Las 100–104 no se relanzan.
- **Carpeta:** `runs_ent/dec/`.
- **Tiempo:** unos 35 min la fase 1 y unos 45 la fase 2, en paralelo hasta donde dé la memoria.

**Cambio de código** (`train.py` y `training/evaluation.py`, de Alberto). SB3 no admite un calendario para `ent_coef`, pero lee `self.ent_coef` en cada actualización, así que un *callback* nuevo (`EntCoefSchedule`) lo cambia antes de cada una. Se activa con `--ent-final 0.01 --ent-decay-steps 5e5`, queda guardado en `config.json` (`ent_schedule`) y el valor se registra en TensorBoard (`train/ent_coef`). Sin esas opciones nada cambia: 25k pasos en v1 dan los mismos pesos y el mismo `eval.csv` que antes. Tres tests nuevos; pasan los 218.

**Hipótesis (escrita antes de lanzar).**
- **Despegue** (fila máxima media de 5 o más, sin volver a bajar): las dos semillas antes de los 300k pasos.
- **Sin recaída:** al bajar `ent_coef` no vuelven al atasco. Desde los 500k, la fila máxima media no baja de 15 en ninguna evaluación.
- **Entropía** (media de los últimos 200k pasos): entre 0,4 y 0,6, como en las semillas que aprenden con 0,01.
- **Éxito del modelo final** (200 mapas): en torno al 33 %, entre el 25 y el 42 %. Mejor que con `ent_coef` constante (18,5–23,0 %) y por debajo de la heurística (51,5 %).
- **Timeouts del modelo final** (200 mapas): por debajo del 15 % (con 0,03 y 0,1 constantes, entre el 23,0 y el 28,5 %).

Si la entropía baja de 0,6 y el éxito sigue en el 23 % o menos, la explicación del sorteo está mal: el estancamiento no venía de ahí.

**Cómo se decide** (fijado antes de lanzar). Igual que en la entrada anterior: éxito del modelo final, determinista, en los mapas 20.000–20.199. El listón de cada semilla sube del 25 al **30 %**, para que superarlo sea mejorar los valores constantes y no repetirlos: el mejor de ellos, con un 23,0 %, tiene un margen de unos ±6 puntos.
- **Fase 1, llegan las dos semillas:** se lanza la fase 2.
- **Fase 1, llega una o ninguna:** se descarta y no se lanza la fase 2.
- **Fase 2, llegan al menos 4 de las 5 semillas (0–4):** el calendario funciona y se propone como configuración de PPO para v1. Con 0,01 llega una de cada cinco, así que superar las dos fases por azar tendría una probabilidad de alrededor del 0,4 %.
- **Fase 2, llegan 3 o menos:** no es fiable y se descarta.

No se cambian el calendario, el listón ni las semillas después de ver los resultados. Superar el criterio no es superar a la heurística: eso se mide aparte.

**Si no funciona.** Se pasa a 2M pasos desde cero con 0,01, la opción que ya estaba propuesta. No se prueban más variantes de `ent_coef`: con las mismas semillas y los mismos mapas, a la larga alguna saldría bien por azar.

**Qué se hizo (fase 1).** Las semillas 0 y 1, a la vez y con el commit de la hipótesis (`2d26d2f`). Tardaron 22,7 y 22,6 min. Se usó `--no-subproc` y un hilo de torch, como con 0,1 constante. Después, los dos modelos finales en los 200 mapas de ajuste (20.000–20.199).

**Resultado (fase 1).** Las dos semillas pasan del 30 %.

| `ent_coef` | Semilla | Éxito (200 mapas) | Fila máxima media | Timeout | Despegue | Éxito en `eval.csv` (3 últimas) |
|---|---|---:|---:|---:|---:|---:|
| De 0,1 a 0,01 | 0 | 46,5 % | 35,2 | 5,0 % | 225k | 46,0 % |
| De 0,1 a 0,01 | 1 | 49,5 % | 36,2 | 7,5 % | 175k | 50,7 % |
| 0,03 constante | 0 y 1 | 23,0 y 20,0 % | 28,8 y 27,1 | 27,5 y 28,5 % | 450k y 600k | 28,0 y 17,3 % |
| 0,1 constante | 0 y 1 | 20,0 y 18,5 % | 28,1 y 26,6 | 23,0 y 27,5 % | 100k y 175k | 21,3 y 15,3 % |
| 0,01 constante | 103 (la mejor de cinco) | 35,5 % | 32,7 | 10,0 % | 325k | 41,3 % |
| Heurística, `depth=2` | – | 51,5 % | 36,5 | 0,0 % | – | – |

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Las dos despegan antes de los 300k | A los 225k y 175k | Sí |
| Sin recaída: fila máxima media de 15 o más desde los 500k | El mínimo es 25,2 y 26,5 | Sí |
| Entropía final entre 0,4 y 0,6 | 0,48 y 0,50 | Sí |
| Éxito en torno al 33 %, entre el 25 y el 42 % | 46,5 y 49,5 % | No: sale mejor |
| Timeouts por debajo del 15 % | 5,0 y 7,5 % | Sí |

**Interpretación (fase 1).**
- **El calendario junta las dos ventajas:** despega pronto y sigue mejorando cuando baja la entropía. Con las mismas semillas, el éxito es más del doble que con `ent_coef` constante.
- **La explicación del sorteo aguanta**, aunque dos semillas no la prueban.
- **Se acerca a la heurística, pero no la supera.** De media queda 3,5 puntos por debajo en estos 200 mapas, y con dos semillas no se puede decir si es una diferencia real.
- **Puede que aún le falten pasos:** en las dos, las 3 últimas evaluaciones están entre las seis mejores de la curva.
- **Es un resultado de ajuste, no del informe.** La idea salió de estas mismas semillas y mapas; la confirmación es la fase 2.

**Decisión** (con la regla fijada antes). Llegan las dos semillas: **toca la fase 2**, con las semillas 2, 3 y 4, el mismo calendario y el mismo listón. Hacen falta al menos 4 de las 5, es decir, que lleguen 2 de las 3 nuevas.

**Qué se hizo (fase 2).** Las semillas 2, 3 y 4, a la vez, con el commit `ab76a9b` y el mismo código, calendario y mapas que en la fase 1. Tardaron entre 28,5 y 29,0 min.

**Resultado (fase 2).** Las tres semillas nuevas pasan del 30 %. En total, **cinco de cinco**, con un 49,9 % de éxito medio en los 200 mapas de ajuste (heurística: 51,5 %).

| Semilla | Éxito (200 mapas) | Fila máxima media | Timeout | Despegue | Primer 30 % de éxito | Éxito en `eval.csv` (3 últimas) |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 52,5 % | 36,0 | 8,0 % | 225k | 500k | 52,7 % |
| 3 | 47,5 % | 36,3 | 9,5 % | 300k | 600k | 58,0 % |
| 4 | 53,5 % | 37,5 | 6,0 % | 100k | 425k | 47,3 % |
| **Media de las semillas 2–4** | **51,2 %** | **36,6** | **7,8 %** | – | – | **52,7 %** |
| **Media de las semillas 0–4** | **49,9 %** | **36,2** | **7,2 %** | – | – | **50,9 %** |

Las predicciones de la fase 1, en las semillas nuevas: sin recaída (el mínimo desde los 500k es 26,2), entropía final entre 0,47 y 0,49 y timeouts por debajo del 15 %, las tres se cumplen. El despegue antes de los 300k falla por poco en la semilla 3, que lo hace a los 300k justos. El éxito vuelve a quedar por encima del 25–42 % previsto.

**Interpretación (fase 2).**
- **La mejora se confirma con semillas que no se usaron para elegir el calendario.** Con `ent_coef` 0,01 aprendía una de cada cinco; con el calendario, las cinco.
- **También desaparece la lotería entre semillas:** van del 46,5 al 53,5 %, una diferencia que cabe en el ruido de 200 mapas (unos ±7 puntos por semilla).
- **PPO queda a la par de la heurística en estos mapas, no por encima.** Para saber si la supera hay que medirlo aparte, con más mapas. En v0 le sacaba 12,3 puntos en 500 mapas.
- **El listón de la fase 2 se midió en los mismos mapas de ajuste que la fase 1.** No se ha elegido nada mirándolos entre una fase y otra, pero la cifra del informe tiene que salir de otros.

**Decisión** (con la regla fijada antes). Llegan 5 de 5 (hacían falta 4): **el calendario funciona y se propone como configuración de PPO para v1.** `ppo.yaml` no se toca todavía, porque lo usan también v0, #13 y Alberto.

**Pendiente** (son decisiones, no están tomadas).
- **Cómo se reporta v1.** Propuesta: configuración nueva con su propio nombre y carpeta, semillas 100–104, escribiendo antes la hipótesis. El 8,3 % de `ppo` se mantiene en el informe al lado: no se sustituye. Hay que acordarlo, porque la regla era no relanzar esas semillas, y se fijó para `ppo` por defecto.
- **La ablación (#13).** Con `ppo.yaml`, su brazo «progreso» está casi en el 0 %. Con el calendario en los dos brazos habría margen para comparar.
- Avisar a Alberto del cambio en `train.py`.

---

## 2026-12-30 · Hipótesis: PPO con `ent_coef` decreciente en v1, semillas de reporte (#12, Xabi)

**Objetivo.** Medir en v1, con las semillas de reporte y los mapas oficiales, la configuración confirmada en la entrada anterior, y ver si supera a la heurística. Es la cifra que iría al informe.

**Por qué se usan otra vez las semillas 100–104.** La regla de no relanzarlas evita repetir una configuración hasta que salga bien. Aquí la configuración es otra, se eligió solo con las semillas 0–4 y los mapas de ajuste, y se lanza una sola vez. Los resultados de `ppo` (8,3 %) no se borran ni se sustituyen: el informe enseña los dos y cuenta cómo se llegó del uno al otro.

**Qué se va a lanzar.**
- **Configuración nueva, `ppo_ent`** (`configs/algos/ppo_ent.yaml`): igual que `ppo.yaml`, pero con `ent_coef` de 0,1 a 0,01 durante los primeros 500k pasos y 0,01 después. `ppo.yaml` no cambia.
- v1, semillas 100–104, 1M pasos, evaluación cada 25k en los mapas 10.000–10.049. Resultados en `runs/v1/ppo_ent/seed_<n>/`, que `.gitignore` ya trata como las demás semillas de reporte.
- Con un hilo de torch y `--no-subproc`, en dos tandas (tres y dos semillas): alrededor de una hora en total.
- Después, `make eval` sobre los cinco modelos finales y los 500 mapas (30.000–30.499), que no se han usado para ajustar nada.

**Cambio de código.** El calendario solo se podía dar por línea de comandos, y olvidar las opciones habría entrenado con 0,1 constante sin avisar. Ahora va en el YAML (`ent_schedule`), así que basta `--algo ppo_ent`. En 25k pasos de v1 da los mismos pesos que las opciones usadas en las semillas 0–4, y `ppo` sigue dando los mismos que antes. Pasan los 220 tests, dos de ellos nuevos.

**Hipótesis (escrita antes de lanzar).** Las semillas de ajuste dieron un 50,9 % en `eval.csv` y un 49,9 % en 200 mapas:
- **Éxito final oficial** (media de las 3 últimas evaluaciones, cinco semillas): en torno al 50 %, entre el 44 y el 56 %. La heurística logra un 40,0 % en esos 50 mapas.
- **En 500 mapas** (modelos finales): en torno al 51 %, entre el 46 y el 56 %. No espero poder distinguirla de la heurística (53,2 %).
- **Fiabilidad:** las cinco semillas pasan del 30 % en los 500 mapas, con menos de 10 puntos entre la mejor y la peor.
- **Frente a `ppo`** en los mismos 500 mapas (8,2 %): al menos 35 puntos más de media.
- **Timeouts** en los 500 mapas: por debajo del 12 % en cada semilla.

**Cómo se decide** (fijado antes de ver los resultados). La cifra del informe es la oficial. Para decidir se usa, como en v1 con `ppo`, la diferencia de éxito con la heurística en los 500 mapas, con su IC 95 % por bootstrap sobre mapas y semillas:
- **Intervalo entero por encima de 0:** PPO supera a la heurística. Se pasa a v2 con `ppo_ent`.
- **Intervalo que incluye el 0:** empate. Se documenta y se pasa a v2 con `ppo_ent`.
- **Intervalo entero por debajo de 0:** PPO pierde, pero se documenta y se decide con el equipo si se pasa a v2 o se prueban 2M pasos. Con la entrega el 11 de enero, no se abre otra ronda de ajustes sin acordarlo.

En la tabla va lo que salga. No se cambia la configuración después ni se repite ninguna semilla.

**Qué se hizo.**
- Las cinco semillas, con el commit de la hipótesis (`4748be5`) y una sola vez cada una. Tardaron entre 33 y 41 min, hasta tres a la vez: algo menos de hora y cuarto en total.
- `make eval` sobre los cinco modelos finales.
- Los cinco modelos y la heurística (`depth=2`) en los 500 mapas (30.000–30.499), con la política determinista. La heurística acierta los mismos mapas que en la medida de `ppo`.

**Resultado oficial** (50 mapas, 10.000–10.049). **47,6 % de éxito final**, IC 95 % por bootstrap sobre semillas: 43,5–50,5 % (con la t de Student, 42,0–53,2 %). La heurística logra un 40,0 % y `ppo`, un 8,3 %.

| Semilla | Éxito final (3 últimas evaluaciones) | Fila máxima media | Timeout | Primera evaluación con ≥ 50 % | Éxito del modelo final |
|---|---:|---:|---:|---:|---:|
| 100 | 40,0 % | 33,5 | 8,0 % | nunca | 40,0 % |
| 101 | 49,3 % | 35,9 | 8,0 % | 975k | 56,0 % |
| 102 | 48,0 % | 35,1 | 11,3 % | 750k | 50,0 % |
| 103 | 48,7 % | 35,8 | 4,0 % | 975k | 44,0 % |
| 104 | 52,0 % | 35,5 | 3,3 % | 875k | 42,0 % |
| **Media** | **47,6 %** | **35,2** | **6,9 %** | – | **46,4 %** |

La tabla por versión usa las semillas 100–102: **45,8 %** en v1.

**Resultado en los 500 mapas** (modelos finales):

| Política | Éxito | Fila máxima media | Timeout | Éxito más lento | Solo acierta PPO / solo la heurística |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` | 53,2 % | 37,8 | 0,0 % | 136 pasos | – |
| `ppo_ent`, semilla 100 | 49,2 % | 35,7 | 4,6 % | 273 pasos | 117 / 137 |
| `ppo_ent`, semilla 101 | 53,6 % | 37,5 | 3,4 % | 248 pasos | 120 / 118 |
| `ppo_ent`, semilla 102 | 48,0 % | 36,3 | 7,2 % | 284 pasos | 110 / 136 |
| `ppo_ent`, semilla 103 | 41,8 % | 33,9 | 7,0 % | 277 pasos | 96 / 153 |
| `ppo_ent`, semilla 104 | 56,2 % | 38,3 | 7,0 % | 287 pasos | 118 / 103 |
| **`ppo_ent`, media** | **49,8 %** | **36,3** | **5,8 %** | – | – |
| `ppo`, media | 8,2 % | 14,8 | 39,2 % | – | – |

`ppo_ent` acierta **3,4 puntos menos** que la heurística (IC 95 % por bootstrap sobre mapas y semillas: de −10,3 a 3,2). Por separado, solo la 103 se distingue de ella, y es peor (McNemar exacto, p < 0,001; en las demás, p entre 0,11 y 0,95).

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito oficial en torno al 50 %, entre el 44 y el 56 % | 47,6 % | Sí |
| En 500 mapas, en torno al 51 %, entre el 46 y el 56 % | 49,8 % | Sí |
| No se distingue de la heurística | −3,4 puntos (de −10,3 a 3,2) | Sí |
| Las cinco pasan del 30 % en los 500 mapas | Entre el 41,8 y el 56,2 % | Sí |
| Menos de 10 puntos entre la mejor y la peor | 14,4 puntos | No |
| Al menos 35 puntos más que `ppo` | 41,6 puntos más | Sí |
| Timeouts por debajo del 12 % en cada semilla | Entre el 3,4 y el 7,2 % | Sí |

**Interpretación.**
- **`ppo_ent` aprende v1 de forma fiable.** Pasa del 8,2 al 49,8 % en los mismos 500 mapas y con las mismas semillas, y ya no hay ninguna que se quede en el 0 %.
- **Empata con la heurística; no la supera.** El intervalo deja abierto desde perder por 10 puntos hasta ganar por 3. Con la métrica oficial parece ganar (47,6 frente a 40,0 %), pero en esos 50 mapas la heurística sale peor de lo que es: en los 500 logra un 53,2 %. En el informe hay que dar las dos cifras.
- **Las diferencias entre semillas no son solo ruido.** Entre la 103 y la 104 hay 14,4 puntos con 500 mapas. Las semillas de ajuste estaban más juntas (7 puntos), así que ahí me quedé corto.
- **Falla distinto que la heurística:** cada uno resuelve entre 96 y 153 mapas que el otro no.

**Decisión** (con la regla fijada antes). El intervalo incluye el 0: **empate. Se documenta y se pasa a v2 con `ppo_ent`.** No se repite ninguna semilla.

**Pendiente.**
- Escribir la hipótesis de v2 antes de lanzar.
- **Comparación entre versiones.** Decidido (Xabi): v0 no se repite con `ppo_ent`. v1 está medido con las dos configuraciones y sirve de puente: `ppo` cubre v0 y v1, y `ppo_ent`, de v1 en adelante. En la tabla hay que indicar la configuración de cada fila y no restar entre filas distintas (59,3 % en v0 y 47,6 % en v1 no son comparables). Si #14 necesitara esa cifra, serían algo más de media hora de cómputo.
- **Ablación (#13).** Si se acuerda usar `ppo_ent` en los dos brazos, estas cinco semillas serían el brazo «progreso» y solo habría que entrenar las cinco de `v1_sparse`.
- Avisar a Alberto de los cambios en `train.py`: también afectan a Optuna, que busca `ent_coef` constantes de 0,01 como máximo.

---

## 2026-12-30 · Hipótesis: PPO en v2, tres semillas (#12, Xabi)

**Objetivo.** Medir PPO en v2 y ver si supera a la heurística. Respecto a v1 solo cambia el *speedup*: todo el tráfico va un 2 % más rápido por cada fila de la fila máxima, hasta el doble en la fila 50. El multiplicador está en la observación.

**Paso de v1 a v2.** En v1, `ppo_ent` empata con la heurística en 500 mapas, y con la regla fijada eso basta para pasar.

**Referencia, medida antes de lanzar** (v2, mapas 30.000–30.499):

| Política | Éxito | Fila máxima media | Timeout | Llega a la fila 20 | Llega a la fila 40 |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` (el listón) | 5,0 % | 21,7 | 0,0 % | 49 % | 14 % |
| Heurística, `depth=4` | 19,0 % | 26,6 | 0,0 % | 57 % | 30 % |
| `ppo_ent` entrenado en v1, semillas 100–104 | 0,0–0,2 % | 18,6–19,5 | 2,4–5,6 % | 43–48 % | 2–4 % |

- **Lo aprendido en v1 no llega a la meta en v2.** Los modelos de v1 cruzan bien las primeras filas, donde la velocidad es casi la de v1, y casi todos caen antes de la fila 40.
- **El listón oficial es poco exigente aquí.** `depth=4` llega a la meta casi cuatro veces más, así que se compara también con ella, como ya se dijo en #11.

**Qué se va a lanzar.** v2 con `ppo_ent.yaml` sin cambios, semillas 100–102, 1M pasos y evaluación cada 25k en los mapas 10.000–10.049. Las tres a la vez, con un hilo de torch y `--no-subproc`: unos 40 min. Resultados en `runs/v2/ppo_ent/seed_<n>/`. No hace falta tocar código. El calendario se eligió en v1 y no se ajusta para v2.

**Hipótesis (escrita antes de lanzar).**
- **Éxito final oficial** (media de las 3 últimas evaluaciones, tres semillas): en torno al 18 %, entre el 8 y el 30 %. Muy por debajo del 47,6 % de v1, porque en las últimas filas el tráfico va casi al doble y cada error se paga antes.
- **En 500 mapas** (modelos finales): en torno al 18 %, entre el 8 y el 28 %. Por encima de `depth=2` (5,0 %) y sin poder distinguirse de `depth=4` (19,0 %).
- **Fila máxima media** en los 500 mapas: entre 25 y 31.
- **Despegue** (fila máxima media de 5 o más, sin volver a bajar): antes de los 350k pasos en las tres. Las primeras filas son casi iguales que en v1.
- **Dónde muere:** al menos el 60 % de las partidas de los 500 mapas llega a la fila 20 y menos del 40 % llega a la 40. Lo difícil es el final, no el principio.
- **Timeouts** en los 500 mapas: por debajo del 10 % en cada semilla.

Si los modelos se quedan por debajo de la fila 20, como los de v1, la explicación de que lo difícil es el final está mal: el *speedup* estorbaría desde el principio.

**Cómo se decide** (fijado antes de ver los resultados). La cifra del informe es la oficial. Para decidir se usa la diferencia de éxito en los 500 mapas, con su IC 95 % por bootstrap sobre mapas y semillas. Con tres semillas el intervalo se queda corto, así que se da también la diferencia de cada semilla por separado (McNemar exacto).
- **Intervalo entero por encima de 0 frente a `depth=2`:** se pasa a v3 con `ppo_ent`. Si además queda entero por encima de 0 frente a `depth=4`, se dice que PPO supera a las dos. Si no, que supera al listón oficial, pero no a la heurística que mira más lejos.
- **Intervalo que incluye el 0 o queda por debajo frente a `depth=2`:** no se pasa a v3 todavía. Se mira la causa y se decide con el equipo, sin abrir otra ronda de ajustes por mi cuenta.

En la tabla va lo que salga. No se repite ninguna semilla, y los mapas 30.000–30.499 solo sirven para comparar.

**Qué se hizo** (31 dic).
- Las tres semillas, con el commit de la hipótesis (`c608854`), a la vez y una sola vez cada una. Tardaron entre 32,7 y 33,9 min.
- `make eval` sobre los tres modelos finales.
- Los tres modelos en los 500 mapas (30.000–30.499), con la política determinista. Las referencias son las de la tabla de arriba, sin repetirlas.
- Después, un diagnóstico sin entrenar nada, en mapas de ajuste (20.000–20.099).
- `make test`: 220 tests en verde. No se ha tocado código.

**Resultado oficial** (50 mapas, 10.000–10.049). **0,0 % de éxito final en las tres semillas.** Con las tres en 0, el IC por bootstrap no dice nada (0,0–0,0 %). La heurística logra un 4,0 % con `depth=2` y un 26,0 % con `depth=4`.

| Semilla | Éxito final (3 últimas evaluaciones) | Fila máxima media | Timeout | Despegue | Éxito del modelo final |
|---|---:|---:|---:|---:|---:|
| 100 | 0,0 % | 15,3 | 34,0 % | 225k | 0,0 % |
| 101 | 0,0 % | 14,7 | 36,7 % | 375k | 0,0 % |
| 102 | 0,0 % | 12,1 | 50,0 % | 425k | 0,0 % |
| **Media** | **0,0 %** | **14,0** | **40,2 %** | – | **0,0 %** |

**Resultado en los 500 mapas** (modelos finales):

| Política | Éxito | Fila máxima media | Timeout | Llega a la fila 20 | Llega a la fila 40 |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` | 5,0 % | 21,7 | 0,0 % | 49 % | 14 % |
| Heurística, `depth=4` | 19,0 % | 26,6 | 0,0 % | 57 % | 30 % |
| `ppo_ent`, semilla 100 | 0,2 % | 16,2 | 32,8 % | 34,8 % | 0,8 % |
| `ppo_ent`, semilla 101 | 0,0 % | 16,0 | 37,0 % | 35,2 % | 0,4 % |
| `ppo_ent`, semilla 102 | 0,0 % | 13,1 | 48,8 % | 20,4 % | 0,0 % |
| **`ppo_ent`, media** | **0,1 %** | **15,1** | **39,5 %** | **30,1 %** | **0,4 %** |

Entre las tres ganan una sola partida de 1.500. Diferencia de éxito, con IC 95 % por bootstrap sobre mapas y semillas:
- **Frente a `depth=2`:** −4,9 puntos (de −7,0 a −3,1).
- **Frente a `depth=4`:** −18,9 puntos (de −22,4 a −15,5).
- **Por separado,** las tres semillas son peores que las dos heurísticas (McNemar exacto, p < 0,001 en los seis casos).

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito oficial en torno al 18 %, entre el 8 y el 30 % | 0,0 % | No |
| En 500 mapas, en torno al 18 %, entre el 8 y el 28 % | 0,1 % | No |
| Por encima de `depth=2` | 4,9 puntos por debajo | No |
| No se distingue de `depth=4` | 18,9 puntos por debajo | No |
| Fila máxima media entre 25 y 31 | 15,1 | No |
| Despegue antes de los 350k pasos en las tres | 225k, 375k y 425k | No (solo la 100) |
| Al menos el 60 % llega a la fila 20 | 30,1 % | No |
| Menos del 40 % llega a la 40 | 0,4 % | Sí, pero porque casi nadie pasa de la 20 |
| Timeouts por debajo del 10 % en cada semilla | Entre el 32,8 y el 48,8 % | No |

**Diagnóstico** (exploratorio, sin hipótesis previa). Los modelos de v1 y de v2, semillas 100–102, jugando en los dos niveles, en 100 mapas de ajuste:

| Entrenado en | Juega en | Éxito | Fila máxima media | Timeout | Acciones «adelante» |
|---|---|---:|---:|---:|---:|
| v1 | v1 | 50 % | 36,2 | 6 % | 38 % |
| v1 | v2 | 1 % | 19,6 | 5 % | 36 % |
| v2 | v1 | 4 % | 21,1 | 50 % | 23 % |
| v2 | v2 | 0 % | 15,4 | 40 % | 20 % |

- **Entrenar en v2 sale peor que entrenar en v1, incluso para jugar en v2.** En los 500 mapas, los modelos de v1 con las mismas semillas llegan de media a la fila 19,0, y los de v2, a la 15,1 (−3,9 filas; IC 95 %: de −5,9 a −2,2).
- **No han aprendido a cruzar bien ni sin *speedup*.** En v1, donde el tráfico no se acelera, solo aciertan el 4 %.
- **Avanzan poco.** Avanzan en una de cada cinco acciones y muchas veces agotan los 300 pasos, casi siempre sin acabar parados. En los timeouts de v2, la fila máxima mediana está entre la 14 y la 18,5.
- **Aprenden mucho más despacio.** A los 500k pasos, cuando `ent_coef` ya ha bajado a 0,01, los de v1 iban por las filas 25–27 y los de v2, por las 8–13.

**Interpretación.**
- **La explicación de la hipótesis estaba mal.** Dije que lo difícil sería el final y que, si se quedaban por debajo de la fila 20, el *speedup* estorbaría desde el principio. Ha pasado lo segundo: el problema está en el aprendizaje, no solo en las últimas filas.
- **Causa probable, sin demostrar:** en v2, avanzar acelera el tráfico, así que cada fila ganada hace más peligroso lo que queda y la prudencia compensa antes. Además, el calendario de `ent_coef`, elegido en v1, deja de explorar a los 500k pasos, cuando en v2 todavía se está aprendiendo lo básico. Con estos datos no se puede separar un efecto del otro.
- **No está claro que baste con más pasos.** La 102 seguía subiendo al final (fila 13 en la última evaluación), pero la 100 no mejora desde los 625k (oscila entre las filas 14 y 21).

**Decisión** (con la regla fijada antes). El intervalo frente a `depth=2` queda entero por debajo de 0: **no se pasa a v3 todavía.** En la tabla va el 0,0 %. No se repite ninguna semilla ni se abre otra ronda de ajustes sin acordarlo con el equipo.

**Pendiente.** Decidir con el equipo, con la entrega el 11 de enero. Las pruebas irían con semillas y mapas de ajuste:
- **Partir del modelo de v1** y seguir entrenando en v2. Es la opción que mejor encaja con el diagnóstico, porque los de v1 ya llegan más lejos en v2 que los entrenados desde cero. Hay que añadir a `train.py` la carga de un modelo, y en la tabla ya no sería PPO desde cero.
- **Alargar el calendario y el presupuesto** (p. ej. 2M pasos, con `ent_coef` bajando durante 1M). No toca código, pero cuesta el doble de cómputo y v2 dejaría de tener el mismo presupuesto que v1.
- **Dejar v2 como está** y contarlo en el informe (#14) como el coste del *speedup*.
- **Avisar a Alberto:** v3 también tiene *speedup*, más la cámara, así que el «PPO por defecto» de v3 corre el mismo riesgo.

---

## 2026-12-31 · Hipótesis: v2 con 2M pasos desde cero (#12, Xabi)

**Objetivo.** Ver si PPO aprende v2 desde cero con el doble de pasos y un calendario de `ent_coef` el doble de largo. Con 1M se queda en el 0,0 % (entrada anterior).

**Por qué esto primero** (decidido, Xabi). De las opciones que quedaban abiertas es la única que respeta la decisión D2 (cada versión se entrena desde cero) sin tocar el MDP. Partir del modelo de v1 queda para después, y solo si esto falla y el equipo está de acuerdo. Entonces este experimento haría falta igualmente: 1M en v1 más 1M en v2 hay que compararlo con 2M desde cero, no con 1M.

**Diagnóstico previo**, sin entrenar nada:
- **La observación no pierde información con el *speedup*.** La velocidad de cada fila ya incluye el multiplicador y no se satura: 376 px/s como máximo, con la escala en 500.
- **Avanzar compensa mucho menos que en v1.** Con sorteo de acciones, como al entrenar, los modelos de v2 cruzan entre 17,1 y 22,4 filas por muerte (100 mapas de ajuste, semillas 100–102), y los de v1 en v1, entre 54,9 y 63,2. Por debajo de 10, avanzar deja de compensar. Es una media de toda la partida: en las filas altas, con el tráfico más rápido, será menor.

**Referencia, medida antes de lanzar** (v2, 200 mapas de ajuste, 20.000–20.199):

| Política | Éxito | Fila máxima media | Timeout | Llega a la fila 20 | Llega a la fila 40 |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` (el listón) | 3,5 % | 20,3 | 0,0 % | 45,5 % | 9,5 % |
| Heurística, `depth=4` | 16,5 % | 24,9 | 0,0 % | 53,0 % | 26,5 % |
| Modelos de v1, semillas 0–2, sin entrenar en v2 | 0,0–1,0 % | 18,2–21,1 | 4,0–5,5 % | 42,0–54,5 % | 2,5–6,5 % |

**Qué se va a lanzar.** v2 con `ppo_ent`, 2M pasos, semillas de ajuste 0, 1 y 2, cambiando solo el calendario: `ent_coef` baja de 0,1 a 0,01 durante 1M pasos, para que tenga la misma forma que con 1M. Las tres a la vez, con un hilo de torch y `--no-subproc`: unos 70 min. Resultados en `runs_2m/`.

`train.py --algo ppo_ent --level v2 --seed N --no-subproc --runs-dir runs_2m --steps 2e6 --ent-final 0.01 --ent-decay-steps 1e6`

**Hipótesis (escrita antes de lanzar).** En los 200 mapas de ajuste, modelos finales:
- **Éxito:** en torno al 2 % de media, entre el 0 y el 8 %. No espero que llegue al listón de abajo.
- **Fila máxima media:** entre 15 y 21.
- **Timeouts:** por encima del 20 % en cada semilla.

Si las tres pasan del 10 %, estaba equivocado: a PPO le faltaban pasos y exploración, y no un punto de partida mejor.

**Cómo se decide** (fijado antes de lanzar). Éxito del modelo final, determinista, en los mapas 20.000–20.199. `eval.csv` usa los mapas oficiales, así que solo sirve para describir las curvas. Una semilla **aprende v2** si llega al **10 %**: es casi el triple del listón, y una política igual de buena que `depth=2` lo alcanzaría por azar menos de una vez de cada 10.000.
- **Aprenden las tres:** se propone medirlo en v2 con las semillas 100–102 y los mapas oficiales, con su propia hipótesis. En la tabla iría en una fila aparte, por el cambio de presupuesto, junto al 0,0 % con 1M, que no se sustituye.
- **Aprenden dos o menos:** no es fiable y se descarta. Se habla con el equipo si se prueba partir de v1. No se prueban más variantes desde cero: la entrega es el 11 de enero.

No se cambian el listón, los pasos ni las semillas después de ver los resultados.

**Preparado, sin lanzar: partir del modelo de v1.** El diseño (sección 6) dice que «ya es un *curriculum* manual», y D2 lo deja fuera de la fase 1, así que necesita el acuerdo del equipo y su propia hipótesis. Sería 1M en v2 desde los modelos de ajuste de v1 (`runs_ent/dec/`), con las mismas semillas.
- **Opción nueva `--init-from CARPETA`** (`train.py` y `training/common.py`, de Alberto), que también se puede poner en el YAML (`init_from`). Carga los pesos y el estado de Adam de otra ejecución. Los hiperparámetros son los de la configuración nueva y los pasos cuentan desde 0. `{seed}` se cambia por la semilla.
- **Comprobaciones.** Antes de crear o borrar nada, mira que coincidan el algoritmo, la versión de la observación y las acciones, y que la carpeta de partida no sea la de salida.
- **Registro.** El origen queda en `config.json` y `meta.json`, con su commit, sus pasos y el SHA-256 del modelo. Los `total_steps` de `meta.json` son solo los de esa ejecución.
- **Configuración `ppo_ent_ft`:** `ppo.yaml` (`ent_coef` 0,01, donde acaba el calendario de `ppo_ent`) más el modelo de v1 de la misma semilla.
- **Sin la opción nada cambia:** 4.096 pasos en v2 dan los mismos pesos y el mismo `eval.csv` que antes. Pasan los 224 tests, cuatro de ellos nuevos, y `check-env`.

**Qué se hizo.** Las tres semillas, con el commit de la hipótesis (`80d8bf5`), a la vez y una sola vez cada una. Tardaron entre 53,8 y 55,1 min. Después, los tres modelos finales en los 200 mapas de ajuste (20.000–20.199), con la política determinista.

**Resultado.** Ninguna semilla llega al 10 %.

| Política | Éxito | Fila máxima media | Timeout | Llega a la fila 20 | Llega a la fila 40 | Despegue | Éxito en `eval.csv` (3 últimas) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2M desde cero, semilla 0 | 1,0 % | 19,8 | 20,5 % | 49,0 % | 7,5 % | 575k | 1,3 % |
| 2M desde cero, semilla 1 | 0,0 % | 17,1 | 41,5 % | 39,0 % | 0,0 % | 350k | 0,0 % |
| 2M desde cero, semilla 2 | 3,0 % | 24,6 | 23,5 % | 61,0 % | 17,0 % | 225k | 1,3 % |
| **Media** | **1,3 %** | **20,5** | **28,5 %** | **49,7 %** | **8,2 %** | – | **0,9 %** |
| Heurística, `depth=2` | 3,5 % | 20,3 | 0,0 % | 45,5 % | 9,5 % | – | – |
| Heurística, `depth=4` | 16,5 % | 24,9 | 0,0 % | 53,0 % | 26,5 % | – | – |

Diferencia de éxito, con IC 95 % por bootstrap sobre mapas y semillas: −2,2 puntos frente a `depth=2` (de −5,5 a 1,2) y −15,2 frente a `depth=4` (de −20,8 a −9,7).

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito en torno al 2 %, entre el 0 y el 8 % | 1,3 % | Sí |
| Fila máxima media entre 15 y 21 | 20,5 | Sí |
| Timeouts por encima del 20 % en cada semilla | Entre el 20,5 y el 41,5 % | Sí, la 0 por poco |

**Interpretación.**
- **Con el doble de pasos avanza más, pero no llega a la meta.** En los 50 mapas de `eval.csv`, la fila máxima media de las 3 últimas evaluaciones pasa de 14,0 a 20,0. Son semillas distintas de las de 1M, así que es una comparación orientativa.
- **Entrenar 2M pasos en v2 no se distingue de no entrenar nada en v2.** Los modelos de v1 con las mismas semillas llegan en estos mapas a la fila 19,4; estos, 1,1 filas más (IC 95 %: de −1,8 a 4,0).
- **No está claro que alargar más baste.** Las semillas 0 y 1 están estancadas desde los 1,4M pasos, en torno a las filas 16–18. La 2 seguía mejorando al final (de la fila 19,6 a la 24,3 en los últimos 600k), pero es la mejor de las tres y se queda en el 3,0 %.
- **Sigue agotando el tiempo:** más de una de cada cuatro partidas acaba en timeout, y en las heurísticas, ninguna.

**Decisión** (con la regla fijada antes). No aprende ninguna: **se descarta, y no se prueban más variantes desde cero.** Toca hablar con el equipo si se prueba partir del modelo de v1. Mientras tanto, v2 se queda en el 0,0 % oficial y no se pasa a v3.

**Pendiente.**
- **Acordar con el equipo** si se parte del modelo de v1 (D2), preguntado en #31. Si se acepta, hay que escribir su hipótesis antes de lanzar; la comparación con 2M desde cero ya está hecha. Si no, v2 se cuenta en el informe (#14) con el 0,0 %.
- Avisar a Alberto de `--init-from` y de los cambios anteriores en `train.py`, y de que v3 también lleva *speedup*.

---

## 2026-12-31 · Hipótesis: v2 partiendo del modelo de v1 (#12, #31, Xabi)

**Objetivo.** Ver si PPO aprende v2 cuando sigue entrenando desde el modelo de v1. Desde cero no lo consigue ni con 1M ni con 2M pasos (dos entradas anteriores).

**Esto es un *curriculum* manual** (diseño, sección 6), y la decisión D2 lo deja fuera de la fase 1. El equipo ha aceptado probarlo (pregunta en #31, respuesta por el grupo). Vale solo para este experimento: v0 y v1 se quedan como están, entrenados desde cero.

**Referencia** (v2, 200 mapas de ajuste, 20.000–20.199, ya medida en las entradas anteriores):

| Política | Éxito | Fila máxima media | Timeout | Llega a la fila 20 | Llega a la fila 40 |
|---|---:|---:|---:|---:|---:|
| Modelo de v1 sin entrenar en v2, semilla 0 | 0,0 % | 18,2 | 5,0 % | 43,0 % | 2,5 % |
| Modelo de v1 sin entrenar en v2, semilla 1 | 0,5 % | 19,0 | 4,0 % | 42,0 % | 5,0 % |
| Modelo de v1 sin entrenar en v2, semilla 2 | 1,0 % | 21,1 | 5,5 % | 54,5 % | 6,5 % |
| 2M desde cero en v2, media de las semillas 0–2 | 1,3 % | 20,5 | 28,5 % | 49,7 % | 8,2 % |
| Heurística, `depth=2` (el listón) | 3,5 % | 20,3 | 0,0 % | 45,5 % | 9,5 % |
| Heurística, `depth=4` | 16,5 % | 24,9 | 0,0 % | 53,0 % | 26,5 % |

**Qué se va a lanzar.** 1M pasos en v2 con `ppo_ent_ft`, semillas de ajuste 0, 1 y 2. Cada una sigue desde su propio modelo de v1 (`runs_ent/dec/`), así que suma 2M pasos en total, los mismos que el experimento desde cero.
- **`ent_coef` se queda en 0,01**, donde acabó en v1. No se vuelve a subir, para no deshacer lo aprendido.
- Las tres a la vez, con un hilo de torch y `--no-subproc`: unos 35 min. Resultados en `runs_ft/`.

`train.py --algo ppo_ent_ft --level v2 --seed N --no-subproc --runs-dir runs_ft --init-from "runs_ent/dec/v1/ppo/seed_{seed}"`

**Hipótesis (escrita antes de lanzar).** En los 200 mapas de ajuste, modelos finales:
- **Éxito:** en torno al 12 % de media, entre el 4 y el 22 %. Por encima de `depth=2`, de los 2M desde cero y de su propio punto de partida, y sin superar a `depth=4`.
- **Fila máxima media:** entre 23 y 28, frente a 19,4 de partida.
- **Timeouts:** por debajo del 15 % en cada semilla. No se vuelve tan prudente como los entrenados desde cero.
- **Sin recaída:** en `eval.csv`, la fila máxima media no baja de 12 en ninguna evaluación.

Si no gana ni 2 filas de media a su punto de partida, mi explicación está mal: el problema no sería que en v2 cuesta aprender a cruzar desde cero, sino algo del propio v2 (el tiempo de reacción o la cuenta entre riesgo y premio) que este entrenamiento no arregla.

**Cómo se decide** (fijado antes de lanzar). Igual que con los 2M desde cero: éxito del modelo final, determinista, en los mapas 20.000–20.199. `eval.csv` usa los mapas oficiales, así que solo sirve para describir las curvas y para la predicción de la recaída. Una semilla **aprende v2** si llega al **10 %**.
- **Aprenden las tres:** se mide `ppo_ent_ft` en v2 con las semillas 100–102 y los mapas oficiales, con su propia hipótesis. Partiría de los modelos de v1 de esas semillas. En la tabla va en una fila aparte, marcada como *curriculum* manual de 2M pasos, junto al 0,0 % desde cero, que no se sustituye.
- **Aprenden dos o menos:** no es fiable y se descarta. v2 se cierra en el 0,0 % y se explica en el informe (#14). No se prueban más variantes: la entrega es el 11 de enero.

Se da también la diferencia con los 2M desde cero, con su IC 95 % por bootstrap sobre mapas y semillas, para saber si la mejora viene del punto de partida. No se cambian el listón, los pasos ni las semillas después de ver los resultados.

**Qué se hizo.** Las tres semillas, con el commit de la hipótesis (`846cd40`), a la vez y una sola vez cada una. Tardaron entre 22,0 y 22,4 min. Después, los tres modelos finales en los 200 mapas de ajuste (20.000–20.199), con la política determinista.

**Resultado.** Solo la semilla 2 llega al 10 %. La 1 se queda a tres mapas.

| Política | Éxito | Fila máxima media | Timeout | Llega a la fila 20 | Llega a la fila 40 | Éxito en `eval.csv` (3 últimas) |
|---|---:|---:|---:|---:|---:|---:|
| Desde v1, semilla 0 | 2,0 % | 26,2 | 30,5 % | 68,0 % | 20,0 % | 1,3 % |
| Desde v1, semilla 1 | 8,5 % | 28,2 | 17,5 % | 69,0 % | 27,5 % | 6,0 % |
| Desde v1, semilla 2 | 11,5 % | 29,1 | 14,5 % | 71,0 % | 27,0 % | 10,0 % |
| **Desde v1, media** | **7,3 %** | **27,8** | **20,8 %** | **69,3 %** | **24,8 %** | **5,8 %** |
| 2M desde cero, media | 1,3 % | 20,5 | 28,5 % | 49,7 % | 8,2 % | 0,9 % |
| Heurística, `depth=2` | 3,5 % | 20,3 | 0,0 % | 45,5 % | 9,5 % | – |
| Heurística, `depth=4` | 16,5 % | 24,9 | 0,0 % | 53,0 % | 26,5 % | – |

Diferencias de la media, con IC 95 % por bootstrap sobre mapas y semillas:

| Frente a | Éxito (puntos) | Fila máxima media |
|---|---:|---:|
| Su modelo de v1, sin entrenar en v2 | 6,8 (de 2,0 a 11,8) | 8,4 (de 6,5 a 10,3) |
| 2M desde cero | 6,0 (de 0,5 a 11,7) | 7,3 (de 3,0 a 11,3) |
| Heurística, `depth=2` | 3,8 (de −1,5 a 9,5) | 7,5 (de 4,8 a 10,1) |
| Heurística, `depth=4` | −9,2 (de −16,5 a −2,0) | 2,9 (de −0,1 a 5,8) |

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito en torno al 12 %, entre el 4 y el 22 % | 7,3 % | Sí, en la parte baja |
| Por encima de los 2M desde cero y de su punto de partida | 6,0 y 6,8 puntos más | Sí |
| Por encima de `depth=2` | 3,8 puntos más, pero el intervalo incluye el 0 | No se puede afirmar |
| Sin superar a `depth=4` | 9,2 puntos menos | Sí |
| Fila máxima media entre 23 y 28 | 27,8 | Sí |
| Timeouts por debajo del 15 % en cada semilla | 30,5, 17,5 y 14,5 % | No (solo la 2) |
| Sin recaída: la fila máxima media no baja de 12 en `eval.csv` | El mínimo es 17,1 | Sí |

**Interpretación.**
- **El punto de partida importa.** Con los mismos 2M pasos en total, empezar por v1 llega 7,3 filas más lejos que entrenar siempre en v2. Es lo que esperaba: en v2 cuesta aprender a cruzar desde cero.
- **Llega lejos, pero le cuesta rematar.** Alcanza la fila 40 casi tantas veces como `depth=4` (24,8 frente a 26,5 %), y gana menos de la mitad (7,3 frente a 16,5 %).
- **Se vuelve más prudente, y eso no lo esperaba.** Los timeouts pasan del 4,8 % del modelo de v1 al 20,8 %. Encaja con que en las filas altas avanzar compense poco, pero no está probado.
- **No es fiable entre semillas:** del 2,0 al 11,5 %.
- **Seguían mejorando.** En las tres, los últimos 200k pasos son los de más éxito en `eval.csv`. No se alarga: la regla lo descarta y no hay tiempo para otra ronda. Puede ir al informe como trabajo futuro.

**Decisión** (con la regla fijada antes). Aprende una de tres: **se descarta y v2 se cierra en el 0,0 % oficial.** No se prueban más variantes ni se lanzan las semillas 100–102 con `ppo_ent_ft`. El listón no se baja, aunque la semilla 1 se quede cerca.

**Para el informe (#14).** En la tabla por versión va el 0,0 % de `ppo_ent` en v2. Estos resultados se pueden contar aparte, diciendo que son de semillas y mapas de ajuste: explican por qué v2 cuesta tanto.

**Pendiente.**
- **Decidir con el equipo qué se hace con v3.** Tiene el mismo *speedup* y además la cámara, y #12 comparte esas ejecuciones con Alberto.
- Contar el resultado en #31.
- Avisar a Alberto de los cambios en `train.py`.

---

## 2026-12-31 · Hipótesis: PPO en v3, semillas de reporte (#12, Xabi)

**Objetivo.** Medir `ppo_ent` en v3, la última versión de la fase 1. Respecto a v2 solo cambia la cámara: a los 2 s empieza a avanzar sola, y el agente muere si se queda más de 5 filas por detrás.

**Por qué se pasa a v3 sin haber superado v2.** #12 lo permite si se documenta el motivo, y está en las entradas anteriores: v2 se cierra en el 0,0 %. La tabla por versión necesita la fila de v3 aunque sea baja.

**Reparto** (propuesto por Xabi, por confirmar con Alberto). #12 preveía compartir las ejecuciones de `ppo`. En su lugar, Xabi lanza `ppo_ent` y Alberto, `ppo`, los dos con las semillas 100–104 y 2M pasos. Así la serie de `ppo_ent` queda completa (v1, v2 y v3), Alberto tiene su configuración por defecto y las dos se pueden comparar en v3.

**Referencia, medida antes de lanzar** (v3, mapas 30.000–30.499):

| Política | Éxito | Fila máxima media | Muere por la cámara | Timeout | Llega a la fila 20 | Llega a la fila 40 |
|---|---:|---:|---:|---:|---:|---:|
| Heurística, `depth=2` (el listón) | 5,0 % | 21,7 | 0,2 % | 0,0 % | 48,8 % | 13,8 % |
| Heurística, `depth=4` | 18,8 % | 26,5 | 0,4 % | 0,0 % | 56,4 % | 29,6 % |
| `ppo_ent` entrenado en v1, semillas 100–104 | 0,0–0,2 % | 17,6–19,1 | 8,8–15,0 % | 0,0 % | 39,6–45,6 % | 1,8–2,8 % |
| `ppo_ent` entrenado en v2, semillas 100–102 | 0,0 % | 10,1–12,7 | 58,4–75,6 % | 0,0 % | 9,6–20,4 % | 0,0–0,2 % |

- **A las heurísticas la cámara no les cuesta nada:** sacan lo mismo que en v2. Lo difícil de v3 para una política que avanza sigue siendo el *speedup*.
- **A los modelos de v2 los mata la cámara.** Se quedaban dando vueltas, y aquí eso es morir.
- **Quedarse quieto deja de salir gratis.** En v1 y v2, no avanzar daba 0 y morir, −1, así que el agente podía estancarse ahí. En v3, no avanzar también acaba en −1.

**Qué se va a lanzar.** v3 con `ppo_ent.yaml` sin cambios, semillas 100–104, 2M pasos (el presupuesto de v3) y evaluación cada 25k en los mapas 10.000–10.049. El calendario de `ent_coef` sigue siendo el de v1 y v2 (500k pasos), para que sea la misma configuración. En dos tandas (tres y dos semillas), con un hilo de torch y `--no-subproc`: algo menos de dos horas. Resultados en `runs/v3/ppo_ent/seed_<n>/`.

`train.py --algo ppo_ent --level v3 --seed N --no-subproc`

**Hipótesis (escrita antes de lanzar).**
- **Éxito final oficial** (media de las 3 últimas evaluaciones, cinco semillas): en torno al 3 %, entre el 0 y el 10 %. La heurística logra un 4,0 % con `depth=2` y un 26,0 % con `depth=4` en esos 50 mapas.
- **En 500 mapas** (modelos finales): en torno al 3 %, entre el 0 y el 10 %. Sin poder distinguirse de `depth=2` (5,0 %) y por debajo de `depth=4` (18,8 %).
- **Fila máxima media** en los 500 mapas: entre 17 y 25. Más que `ppo_ent` en v2 con 1M pasos (15,1), aunque v3 tiene una dificultad más. Parte de la mejora puede venir de los 2M pasos: en v2 desde cero dieron 20,5, con otras semillas y otros mapas.
- **Despegue** (fila máxima media de 5 o más, sin volver a bajar): antes de los 300k pasos en al menos cuatro de las cinco. En v2 fue a los 225k, 375k y 425k.
- **Muertes por la cámara** en los 500 mapas: entre el 5 y el 30 % en cada semilla. **Timeouts:** por debajo del 1 %.
- **Frente a `ppo`** (cuando estén las ejecuciones de Alberto): menos diferencia que en v1, donde eran 41,6 puntos de éxito. Espero menos de 5 puntos, y menos de 5 filas de fila máxima media, porque el atasco del que saca `ent_coef` alto aquí tiene menos sentido.

Hay dos resultados que tirarían mi explicación:
- **El despegue no se adelanta respecto a v2:** el problema de v2 no era que quedarse parado saliera gratis.
- **No supera la fila 18,2** (la media de los modelos de v1 sin entrenar en v3): entrenar desde cero en v3 no aportaría nada, como pasó en v2.

**Cómo se decide** (fijado antes de ver los resultados). Es la última versión, así que no hay que decidir si se pasa a otra. La cifra del informe es la oficial, salga lo que salga. Para las conclusiones se usan los 500 mapas, con IC 95 % por bootstrap sobre mapas y semillas:
- **Frente a cada heurística,** en éxito: se dice que PPO la supera o pierde solo si el intervalo queda entero a un lado del 0. Si lo incluye, no se distinguen.
- **Frente a `ppo`,** en éxito y, si los dos se quedan cerca del 0 %, en fila máxima media.

No se cambia la configuración después ni se repite ninguna semilla. No se abre otra ronda de ajustes en v3 para #12: el ajuste de esta versión es el de Alberto con Optuna.

**Qué se hizo.**
- Las cinco semillas, con el commit de la hipótesis (`233246e`) y una sola vez cada una, hasta tres a la vez. Tardaron entre 28,9 y 38,5 min: alrededor de 1 h 10 min en total.
- `make eval` sobre los cinco modelos finales.
- Los cinco modelos en los 500 mapas (30.000–30.499), con la política determinista. Las referencias son las de la tabla de arriba, sin repetirlas.
- El reparto se le propuso a Alberto en #12, con las ejecuciones ya en marcha. Falta su respuesta.

**Resultado oficial** (50 mapas, 10.000–10.049). **12,3 % de éxito final**, IC 95 % por bootstrap sobre semillas: 9,3–14,4 % (con la t de Student, 8,2–16,3 %). La heurística logra un 4,0 % con `depth=2` y un 26,0 % con `depth=4`.

| Semilla | Éxito final (3 últimas evaluaciones) | Fila máxima media | Muere por la cámara | Primer éxito | Éxito del modelo final |
|---|---:|---:|---:|---:|---:|
| 100 | 13,3 % | 28,1 | 15,3 % | 150k | 6,0 % |
| 101 | 15,3 % | 27,1 | 14,7 % | 125k | 14,0 % |
| 102 | 12,7 % | 29,1 | 11,3 % | 75k | 4,0 % |
| 103 | 13,3 % | 30,4 | 8,0 % | 50k | 22,0 % |
| 104 | 6,7 % | 27,2 | 14,7 % | 250k | 14,0 % |
| **Media** | **12,3 %** | **28,4** | **12,8 %** | – | **12,0 %** |

La tabla por versión usa las semillas 100–102: **13,8 %** en v3.

**Resultado en los 500 mapas** (modelos finales):

| Política | Éxito | Fila máxima media | Muere por la cámara | Llega a la fila 20 | Llega a la fila 40 | Solo acierta PPO / solo `depth=2` |
|---|---:|---:|---:|---:|---:|---:|
| Heurística, `depth=2` | 5,0 % | 21,7 | 0,2 % | 48,8 % | 13,8 % | – |
| Heurística, `depth=4` | 18,8 % | 26,5 | 0,4 % | 56,4 % | 29,6 % | – |
| `ppo_ent`, semilla 100 | 13,2 % | 30,9 | 13,6 % | 75,0 % | 32,2 % | 61 / 20 |
| `ppo_ent`, semilla 101 | 17,0 % | 31,2 | 12,4 % | 71,8 % | 38,4 % | 78 / 18 |
| `ppo_ent`, semilla 102 | 11,6 % | 29,9 | 12,0 % | 73,2 % | 28,2 % | 54 / 21 |
| `ppo_ent`, semilla 103 | 19,0 % | 32,1 | 12,2 % | 74,4 % | 39,8 % | 90 / 20 |
| `ppo_ent`, semilla 104 | 16,2 % | 32,1 | 12,8 % | 78,8 % | 36,6 % | 74 / 18 |
| **`ppo_ent`, media** | **15,4 %** | **31,2** | **12,6 %** | **74,6 %** | **35,0 %** | – |

Ninguna política acaba en timeout. Diferencias de la media, con IC 95 % por bootstrap sobre mapas y semillas:

| Frente a | Éxito (puntos) | Fila máxima media |
|---|---:|---:|
| Heurística, `depth=2` | 10,4 (de 6,8 a 14,0) | 9,5 (de 7,9 a 11,0) |
| Heurística, `depth=4` | −3,4 (de −7,9 a 1,1) | 4,7 (de 2,9 a 6,4) |

Por separado, las cinco semillas superan a `depth=2` (McNemar exacto, p < 0,001 en todas). Frente a `depth=4`, la 100 y la 102 son peores (p = 0,018 y 0,002) y las otras tres no se distinguen.

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito oficial en torno al 3 %, entre el 0 y el 10 % | 12,3 % | No: sale mejor |
| En 500 mapas, en torno al 3 %, entre el 0 y el 10 % | 15,4 % | No: sale mejor |
| No se distingue de `depth=2` | 10,4 puntos por encima | No |
| Por debajo de `depth=4` | 3,4 puntos menos, pero el intervalo incluye el 0 | No se puede afirmar |
| Fila máxima media entre 17 y 25 | 31,2 | No: sale mejor |
| Despegue antes de los 300k en al menos cuatro semillas | En las cinco, ya en la primera evaluación (25k) | Sí |
| Muertes por la cámara entre el 5 y el 30 % en cada semilla | Entre el 12,0 y el 13,6 % | Sí |
| Timeouts por debajo del 1 % | 0,0 % | Sí |
| Menos de 5 puntos y de 5 filas de diferencia con `ppo` | Faltan las ejecuciones de Alberto | Pendiente |

**Diagnóstico** (exploratorio, sin hipótesis previa). Los cinco modelos de v3 jugando en v2, sin entrenar en v2, en los 200 mapas de ajuste (20.000–20.199):

| Entrenado en | Éxito en v2 | Fila máxima media | Timeout |
|---|---:|---:|---:|
| v3, 2M pasos (semillas 100–104) | **15,8 %** | 31,5 | 10,7 % |
| v1 y después v2, 2M pasos (semillas 0–2) | 7,3 % | 27,8 | 20,8 % |
| v2, 2M pasos (semillas 0–2) | 1,3 % | 20,5 | 28,5 % |
| Heurística, `depth=2` / `depth=4` | 3,5 / 16,5 % | 20,3 / 24,9 | 0,0 / 0,0 % |

**Interpretación.**
- **Añadir la cámara hace que PPO aprenda.** v3 es v2 más una dificultad, y aun así pasa del 0,0 al 12,3 %. No es solo por tener 2M pasos: en v3 ya ganaba alrededor del 10 % al llegar a 1M, cuando en v2 seguía en el 0,0 %.
- **El fallo de v2 no estaba en el tráfico.** Los modelos de v3 ganan en v2 el 15,8 %, así que v2 se puede jugar con esta observación y esta red. Lo que falla es entrenar en v2, donde quedarse dando vueltas sale gratis. Es la explicación que mejor encaja, aunque la cámara también cambia otras cosas (los episodios son más cortos) y no lo he separado.
- **Supera al listón oficial y empata en éxito con `depth=4`,** que mira más lejos. Llega más lejos que las dos: la fila 20 en tres de cada cuatro partidas. Donde pierde frente a `depth=4` es en rematar.
- **El éxito de una sola evaluación es muy ruidoso aquí:** con 50 mapas, los modelos finales van del 4,0 al 22,0 %, y en 500, del 11,6 al 19,0 %. Hay que dar las dos cifras.

**Decisión** (con la regla fijada antes). El intervalo frente a `depth=2` queda entero por encima de 0: **PPO supera al listón oficial en v3.** Frente a `depth=4` lo incluye: no se distinguen en éxito. No se repite ninguna semilla ni se abre otra ronda de ajustes. v2 sigue cerrado en el 0,0 %: entrenar en v3 para jugar en v2 no es el protocolo.

**Para el informe (#14).** La dificultad no crece con cada versión: 47,6 % en v1, 0,0 % en v2 y 12,3 % en v3, siempre con `ppo_ent`. El coste del *speedup* no se puede leer restando v1 y v2, porque en v2 lo que se mide es que el entrenamiento se atasca. Ojo también con los pasos: 1M en v1 y v2, y 2M en v3.

**Pendiente.**
- Comparar con `ppo` cuando estén las ejecuciones de Alberto.
- **Optuna (Alberto).** Le avisé en #12 de que en v3 podía no haber señal a los 500k pasos, y lo corrijo allí mismo. Con `ppo_ent` sí la hay: entre los 400k y los 600k, las cinco semillas ganan de media un 6,1 %. Es poca y con 50 mapas tiene mucho ruido, y con `ppo` no está medido.
- Trabajo futuro: probar en v2 un pequeño coste por paso, que ataca la misma causa sin cámara.

---

## 2026-12-31 · Hipótesis: `ppo_ent` en v0, tres semillas (#12, Xabi)

**Objetivo.** Tener v0–v3 medidos con la misma configuración. Hasta ahora v0 solo está con `ppo`, y v1, v2 y v3 van con `ppo_ent`, así que la fila de v0 no se podía comparar con las demás. El 30 de diciembre decidimos no repetir v0 y usar v1 de puente. Lo cambiamos: es una ejecución corta y quita esa salvedad de la tabla del informe.

**Hipótesis (escrita antes de lanzar).** `ppo_ent.yaml` sin cambios (`ent_coef` de 0,1 a 0,01 en los primeros 500k pasos), semillas 100–102, 1M pasos, evaluación cada 25k en los mapas 10.000–10.049:
- **Éxito final** (media de las 3 últimas evaluaciones): en torno al 59 %, entre el 50 y el 70 %. Con `ppo` es el 59,3 %.
- **En 500 mapas** (30.000–30.499): en torno al 66 %, entre el 60 y el 72 %. Por encima de `depth=2` (55,0 %) y a menos de 5 puntos de `ppo` (67,3 %), sin que se distingan.
- **Fila máxima media en 500 mapas:** entre 39 y 43 (`ppo`: 41,1; `depth=2`: 37,6).
- **Despegue** (fila máxima media de 5 o más, sin volver a bajar): antes de los 250k pasos en las tres. Con `ppo` fue a los 100k, 250k y 125k.
- **A mitad de camino irá por detrás:** entre 225k y 400k pasos, menos éxito que `ppo` (33 % de media), porque la entropía alta retrasa el afinado. Al final se igualan.
- **Timeouts** por debajo del 10 % al final.
- **Por qué:** `ppo_ent` arregla el atasco de quedarse quieto, y en v0 las tres semillas de `ppo` ya salían solas. Hay poco que ganar. Desde los 500k pasos las dos configuraciones son idénticas.
- **Tiempo:** entre 25 y 40 min, con las tres a la vez.

**Qué la desmentiría.** Una diferencia de 5 puntos o más con `ppo` en los 500 mapas, en cualquier sentido, con el intervalo entero a un lado del 0. O que alguna semilla no despegue.

**Qué haremos según el resultado** (decidido antes de verlo):
- La fila de v0 en la tabla por versión pasa a ser la de `ppo_ent`, **salga mejor o peor que con `ppo`**. La de `ppo` se queda al lado, como referencia.
- Se dirá que gana o pierde frente a `ppo` o a `depth=2` solo si el IC 95 % de la diferencia en 500 mapas queda entero a un lado del 0. Si lo incluye, no se distinguen.
- No se repite ninguna semilla ni se ajusta nada más para #12.

**Qué se hizo.**
- Las tres semillas a la vez, con el commit `60096a1`, sin cambios locales y una sola vez cada una. Tardaron unos 30 min.
- La hipótesis se guardó en un archivo aparte antes de lanzar (17:37:16; el primer entrenamiento arrancó a las 17:37:23) y se ha pasado aquí sin cambios al terminar. Editar este diario durante el entrenamiento habría marcado las ejecuciones como `-dirty`.
- `make eval` sobre los tres modelos finales.
- Los modelos de `ppo_ent` y `ppo` y las dos heurísticas, en los 500 mapas (30.000–30.499) con la política determinista. `ppo` y `depth=2` dan lo mismo que el 30 de diciembre.

**Resultado oficial** (50 mapas, 10.000–10.049). **66,2 % de éxito final**, IC 95 % por bootstrap sobre semillas: 63,3–68,7 % (con la t de Student, 59,5–72,9 %). `ppo` logra un 59,3 % y `depth=2`, un 54,0 %.

| Semilla | Éxito final (3 últimas evaluaciones) | Fila máxima media | Timeout | Despegue | Primera evaluación con ≥ 50 % | Éxito del modelo final |
|---|---:|---:|---:|---:|---:|---:|
| 100 | 63,3 % | 40,5 | 2,0 % | 50k | 175k | 72,0 % |
| 101 | 68,7 % | 40,5 | 4,0 % | 100k | 275k | 72,0 % |
| 102 | 66,7 % | 40,4 | 5,3 % | 75k | 275k | 66,0 % |
| **Media** | **66,2 %** | **40,5** | **3,8 %** | – | – | **70,0 %** |

**Resultado en los 500 mapas** (modelos finales):

| Política | Éxito | Fila máxima media | Timeout | Éxito más lento | Solo acierta PPO / solo `depth=2` |
|---|---:|---:|---:|---:|---:|
| Heurística, `depth=2` | 55,0 % | 37,6 | 0,0 % | 186 pasos | – |
| Heurística, `depth=4` | 55,4 % | 37,7 | 0,0 % | 186 pasos | – |
| `ppo`, media de 100–102 | 67,3 % | 41,1 | 2,2 % | 292 pasos | – |
| `ppo_ent`, semilla 100 | 64,2 % | 40,0 | 2,2 % | 243 pasos | 141 / 95 |
| `ppo_ent`, semilla 101 | 76,0 % | 44,0 | 1,6 % | 288 pasos | 172 / 67 |
| `ppo_ent`, semilla 102 | 70,6 % | 42,4 | 2,2 % | 290 pasos | 154 / 76 |
| **`ppo_ent`, media** | **70,3 %** | **42,1** | **2,0 %** | – | – |

Diferencias de `ppo_ent`, con IC 95 % por bootstrap sobre mapas y semillas:

| Frente a | Éxito (puntos) | Fila máxima media |
|---|---:|---:|
| `ppo` | 3,0 (de −4,1 a 9,6) | 1,0 (de −1,3 a 3,2) |
| Heurística, `depth=2` | 15,3 (de 7,6 a 22,9) | 4,5 (de 1,9 a 7,0) |
| Heurística, `depth=4` | 14,9 (de 7,2 a 22,5) | 4,4 (de 1,8 a 6,9) |

Por separado, las tres semillas superan a `depth=2` (McNemar exacto, p = 0,003 en la 100 y p < 0,001 en las otras dos).

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito oficial en torno al 59 %, entre el 50 y el 70 % | 66,2 % | Dentro del rango, por encima del valor central |
| En 500 mapas, en torno al 66 %, entre el 60 y el 72 % | 70,3 % | Dentro del rango, por encima del valor central |
| Por encima de `depth=2` | 15,3 puntos más | Sí |
| A menos de 5 puntos de `ppo`, sin distinguirse | 3,0 puntos más, y el intervalo incluye el 0 | Sí |
| Fila máxima media entre 39 y 43 | 42,1 | Sí |
| Despegue antes de los 250k en las tres | 50k, 100k y 75k | Sí |
| Entre 225k y 400k, menos éxito que `ppo` | 50,1 % frente a 33,2 % | No: va por delante |
| Timeouts por debajo del 10 % al final | 3,8 % | Sí |
| Entre 25 y 40 min | 30 min | Sí |

**Interpretación.**
- **En v0, `ppo_ent` y `ppo` no se distinguen al final.** La cifra oficial sale 6,9 puntos mejor, pero en 500 mapas la diferencia baja a 3,0 y puede ser azar.
- **Me equivoqué con el camino.** Creía que la entropía alta retrasaría el aprendizaje, y en estas semillas va por delante desde el principio: 15,9 % de éxito frente a 2,6 % en los primeros 200k pasos. Explorar más ayuda a salir antes de quedarse quieto también donde `ppo` ya salía solo. Son tres semillas por configuración: es una lectura de las curvas, no un contraste.
- **Aquí las semillas sí se diferencian:** del 64,2 al 76,0 % en 500 mapas, cuando las de `ppo` iban del 67,2 al 67,4 %. Por eso el intervalo es ancho.

**Decisión** (con la regla fijada antes). La fila de v0 en la tabla por versión pasa a ser la de `ppo_ent`, y la de `ppo` se queda como referencia. No se repite ninguna semilla.

**Para el informe (#14).** Ya hay una serie con la misma configuración. Éxito final con `ppo_ent`:

| Versión | Pasos | Semillas 100–102 | Semillas 100–104 |
|---|---:|---:|---:|
| v0 | 1M | 66,2 % | – |
| v1 | 1M | 45,8 % | 47,6 % |
| v2 | 1M | 0,0 % | – |
| v3 | 2M | 13,8 % | 12,3 % |

Sustituye a la decisión del 30 de diciembre de no repetir v0, y v0 y v1 ya se pueden comparar entre sí. Siguen en pie los avisos sobre v2 (lo que se mide es que el entrenamiento se atasca) y sobre los 2M pasos de v3.

**Pendiente.** Sigue faltando `ppo` en v3 (Alberto).

---

## 2027-01-01 · Hipótesis: recompensa escasa frente a progreso en v1 (#13, Xabi)

**Objetivo.** Medir cuánto depende PPO de la recompensa de progreso (+0,1 por fila nueva). Se compara v1 con `v1_sparse`, que solo paga +1 al llegar a la meta y −1 al morir. Todo lo demás es idéntico (lo comprueba `tests/env/test_rewards.py`).

**Por qué con dos configuraciones.** #13 pedía solo `ppo`. Pero con `ppo` el brazo de progreso ya está casi en el 0 %, así que apenas hay margen para que la escasa salga peor. Se añade `ppo_ent`, que aprende v1 de forma fiable. `ppo` se mantiene porque es el diseño original.

| Éxito final en v1, semillas 100–104 | Progreso (`v1`) | Escasa (`v1_sparse`) |
|---|---:|---:|
| `ppo_ent` (comparación **principal**) | 47,6 % | por lanzar |
| `ppo` (comparación secundaria) | 8,3 % | por lanzar |

Cuál es la principal se fija ahora, para no elegir después la que quede mejor. Siempre se compara dentro de la misma configuración: así solo cambia la recompensa.

**Referencia, medida antes de lanzar.** Los brazos de progreso son los de #12 y no se repiten. En los 500 mapas (30.000–30.499) dan lo mismo que entonces:

| Brazo de progreso | Éxito final | IQM | Éxito en 500 mapas | Fila máxima media (500) | Timeout (500) | AUC | Semillas que llegan al 50 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ppo_ent` | 47,6 % | 48,7 % | 49,8 % | 36,3 | 5,8 % | 22,0 % | 4 de 5 (750k–975k) |
| `ppo` | 8,3 % | 0,0 % | 8,2 % | 14,8 | 39,2 % | 3,6 % | 1 de 5 (950k) |

La AUC es la media de la tasa de éxito en las 40 evaluaciones de `eval.csv`. «Llegar al 50 %» es la primera evaluación con un 50 % de éxito o más.

**Qué se va a lanzar.** `v1_sparse` con `ppo_ent.yaml` y con `ppo.yaml`, sin cambios, semillas 100–104, 1M pasos y evaluación cada 25k en los mapas 10.000–10.049. Son diez ejecuciones, hasta tres a la vez y con un hilo de torch: entre 2,5 y 3 h. Primero las cinco de `ppo_ent`, por si hubiera que parar a mitad. Resultados en `runs/v1_sparse/<algo>/seed_<n>/`.

`train.py --algo <ppo_ent|ppo> --level v1_sparse --seed N --no-subproc`

`ppo` en v1 se entrenó con subprocesos y aquí no. No influye: en 4.096 pasos de v1 con la semilla 0, los pesos salen idénticos de las dos formas.

**Hipótesis (escrita antes de lanzar).**
- **Éxito con recompensa escasa:** en torno al 0 % en las dos configuraciones, y por debajo del 5 % en cada una de las diez semillas, tanto en la cifra oficial como en los 500 mapas. La meta está a 50 filas y nada premia acercarse, así que PPO casi nunca llegará a ver el +1. Lo único que verá es el −1.
- **Qué aprenderá:** a no morir. Más del 80 % de timeouts y una fila máxima media por debajo de 5 en los 500 mapas, con las dos configuraciones.
- **Comparación principal (`ppo_ent`):** la de progreso gana por unos 50 puntos en los 500 mapas, entre 40 y 56, con el intervalo entero por encima de 0. También por más de 30 filas.
- **Comparación secundaria (`ppo`):** unos 8 puntos de diferencia en éxito, con un intervalo que toca el 0, porque casi todo lo aporta la semilla 103. En fila máxima sí se distinguirán, por unas 10 filas.
- **Explorar más no sustituye a la recompensa de progreso:** con la escasa, `ppo_ent` y `ppo` se quedan a menos de 5 puntos de éxito.
- **Velocidad:** ninguna semilla con recompensa escasa llega al 50 % en 1M pasos, y su AUC queda por debajo del 1 %.

**Qué la desmentiría.** Que alguna semilla con recompensa escasa pase del 10 % en los 500 mapas, o que el intervalo de la comparación principal incluya el 0.

**Cómo se decide** (fijado antes de ver los resultados).
- La cifra del informe es la oficial (media de las 3 últimas evaluaciones), con IC 95 % por bootstrap e IQM (`analysis/stats.py`). Se enseñan las cinco semillas de cada brazo.
- Para decidir se usa la diferencia de éxito «progreso − escasa» en los 500 mapas, con IC 95 % por bootstrap sobre mapas y semillas. Los mapas se sortean iguales para los dos brazos, y las semillas, por separado en cada uno. Lo mismo con la fila máxima.
- **Intervalo entero por encima de 0:** la recompensa de progreso ayuda. **Si incluye el 0:** no se distinguen. **Entero por debajo:** perjudica.
- Nunca se compara por retorno: con éxito, un episodio vale 6 con la de progreso y 1 con la escasa.
- Si la escasa se queda en el 0 %, se dirá «no aprende en 1M pasos», no que no pueda aprender.
- No se repite ninguna semilla, no se cambia la configuración después y no se alargan los pasos para #13.

**Qué se hizo.**
- Las diez ejecuciones, tres a la vez y una sola vez cada una, con el commit `402ecba` y sin cambios locales. Empezaron el 1 de enero a las 22:03 y acabaron el 2 a las 00:13: 2 h y 10 min.
- `make eval` sobre los diez modelos finales.
- Los diez modelos en los 500 mapas (30.000–30.499) con la política determinista. Los brazos de progreso no se han vuelto a medir: se usan, mapa a mapa, los resultados de la tabla de referencia.
- `make test`: 224 tests, todos bien.

**Resultado oficial** (50 mapas, 10.000–10.049). **0,0 % de éxito final con recompensa escasa, en las diez ejecuciones.** Ninguna gana una sola partida en sus 40 evaluaciones. Con las cinco semillas de cada brazo en 0, el IC por bootstrap no dice nada (0,0–0,0 %).

| Brazo | Éxito final | IC 95 % | IQM | AUC | Semillas que llegan al 50 % |
|---|---:|---:|---:|---:|---:|
| `ppo_ent`, progreso | 47,6 % | 43,5–50,5 % | 48,7 % | 22,0 % | 4 de 5 |
| `ppo_ent`, escasa | **0,0 %** | – | 0,0 % | 0,0 % | 0 de 5 |
| `ppo`, progreso | 8,3 % | 0,0–24,8 % | 0,0 % | 3,6 % | 1 de 5 |
| `ppo`, escasa | **0,0 %** | – | 0,0 % | 0,0 % | 0 de 5 |

Por semilla, éxito final con progreso y con escasa. Las dos últimas columnas son las 3 últimas evaluaciones con la escasa:

| Configuración | Semilla | Progreso | Escasa | Fila máxima media (escasa) | Timeout (escasa) |
|---|---|---:|---:|---:|---:|
| `ppo_ent` | 100 | 40,0 % | 0,0 % | 0,5 | 98,0 % |
| `ppo_ent` | 101 | 49,3 % | 0,0 % | 0,3 | 99,3 % |
| `ppo_ent` | 102 | 48,0 % | 0,0 % | 0,9 | 97,3 % |
| `ppo_ent` | 103 | 48,7 % | 0,0 % | 0,4 | 98,7 % |
| `ppo_ent` | 104 | 52,0 % | 0,0 % | 0,6 | 98,0 % |
| `ppo` | 100 | 0,0 % | 0,0 % | 0,2 | 100,0 % |
| `ppo` | 101 | 0,0 % | 0,0 % | 0,4 | 99,3 % |
| `ppo` | 102 | 0,0 % | 0,0 % | 0,0 | 100,0 % |
| `ppo` | 103 | 41,3 % | 0,0 % | 0,4 | 98,7 % |
| `ppo` | 104 | 0,0 % | 0,0 % | 0,0 | 100,0 % |

**Resultado en los 500 mapas** (modelos finales, media de las cinco semillas):

| Brazo | Éxito | Fila máxima media | Fila más alta | Timeout |
|---|---:|---:|---:|---:|
| `ppo_ent`, progreso | 49,8 % | 36,3 | 50 | 5,8 % |
| `ppo_ent`, escasa | 0,0 % | 0,5 | 6 | 98,8 % |
| `ppo`, progreso | 8,2 % | 14,8 | 50 | 39,2 % |
| `ppo`, escasa | 0,0 % | 0,2 | 3 | 99,7 % |

Con la escasa no se gana ninguna de las 5.000 partidas.

Diferencias «progreso − escasa», con IC 95 % por bootstrap sobre mapas y semillas:

| Comparación | Éxito (puntos) | Fila máxima media | Según la regla |
|---|---:|---:|---|
| `ppo_ent` (**principal**) | 49,8 (de 44,3 a 54,8) | 35,8 (de 34,0 a 37,4) | La de progreso ayuda |
| `ppo` (secundaria) | 8,2 (de 0,0 a 24,8) | 14,6 (de 8,6 a 24,0) | En éxito no se distinguen; en fila máxima, la de progreso ayuda |

Con la escasa, `ppo_ent` y `ppo` empatan a 0 en éxito. En fila máxima se llevan 0,4 (de 0,1 a 0,6): ninguna de las dos avanza.

Frente a la hipótesis:

| Predicción | Resultado | ¿Se cumple? |
|---|---|---|
| Éxito con la escasa en torno al 0 %, por debajo del 5 % en las diez semillas | 0,0 % en las diez, en los 50 y en los 500 mapas | Sí |
| Más del 80 % de timeouts en los 500 mapas | 98,8 % (`ppo_ent`) y 99,7 % (`ppo`) | Sí |
| Fila máxima media por debajo de 5 en los 500 mapas | 0,5 y 0,2 | Sí |
| `ppo_ent`: la de progreso gana por unos 50 puntos, entre 40 y 56, con el intervalo por encima de 0 | 49,8 (de 44,3 a 54,8) | Sí |
| `ppo_ent`: más de 30 filas de diferencia | 35,8 | Sí |
| `ppo`: unos 8 puntos, con un intervalo que toca el 0 | 8,2 (de 0,0 a 24,8) | Sí |
| `ppo`: se distinguen por unas 10 filas | Se distinguen, por 14,6 | A medias: me quedé corto |
| Con la escasa, `ppo_ent` y `ppo` a menos de 5 puntos | 0,0 | Sí |
| Ninguna semilla llega al 50 % y la AUC queda por debajo del 1 % | Ninguna, y 0,0 % | Sí |
| Entre 2,5 y 3 h | 2 h y 10 min | No: tardó menos |

**Interpretación.**
- **Sin la recompensa de progreso, PPO no aprende a cruzar en 1M pasos.** Con `ppo_ent` se pasa de ganar la mitad de las partidas a no ganar ninguna, y solo cambia la recompensa.
- **Aprende a no morir, no a avanzar.** Al principio del entrenamiento los episodios duran unos 50 pasos y el retorno medio ronda −0,95: casi siempre muere. Al final duran entre 280 y 300 y el retorno queda entre −0,12 y 0. Quedarse cerca de la salida vale 0 y cruzar mal vale −1.
- **No hay señales de que llegara a ver el +1.** El retorno medio de entrenamiento no pasa de 0 en ninguna ejecución. Es compatible con no haber llegado nunca a la meta, pero no lo demuestra: las llegadas durante el entrenamiento no se registran aparte.
- **Explorar más no lo arregla.** `ppo_ent` saca a v1 del atasco cuando hay recompensa de progreso. Sin ella se queda igual de quieto que `ppo`.
- **Con `ppo` el éxito no permite concluir nada**, como se preveía: cuatro de sus cinco semillas ya estaban casi en 0 con la de progreso, así que no podían empeorar. Por eso la comparación principal es la de `ppo_ent`.

**Límites.**
- Vale para v1, 1M pasos y estas dos configuraciones. Con más pasos u otro algoritmo podría aprender: aquí no se ha probado.
- Un 0 de 500 no es un 0 exacto: para cada modelo, el IC 95 % exacto sobre mapas llega hasta el 0,7 %.

**Decisión** (con la regla fijada antes). Se mantiene la recompensa de progreso. En el informe, la cifra de la ablación es la de `ppo_ent` (47,6 frente a 0,0 %), con la de `ppo` (8,3 frente a 0,0 %) al lado. No se repite ninguna semilla ni se alargan los pasos.

**Pendiente.** Contar al equipo que la ablación lleva también `ppo_ent`.
