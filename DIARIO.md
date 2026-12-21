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
