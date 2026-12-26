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
