# Tareas de Xabi · Road Crossing RL

Hoja de trabajo personal. Fuente: [`docs/diseno_proyecto.html`](diseno_proyecto.html) (versión del 2 dic 2026), secciones 4, 5, 9 y 10.
**Rol:** entorno + diseño del MDP. **Línea de RL:** PPO por versión (v0–v3) y ablación de la recompensa.

Estado a 2 ene 2027:

- ✅ **Fase 0 terminada** (port a Python + paridad bit a bit; ver DIARIO.md 2026-12-02). Ya no hace falta el `MockSim`: `sim/` existe.
- ✅ `configs/levels/v0–v3.yaml` ya existen (con `episode` y `reward`).
- ✅ La infraestructura de Alberto (`train.py`, `run_matrix.py`, `tune_optuna.py`) está hecha y **espera a `envs/road_crossing.py`**.
- ✅ **#5 hecho**: `envs/obs.py` fusionado en `main` (PR #16).
- ✅ **#6 hecho**: `envs/rewards.py` + `v1_sparse.yaml` fusionados en `main` (PR [#17](https://github.com/klorenzoe/road-crossing-rl/pull/17)).
- ✅ **#7 hecho**: `envs/road_crossing.py` (`RoadCrossingEnv`) fusionado en `main` (PR [#18](https://github.com/klorenzoe/road-crossing-rl/pull/18)). `check_env` (SB3 y Gymnasium) pasa en v0–v3 y `train.py --algo ppo --level v0 --steps 50000` termina sin error (1 min, ~860 pasos/s). MaskablePPO también arranca.
- ✅ **#19 hecho**: `.\make.ps1 check-env` (`tools/check_envs.py`) pasa `check_env` de SB3 y Gymnasium en todos los YAML de `configs/levels/` (5 niveles, ~3 s) fusionado en `main` (PR [#20](https://github.com/klorenzoe/road-crossing-rl/pull/20)).
- ✅ **#8 hecho**: fusionado en `main` (PR [#22](https://github.com/klorenzoe/road-crossing-rl/pull/22)). `tests/env/test_road_crossing.py`, 52 tests del entorno completo (check_env, C1, semillas, recompensa vía `step`, fin de episodio, máscara). `make test`: 155 en verde (19 s). Obs y recompensa a nivel de función ya estaban en `test_obs.py`/`test_rewards.py`. Entrada en `DIARIO.md` (21 dic).
- ✅ **#9 hecho**: fusionado en `main` (PR [#23](https://github.com/klorenzoe/road-crossing-rl/pull/23)). PPO 50k en v0 con 8 Subproc: termina y la carpeta C4 está completa (`obs_version` correcto, `eval.csv` C5). **795 pasos/s** de punta a punta; el desglose con `tools/bench_train.py` está en `DIARIO.md` (21 dic): entorno ~4.200 pasos/s por proceso (`build_obs` 140 µs por paso), Subproc ×1,25, PPO update ~50 % y evaluación 42 % del tiempo, y 1 hilo de torch da +24 %. Con 50k pasos, 0 % de éxito y fila máxima 1,7–2,1: aprende a quedarse quieto. MaskablePPO (máscara OK) y DQN arrancan. Aviso de I2 al equipo publicado en [#9](https://github.com/klorenzoe/road-crossing-rl/issues/9#issuecomment-7913664694): las líneas de Alberto, Mauro y Katherine ya pueden arrancar.
- ✅ **#10 hecho**: fusionado en `main` (PR [#26](https://github.com/klorenzoe/road-crossing-rl/pull/26)): `RandomPolicy` y `HeuristicPolicy` con la interfaz `predict` de SB3, evaluables con `evaluate_model`. `HeuristicPolicy(depth=2)` es el listón oficial y `depth=4` una referencia extra. En los mapas de ajuste (20.000–20.049), éxito en v0/v1/v2/v3: 66/48/4/4 % con `depth=2` y 68/50/14/14 % con `depth=4`. Entrada en `DIARIO.md` (28 dic).
- ✅ **#11 hecho**: fusionado en `main` (PR [#28](https://github.com/klorenzoe/road-crossing-rl/pull/28)): `tools/eval_baselines.py` mide las baselines en los mapas 10.000–10.049. Éxito en v0/v1/v2/v3: 54/40/4/4 % con `depth=2` (el listón) y 54/42/26/26 % con `depth=4`; la aleatoria, 0 %. `max_steps` se queda en 300 (éxito más lento: 140 pasos, sin timeouts). Resultados en `runs/<nivel>/<política>/seed_0/eval_final.json` (ruta acordada con Mauro; `runs/` no va a git). Entrada en `DIARIO.md` (30 dic).
- 🔄 **#12, a falta de `ppo` en v3** (lo mío, fusionado en `main` en el PR [#32](https://github.com/klorenzoe/road-crossing-rl/pull/32)): v0 hecho con las semillas 100–102: **59,3 % de éxito final** (IC 95 %: 54,7–66,0 %). En 500 mapas nuevos, PPO supera a la heurística: 67,3 % frente a 55,0 %. v1 medido con las semillas 100–104: **8,3 % de éxito final** (cuatro semillas en el 0 % y la 103 en el 41,3 %), 45,0 puntos por debajo de la heurística en 500 mapas. Con la regla fijada, no se pasa a v2 todavía. `ent_coef` 0,03 y 0,1 probado en v1 con las semillas 0–1: las cuatro salen del atasco, pero se quedan entre el 18,5 y el 23,0 % de éxito, por debajo del 25 % fijado, así que se descarta. `ent_coef` decreciente (de 0,1 a 0,01) funciona: las cinco semillas de ajuste (0–4) logran entre el 46,5 y el 53,5 % de éxito en 200 mapas (media: 49,9 %; heurística: 51,5 %). v1 medido con esa configuración (`ppo_ent`) y las semillas 100–104: **47,6 % de éxito final** (IC 95 %: 43,5–50,5 %). En 500 mapas empata con la heurística: 49,8 % frente a 53,2 % (diferencia de −3,4 puntos; IC 95 %: de −10,3 a 3,2). Con la regla fijada, se pasa a v2 con `ppo_ent`. v0 repetido con `ppo_ent` y las semillas 100–102, para tener v0–v3 con la misma configuración: **66,2 % de éxito final** (IC 95 %: 63,3–68,7 %). En 500 mapas no se distingue de `ppo` (70,3 frente a 67,3 %) y supera a `depth=2` (55,0 %). v2 medido con `ppo_ent` y las semillas 100–102: **0,0 % de éxito final** en las tres. En 500 mapas, 0,1 % frente al 5,0 % de `depth=2` (−4,9 puntos; IC 95 %: de −7,0 a −3,1) y al 19,0 % de `depth=4`. Los modelos entrenados en v1 llegan más lejos en v2 (fila 19,0) que los entrenados en v2 (fila 15,1). Con la regla fijada, no se pasa a v3 todavía. v2 con 2M pasos desde cero, probado con las semillas 0–2: entre el 0,0 y el 3,0 % de éxito en 200 mapas de ajuste (media: 1,3 %; `depth=2`: 3,5 %), por debajo del 10 % fijado, así que se descarta. v2 partiendo del modelo de v1 (`ppo_ent_ft`; *curriculum* manual aceptado por el equipo, [#31](https://github.com/klorenzoe/road-crossing-rl/issues/31)), probado con las semillas 0–2: 2,0, 8,5 y 11,5 % de éxito en 200 mapas de ajuste (media: 7,3 %). Mejora claramente los 2M desde cero, pero solo una semilla llega al 10 % fijado, así que se descarta y **v2 se cierra en el 0,0 %**. v3 medido con `ppo_ent` y las semillas 100–104: **12,3 % de éxito final** (IC 95 %: 9,3–14,4 %; `depth=2`: 4,0 %). En 500 mapas supera a `depth=2` (15,4 frente a 5,0 %; diferencia de 10,4 puntos, IC 95 %: de 6,8 a 14,0) y no se distingue de `depth=4` (18,8 %). Los modelos de v3 ganan el 15,8 % jugando en v2, así que el 0,0 % de v2 viene de entrenar sin nada que castigue quedarse dando vueltas. Falta comparar con `ppo` en v3, que lanzaría Alberto (propuesto en #12, sin respuesta todavía). Hay que avisar a Alberto de los cambios en `train.py` (`--ent-final`, `--ent-decay-steps` y `--init-from`). Entradas en `DIARIO.md` (30 y 31 dic; el resultado de v2 va en la entrada de su hipótesis). Listón en v0: 54 % (IC 95 %: 40,4–67,0 %); en v1: 40 % (27,6–53,8 %). En v2 y v3, comparar también con `depth=4` (26 %), porque el 4 % del listón es poco exigente.
  - **Por acordar con Mauro:** `make stats` y las gráficas de barras usan el modelo final (`eval_final.json`), no la métrica oficial (media de las 3 últimas evaluaciones). En v0 dan 68,0 % en vez de 59,3 %, y en v1, 5,6 % en vez de 8,3 %.
- 🔄 **#13 medido, a falta del PR** (rama `feature/ablacion-recompensa`): la ablación se hace con `ppo_ent` (comparación principal) y con `ppo` (la del diseño original), semillas 100–104. Con recompensa escasa, **0,0 % de éxito final en las diez ejecuciones**, frente al 47,6 % (`ppo_ent`) y al 8,3 % (`ppo`) con la de progreso. En 500 mapas, `ppo_ent` pierde 49,8 puntos sin la recompensa de progreso (IC 95 %: de 44,3 a 54,8) y 35,8 filas. Con `ppo` la diferencia de éxito no se distingue de 0 (8,2 puntos; de 0,0 a 24,8), porque su brazo de progreso ya estaba casi en 0. Sin la de progreso, PPO aprende a quedarse quieto (98,8 y 99,7 % de timeouts). Hipótesis y resultado en `DIARIO.md` (1 ene). Falta contar al equipo que la ablación lleva también `ppo_ent`.

---

## Issues

Todos asignados a `xabierabadperez` en [klorenzoe/road-crossing-rl](https://github.com/klorenzoe/road-crossing-rl/issues?q=is%3Aissue+assignee%3Axabierabadperez).

### Milestone «I2 · entorno v0 + smoke test» (urgente)

| # | Tarea | Etiqueta | Horas | Depende de | Estado |
|---|---|---|---|---|---|
| [#5](https://github.com/klorenzoe/road-crossing-rl/issues/5) | `envs/obs.py`: rejilla 7×17×3 + 4 extras, `OBS_VERSION` | entorno | ~4 | — | ✅ PR #16 (merge) |
| [#6](https://github.com/klorenzoe/road-crossing-rl/issues/6) | `envs/rewards.py`: progreso configurable + variante escasa | entorno | ~2 | — | ✅ PR [#17](https://github.com/klorenzoe/road-crossing-rl/pull/17) (merge) |
| [#7](https://github.com/klorenzoe/road-crossing-rl/issues/7) | `envs/road_crossing.py`: `RoadCrossingEnv` + `action_masks()` + registro | entorno | ~4 | #5, #6 | ✅ PR [#18](https://github.com/klorenzoe/road-crossing-rl/pull/18) (merge) |
| [#19](https://github.com/klorenzoe/road-crossing-rl/issues/19) | `make check-env`: `check_env` (SB3 + Gymnasium) en todos los niveles con un comando | entorno | ~1 | #7 | ✅ PR [#20](https://github.com/klorenzoe/road-crossing-rl/pull/20) (merge) |
| [#8](https://github.com/klorenzoe/road-crossing-rl/issues/8) | `tests/env`: `check_env`, obs, recompensa, máscara, determinismo | entorno | ~3 | #7 (reutiliza #19) | ✅ PR [#22](https://github.com/klorenzoe/road-crossing-rl/pull/22) (merge) |
| [#9](https://github.com/klorenzoe/road-crossing-rl/issues/9) | I2: PPO de 50k pasos en v0 con `train.py` → avisar al equipo | experimento | ~1 | #7, #8 | ✅ PR [#23](https://github.com/klorenzoe/road-crossing-rl/pull/23) (merge) |

### Milestone «Entrega 11 ene 2027»

| # | Tarea | Etiqueta | Horas | Depende de |
|---|---|---|---|---|
| [#10](https://github.com/klorenzoe/road-crossing-rl/issues/10) | `baselines/`: aleatoria y heurística (solo desde la observación) | baselines | ~4 | #5, #7 |
| [#11](https://github.com/klorenzoe/road-crossing-rl/issues/11) | Cifras de baselines en v0–v3 (50 mapas) + ajuste de `max_steps` | baselines, experimento | ~2 | #10 (+ `evaluate.py` de Mauro) |
| [#12](https://github.com/klorenzoe/road-crossing-rl/issues/12) | PPO por versión v0–v3, semillas 100–102 (v1: 100–104) | experimento | ~5 + cómputo | #9, #11 |
| [#13](https://github.com/klorenzoe/road-crossing-rl/issues/13) | Ablación: recompensa escasa vs progreso (PPO, v1, 2×5) | experimento | ~4 + cómputo | #6, #12 |
| [#14](https://github.com/klorenzoe/road-crossing-rl/issues/14) | Capítulo: diseño del MDP y coste por mecánica | informe | ~4 | #11, #12, #13 |
| [#15](https://github.com/klorenzoe/road-crossing-rl/issues/15) | Compartidas: congelación I6, entrega, ensayo y defensa | informe | — | #14 + equipo |

**Total ≈ 33 h** del reparto pendiente a 9 dic (más las ~10 h de la fase 0 ya hechas ≈ 42 h). Con #5, #6 y #7 hechos quedan **≈ 23 h**, más ~1 h de #19 (añadido el 9 dic) ≈ **24 h**.

---

## Orden recomendado

1. ~~**#5 y #6 en paralelo**~~ ✅ hechos.
2. ~~**#7**~~ ✅ → ~~**#19**~~ ✅ → ~~**#8**~~ ✅ → ~~**#9**~~ ✅. En #8, el test `check_env` es `assert check_level(nivel) == {"SB3": None, "Gymnasium": None}` (de `tools.check_envs`) parametrizado sobre `all_levels()`. Además, convertir en tests la verificación manual de #7: semilla directa, `RuntimeError`, truncado a 300 y máscara. En cuanto #9 esté hecho, avisar a Alberto, Mauro y Katherine: sus líneas arrancan ahí.
3. ~~**#10**~~ ✅ (la heurística también te sirve para comprobar que la observación tiene información suficiente).
4. ~~**#11**~~ ✅ — ajustar `max_steps` *antes* de que nadie lance ejecuciones de reporte.
5. **#12** empezando por v0; no pasar a la versión siguiente sin superar a la heurística (o documentar por qué).
6. **#13** en cuanto estén las ejecuciones de v1 con semillas 100–104.
7. **#14** y **#15** en la última semana (dejar al menos una semana para gráficas, informe y ensayo).

## Decisiones tomadas para mis tareas

- **Semillas:** PPO por versión con 100–102. En v1 se lanzan 100–104: las 100–102 van a la tabla por versión y las cinco son el brazo «progreso» de la ablación. En v3 las ejecuciones se comparten con el «PPO por defecto» de Alberto (coordinar quién las lanza).
- **Heurística:** solo usa el vector de observación (361 valores), nunca el estado crudo ni copias del simulador (`tools/action_policies.survivor_actions` hace trampa y no es una baseline).
- **Comparaciones:** siempre por tasa de éxito y fila máxima, nunca por retorno.
- **DIARIO.md:** hipótesis escrita *antes* de lanzar cada experimento (#12, #13), resultado e interpretación después.
- **Recompensa (#6):** la fila nueva se paga aunque se muera en ese paso. Llegar a la meta y morir en el mismo paso **no** es éxito. `reward.step` se aplica también en el paso terminal y el truncado por `max_steps` no se penaliza. La variante escasa es `--level v1_sparse` (copia de v1 con `progress: 0.0`; un test vigila que no diverjan).
- **Entorno (#7):**
  - **Semilla directa.** `reset(seed=s)` usa el mapa de la semilla `s` exacta, el mismo que dan el juego del navegador y `tools/`. Sin semilla, el mapa sale de `self.np_random` (domain randomization, reproducible por semilla de algoritmo).
  - **Fin de episodio.** `terminated` = muerte o `max_row ≥ target_row`. `truncated` = `max_steps` sin haber terminado (si coinciden gana `terminated`). Truncar no es éxito.
  - **`step()` sin `reset()`.** Si el episodio ya ha terminado, lanza `RuntimeError` en vez de devolver pasos fantasma.
  - **Registro.** Los IDs son `RoadCrossingV0-v0 … RoadCrossingV3-v0`: el nivel va en el nombre y `-v0` es la versión del entorno. Con `RoadCrossing-v0..v3`, como decía el issue, Gymnasium avisaba de «out of date» en cada `gym.make` de v0–v2. No se añade `TimeLimit`, porque el entorno ya trunca solo.
  - **Comprobar el entorno (#19).** `.\make.ps1 check-env` solo comprueba la API genérica con `check_env`. El contrato C1 (claves de `info`, `obs_version`, semillas, máscara) se queda en los tests de #8. Los avisos de los checkers cuentan como fallo.
  - **Tests (#8).** Semillas fijas de v0 con «siempre adelante»: 3 se atasca ante un árbol, 2 muere por coche, 10 por camión; en v3, quieto muere por cámara en el paso 52. Comprobado con mutaciones del entorno (truncado tarde, sin `RuntimeError`, máscara siempre `True`, semilla desplazada, clave extra en `info`): todas hacen fallar algún test.
  - **Caso detectado.** Hay mapas en los que «siempre adelante» se queda atascado delante de un árbol y trunca a 300 pasos (5 de 20 en v0). Es correcto, pero la heurística de #10 tiene que saber esquivar árboles.

## Contratos que mi código debe cumplir

Lo que ya espera el código de los demás (`training/common.py`, `training/evaluation.py`):

- `RoadCrossingEnv(level=...)` acepta `"v0"…"v3"`, la ruta a un YAML o un `LevelConfig`.
- `reset(seed=s)` fija el mapa con esa semilla (la evaluación usa los mapas 10.000–10.049); sin semilla, mapa aleatorio en cada episodio.
- `info` con `max_row`, `is_success`, `death_reason` (`"car"`, `"truck"`, `"camera"`), `action_mask`, `speed_multiplier`.
- `action_masks()` para MaskablePPO; atributo `obs_version = "grid-7x17x3+4-v1"` (va a `meta.json` y lo comprueba el adaptador).
- `envs/obs.py: build_obs(raw_state, cfg)` es pura y funciona solo con el JSON C2, porque Katherine la reutiliza en el adaptador.
- ✅ Todo lo anterior lo cumple `envs/road_crossing.py` (#7). Además, `import envs` registra `RoadCrossingV0-v0 … V3-v0` para `gym.make`, `render_mode="ansi"` dibuja el estado con `sim/ascii.py` y el simulador queda accesible como `env.sim` (solo para depurar o testear, nunca para la heurística).
- `envs/rewards.py` (para #7): `reward_weights(cfg)` una vez en `__init__`, y en cada `step`: `is_success(sim.max_row, events.dead, cfg)` y `compute_reward(events, success, weights)`. `info["is_success"]` debe salir de `is_success`.

## Opcional: fase 2 (solo si la fase 1 termina antes)

Sin issues por ahora. Lo que me tocaría por ser el responsable del entorno:

- Canales nuevos en `obs.py` para trenes (fase del semáforo, tiempo hasta el paso) y troncos → nueva `OBS_VERSION`.
- `configs/levels/l1.yaml … l5.yaml` a partir de `DIFFICULTY_LEVELS`.
- Ayudar con el callback de curriculum que cambia la configuración en los 8 `VecEnv` (sección 6).
