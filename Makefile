# Road Crossing RL · `make help` lista los objetivos
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
# Tectonic del .venv (paquete `tecto` de requirements.txt) o, si no, el del sistema
TECTONIC ?= $(if $(wildcard .venv/bin/tectonic),$(CURDIR)/.venv/bin/tectonic,$(shell command -v tectonic 2>/dev/null))

# Valores por defecto (se cambian así: make train ALGO=dqn LEVEL=v1 SEED=101)
ALGO   ?= ppo
LEVEL  ?= v0
SEED   ?= 0
STEPS  ?=
RUN    ?= runs/$(LEVEL)/$(ALGO)/seed_$(SEED)
ALGOS  ?= ppo
LEVELS ?= v3
SEEDS  ?= 100-104

.PHONY: help setup test parity traces bench check-env serve smoke train eval tune matrix ppo-report dqn-report dqn-sensitivity stats plots tb demo report

help:          ## Muestra esta ayuda
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

# --- Instalación ------------------------------------------------------------
setup:         ## Crea .venv, instala requirements.txt y hace una prueba rápida
	./setup.sh

# --- Fase 0: simulador y paridad --------------------------------------------
test:          ## Todos los tests (simulador + paridad + infraestructura)
	$(PYTHON) -m pytest

parity:        ## Tests de paridad JS (core.js) frente a Python (sim/)
	$(PYTHON) -m pytest tests/parity -q

traces:        ## Regenera las trazas de referencia con Node (tras cambiar core.js)
	$(PYTHON) tools/gen_parity.py

bench:         ## Velocidad del simulador (objetivo: > 5.000 pasos/s por proceso)
	$(PYTHON) tools/bench_sim.py

check-env:     ## check_env (SB3 + Gymnasium) de RoadCrossingEnv en todos los niveles
	$(PYTHON) tools/check_envs.py

serve:         ## Juego en http://127.0.0.1:8000 (repeticiones: ?replay=replays/demo_v1.json)
	cd environment_JS && python3 -m http.server 8000 --bind 127.0.0.1

# --- Fase 1: entrenamiento y evaluación ---------------------------------------
smoke:         ## Entrena PPO 50k pasos en CartPole (comprueba la infraestructura)
	$(PYTHON) train.py --algo ppo --level cartpole --seed 0 --steps 50000 --eval-every 10000 --eval-maps 10 --overwrite

train:         ## Entrena: make train ALGO=ppo LEVEL=v0 SEED=0 [STEPS=50000]
	$(PYTHON) train.py --algo $(ALGO) --level $(LEVEL) --seed $(SEED) $(if $(STEPS),--steps $(STEPS))

eval:          ## Evalúa un modelo en los 50 mapas fijos: make eval RUN=runs/v3/ppo/seed_100
	$(PYTHON) -m training.eval_run --run $(RUN)

tune:          ## Optuna para PPO en v3 (20 trials; se puede cortar y continuar)
	$(PYTHON) tune_optuna.py

matrix:        ## Matriz de ejecuciones: make matrix ALGOS="ppo ppo_tuned" LEVELS=v3 SEEDS=100-104
	$(PYTHON) run_matrix.py --algos $(ALGOS) --levels $(LEVELS) --seeds $(SEEDS) $(if $(STEPS),--steps $(STEPS))

ppo-report:    ## PPO por defecto frente a ajustado en v3, semillas 100-104 (2 × 5 ejecuciones)
	$(PYTHON) run_matrix.py --algos ppo ppo_tuned --levels v3 --seeds 100-104

dqn-report:    ## DQN en v3 con las cinco semillas reportadas
	$(PYTHON) run_matrix.py --algos dqn --levels v3 --seeds 100-104

dqn-sensitivity: ## Sensibilidad de exploration_fraction en DQN (3 × 2)
	$(PYTHON) dqn_sensitivity.py

stats:         ## Resume IQM e IC 95 % por algoritmo
	$(PYTHON) -m analysis.stats --runs runs --output analysis/summary.json

plots:         ## Regenera las seis gráficas a partir de runs/
	$(PYTHON) -m analysis.plots --runs runs --output analysis/plots

tb:            ## TensorBoard con todas las ejecuciones (http://localhost:6006)
	$(PYTHON) -m tensorboard.main --logdir runs

demo:          ## Demo en el navegador con el adaptador: make demo RUN=runs/v0/ppo/seed_100
	@test -f adapter/server.py || { echo "Falta adapter/server.py (Katherine). Mientras tanto: make serve"; exit 1; }
	@echo "Abre http://127.0.0.1:8000/?agent=ws://localhost:8765&level=$(LEVEL)&seed=42  (Ctrl+C para parar los dos)"
	@trap 'kill 0' INT TERM EXIT; \
	$(PYTHON) -m adapter.server --run $(RUN) & \
	cd environment_JS && python3 -m http.server 8000 --bind 127.0.0.1

# --- Informe ------------------------------------------------------------------
report:        ## Compila latex_report/informe.tex a informe.pdf (sobrescribe el PDF)
	@if [ -n "$(TECTONIC)" ]; then cd latex_report && "$(TECTONIC)" informe.tex; \
	elif command -v latexmk >/dev/null 2>&1; then cd latex_report && latexmk -pdf -interaction=nonstopmode informe.tex && latexmk -c; \
	else echo "Falta un compilador LaTeX: ejecuta ./setup.sh (instala tecto) o instala tectonic o latexmk."; exit 1; fi
