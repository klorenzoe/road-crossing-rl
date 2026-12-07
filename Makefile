# Road Crossing RL · fase 0 (port a Python + paridad)
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: test parity traces bench serve

test:          ## Todos los tests (simulador + paridad)
	$(PYTHON) -m pytest

parity:        ## Tests de paridad JS (core.js) frente a Python (sim/)
	$(PYTHON) -m pytest tests/parity -q

traces:        ## Regenera las trazas de referencia con Node (tras cambiar core.js)
	$(PYTHON) tools/gen_parity.py

bench:         ## Velocidad del simulador (objetivo: > 5.000 pasos/s por proceso)
	$(PYTHON) tools/bench_sim.py

serve:         ## Juego en http://127.0.0.1:8000 (repeticiones: ?replay=replays/demo_v1.json)
	cd environment_JS && python3 -m http.server 8000 --bind 127.0.0.1
