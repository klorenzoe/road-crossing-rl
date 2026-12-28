#!/usr/bin/env bash
# Prepara el proyecto desde un clon limpio (requisitos R3 y R6):
#   1. comprueba la versión de Python
#   2. crea el entorno virtual .venv/
#   3. instala requirements.txt
#   4. comprueba que todo se importa y hace una prueba rápida (smoke test)
#
# Uso:  ./setup.sh            # instala y comprueba
#       ./setup.sh --tests    # además pasa todos los tests (pytest)
#       PYTHON=python3.12 ./setup.sh   # elegir otro intérprete
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
RUN_TESTS=0
[[ "${1:-}" == "--tests" ]] && RUN_TESTS=1

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

step "Comprobando Python"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "No se encuentra '$PYTHON'. Instala Python 3.10 o superior." >&2; exit 1
fi
"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 10):
    sys.exit(f"Hace falta Python 3.10 o superior; tienes {sys.version.split()[0]}")
print(f"Python {sys.version.split()[0]} ({sys.executable})")
PY

step "Creando el entorno virtual en .venv/"
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON" -m venv .venv
else
  echo ".venv/ ya existe: se reutiliza"
fi
VPY=.venv/bin/python

step "Instalando dependencias (requirements.txt)"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet -r requirements.txt

step "Comprobando imports"
"$VPY" - <<'PY'
import importlib
mods = ["numpy", "yaml", "pytest", "gymnasium", "torch", "stable_baselines3",
        "sb3_contrib", "optuna", "tensorboard", "websockets", "matplotlib", "sim", "training.common"]
for m in mods:
    mod = importlib.import_module(m)
    print(f"  ok  {m:<18} {getattr(mod, '__version__', '')}")
PY

step "Prueba rápida: simulador + entrenamiento de 2.000 pasos con CartPole"
"$VPY" - <<'PY'
import tempfile
from pathlib import Path
from sim import CrossingSim

sim = CrossingSim("v1", seed=7)
for a in (1, 1, 0, 3, 1):
    sim.step(a)
print(f"  ok  simulador: fila {sim.state()['player']['row']} tras 5 pasos")

from train import train
with tempfile.TemporaryDirectory() as tmp:
    out = train("ppo", "cartpole", seed=0, steps=2000, n_envs=2, eval_every=1000,
                eval_maps=2, runs_root=Path(tmp), subproc=False, verbose=0)
    files = sorted(p.name for p in out.iterdir())
    assert {"model.zip", "meta.json", "config.json", "eval.csv", "tb"} <= set(files), files
print("  ok  train.py: escribe model.zip, meta.json, config.json, eval.csv y tb/")
PY

if [[ $RUN_TESTS == 1 ]]; then
  step "Tests (pytest)"
  "$VPY" -m pytest -q
fi

step "Listo"
echo "Activa el entorno con:  source .venv/bin/activate"
echo "Y prueba:               make help"
