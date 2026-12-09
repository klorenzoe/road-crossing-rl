"""Valida RoadCrossingEnv con check_env (SB3 y Gymnasium) en todos los niveles.

    python tools/check_envs.py            # todos los YAML de configs/levels/   (o: make check-env)
    python tools/check_envs.py v0 v2      # solo esos niveles

Comprueba la API genérica (espacios, tipos, reset/step, semillas, render), no
el contrato C1 (claves de info, obs_version...): eso son los tests de #8.
Los avisos de los checkers cuentan como fallo, porque suelen señalar un
problema real (p. ej. faltaba metadata["render_fps"]). Sigue con el resto de
niveles aunque uno falle y sale con código 1 si alguno no pasa.

Para reutilizarlo desde pytest:

    from tools.check_envs import check_level
    assert check_level("v0") == {"SB3": None, "Gymnasium": None}
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
from gymnasium.utils.env_checker import check_env as gym_check_env  # noqa: E402
from stable_baselines3.common.env_checker import check_env as sb3_check_env  # noqa: E402

from envs import RoadCrossingEnv  # noqa: E402  (importar envs registra RoadCrossingVN-v0)
from sim.config import LEVELS_DIR  # noqa: E402

CHECKERS = ("SB3", "Gymnasium")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")  # los avisos de Gymnasium vienen coloreados


def all_levels() -> list[str]:
    """Nombres de todos los niveles de configs/levels/ (v0..v3, v1_sparse...)."""
    return sorted(p.stem for p in LEVELS_DIR.glob("*.yaml"))


def env_id(level: str) -> str | None:
    """ID de Gymnasium del nivel si está registrado (RoadCrossingV0-v0...), si no None."""
    candidate = f"RoadCrossing{level.upper()}-v0"
    return candidate if candidate in gym.registry else None


def _describe(exc: BaseException) -> str:
    text = _ANSI.sub("", str(exc)).strip() or "(sin mensaje)"
    return f"{type(exc).__name__}: {text.splitlines()[0]}"


def _run(check) -> str | None:
    """Ejecuta una comprobación con los avisos convertidos en errores."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check()
    except Exception as exc:  # cualquier fallo del checker o del entorno
        return _describe(exc)
    return None


def _check_sb3(level: str) -> None:
    env = RoadCrossingEnv(level=level)
    try:
        sb3_check_env(env)
    finally:
        env.close()


def _check_gymnasium(level: str) -> None:
    registered = env_id(level)
    if registered:
        # Vía gym.make para que el checker tenga spec y pruebe también el render
        env = gym.make(registered, render_mode="ansi").unwrapped
        try:
            gym_check_env(env, skip_render_check=False)
        finally:
            env.close()
        return
    # Nivel sin registrar (p. ej. v1_sparse): sin spec, el render se prueba a mano
    env = RoadCrossingEnv(level=level, render_mode="ansi")
    try:
        gym_check_env(env, skip_render_check=True)
        env.reset(seed=0)
        frame = env.render()
        if not isinstance(frame, str) or not frame:
            raise AssertionError(f"render() en modo ansi debe devolver texto, no {type(frame).__name__}")
    finally:
        env.close()


def check_level(level: str) -> dict[str, str | None]:
    """{"SB3": error o None, "Gymnasium": error o None} para un nivel (None = pasa)."""
    return {"SB3": _run(lambda: _check_sb3(level)), "Gymnasium": _run(lambda: _check_gymnasium(level))}


def main() -> int:
    parser = argparse.ArgumentParser(description="check_env (SB3 + Gymnasium) en los niveles de RoadCrossingEnv")
    parser.add_argument("levels", nargs="*", help="niveles a comprobar (por defecto, todos los de configs/levels/)")
    args = parser.parse_args()
    levels = args.levels or all_levels()

    failures = 0
    for level in levels:
        results = check_level(level)
        failures += sum(error is not None for error in results.values())
        status = "  ".join(f"{name}: {'OK' if results[name] is None else 'FALLO'}" for name in CHECKERS)
        print(f"{level:<12} {status}")
        for name in CHECKERS:
            if results[name] is not None:
                print(f"    {name}: {results[name]}")

    total = len(levels) * len(CHECKERS)
    if failures:
        print(f"\n{failures} de {total} comprobaciones fallan.")
        return 1
    print(f"\nTodo OK: {len(levels)} niveles x {len(CHECKERS)} checkers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
