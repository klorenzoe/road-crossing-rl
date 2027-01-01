"""Piezas compartidas por train.py, tune_optuna.py, run_matrix.py y eval_run.py.

Aquí viven las decisiones de infraestructura que deben ser iguales en todos
los scripts: qué semillas se usan para qué, cómo se crea el entorno, cómo se
leen las configuraciones de algoritmo y cómo se escribe una carpeta de
ejecución (contrato C4).
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

ROOT = Path(__file__).resolve().parent.parent
ALGOS_DIR = ROOT / "configs" / "algos"
RUNS_DIR = ROOT / "runs"

# ---------------------------------------------------------------------------
# Semillas (sección 9 del diseño). Rangos separados para no sobreajustar.
# ---------------------------------------------------------------------------
TUNING_SEEDS = (0, 1)  # semillas de algoritmo para explorar y para Optuna
REPORT_SEEDS = (100, 101, 102, 103, 104)  # semillas de algoritmo que se reportan
EVAL_MAP_SEEDS = tuple(range(10_000, 10_050))  # 50 mapas fijos de evaluación
TUNING_MAP_SEEDS = tuple(range(20_000, 20_050))  # mapas para evaluar dentro de Optuna
EVAL_EVERY_STEPS = 25_000  # evaluación cada 25k pasos totales

# Presupuesto por defecto (sección 9): 1M en v0-v2 y 2M en v3
DEFAULT_STEPS = {"v0": 1_000_000, "v1": 1_000_000, "v2": 1_000_000, "v3": 2_000_000}

# Entorno de prueba mientras no existe RoadCrossingEnv (mock de la sección 10)
MOCK_LEVELS = {"cartpole": "CartPole-v1"}


def default_steps(level: str) -> int:
    return DEFAULT_STEPS.get(level, 100_000 if level in MOCK_LEVELS else 1_000_000)


# ---------------------------------------------------------------------------
# Configuración de algoritmo: configs/algos/<nombre>.yaml
# ---------------------------------------------------------------------------
@dataclass
class AlgoConfig:
    name: str  # carpeta en runs/ (ppo, ppo_tuned, dqn, maskable_ppo...)
    algo: str  # clase de SB3: ppo | maskable_ppo | dqn
    n_envs: int = 8
    policy: str = "MlpPolicy"
    hyperparams: dict = field(default_factory=dict)
    ent_schedule: dict | None = None  # {final, decay_steps}: ent_coef baja desde el de hyperparams
    init_from: str | None = None  # ejecución de la que se parte; {seed} = semilla. None = desde cero

    @classmethod
    def load(cls, name_or_path: str) -> "AlgoConfig":
        path = Path(name_or_path)
        if not path.suffix:
            path = ALGOS_DIR / f"{name_or_path}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in ALGOS_DIR.glob("*.yaml") if not p.stem.startswith("tune_"))
            raise FileNotFoundError(f"No existe {path}. Configuraciones disponibles: {available}")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        data.setdefault("name", path.stem)
        known = {"name", "algo", "n_envs", "policy", "hyperparams", "ent_schedule", "init_from"}
        unknown = set(data) - known
        if unknown:
            raise KeyError(f"Claves desconocidas en {path.name}: {sorted(unknown)}")
        cfg = cls(**data)
        if cfg.algo not in ALGO_CLASSES:
            raise ValueError(f"algo '{cfg.algo}' no soportado; usa uno de {sorted(ALGO_CLASSES)}")
        return cfg

    def with_overrides(self, overrides: dict) -> "AlgoConfig":
        hp = {**self.hyperparams, **overrides}
        return AlgoConfig(self.name, self.algo, self.n_envs, self.policy, hp, self.ent_schedule, self.init_from)


def parse_overrides(items: list[str] | None) -> dict:
    """['learning_rate=1e-4', 'n_epochs=5'] -> {'learning_rate': 1e-4, 'n_epochs': 5}."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--hp espera clave=valor, no '{item}'")
        key, value = item.split("=", 1)
        out[key.strip()] = _parse_value(value)
    return out


def _parse_value(text: str):
    """YAML convierte listas, dicts y bool, pero lee '1e-4' como texto (YAML 1.1)."""
    value = yaml.safe_load(text)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def _algo_classes() -> dict[str, Callable]:
    # Importes perezosos: sb3-contrib solo hace falta para MaskablePPO
    def ppo():
        from stable_baselines3 import PPO

        return PPO

    def dqn():
        from stable_baselines3 import DQN

        return DQN

    def maskable_ppo():
        from sb3_contrib import MaskablePPO

        return MaskablePPO

    return {"ppo": ppo, "dqn": dqn, "maskable_ppo": maskable_ppo}


ALGO_CLASSES = _algo_classes()


def algo_class(algo: str):
    return ALGO_CLASSES[algo]()


# ---------------------------------------------------------------------------
# Entorno
# ---------------------------------------------------------------------------
def make_env(level: str):
    """Crea UN entorno sin vectorizar.

    'cartpole' es el mock para desarrollar la infraestructura. Cualquier otro
    nivel (v0..v3 o la ruta a un YAML) usa RoadCrossingEnv de Xabi (contrato C1:
    RoadCrossingEnv(level=...)). Si todavía no existe envs/, el error lo dice.
    """
    import gymnasium as gym

    if level in MOCK_LEVELS:
        return gym.make(MOCK_LEVELS[level])
    try:
        from envs.road_crossing import RoadCrossingEnv
    except ImportError as exc:  # pragma: no cover - depende de que exista envs/
        raise ImportError(
            "Todavía no existe envs/road_crossing.py (RoadCrossingEnv, de Xabi). "
            "Mientras tanto usa --level cartpole para probar la infraestructura."
        ) from exc
    return RoadCrossingEnv(level=level)


def env_factory(level: str) -> Callable:
    """Función sin argumentos que crea el entorno (la necesita SubprocVecEnv)."""
    return _EnvFactory(level)


class _EnvFactory:
    # Una clase en vez de una lambda para que se pueda serializar con spawn (macOS)
    def __init__(self, level: str):
        self.level = level

    def __call__(self):
        return make_env(self.level)


def make_vec_env(level: str, n_envs: int, seed: int, subproc: bool = True):
    """n_envs copias del entorno en paralelo, con Monitor para los logs de episodio.

    La copia i se siembra con seed + i en su primer reset; después cada episodio
    saca su mapa del generador del propio entorno, así que el mapa cambia en
    cada episodio (domain randomization, sección 4).
    """
    from stable_baselines3.common.env_util import make_vec_env as sb3_make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    vec_cls = SubprocVecEnv if (subproc and n_envs > 1) else DummyVecEnv
    kwargs = {"start_method": "spawn"} if vec_cls is SubprocVecEnv else None
    return sb3_make_vec_env(
        env_factory(level), n_envs=n_envs, seed=seed, vec_env_cls=vec_cls, vec_env_kwargs=kwargs
    )


def level_name(level: str) -> str:
    """'v3' -> 'v3'; 'configs/levels/v3.yaml' -> 'v3'."""
    return Path(level).stem if Path(level).suffix else level


def level_config_dict(level: str) -> dict:
    if level in MOCK_LEVELS:
        return {"name": level, "gym_id": MOCK_LEVELS[level]}
    from dataclasses import asdict

    from sim import load_level

    return asdict(load_level(level))


def obs_version(env) -> str:
    """Versión de la observación. RoadCrossingEnv debería exponer OBS_VERSION o
    obs_version (p. ej. 'grid-7x17x3+4-v1'); el adaptador se niega a cargar un
    modelo si no coincide (sección 8)."""
    base = getattr(env, "unwrapped", env)
    for attr in ("obs_version", "OBS_VERSION"):
        if hasattr(base, attr):
            return str(getattr(base, attr))
    spec = getattr(base, "spec", None)
    return f"gym:{spec.id}" if spec is not None else "desconocida"


# ---------------------------------------------------------------------------
# Carpeta de ejecución (contrato C4)
# ---------------------------------------------------------------------------
def run_dir(level: str, algo_name: str, seed: int, root: Path | None = None) -> Path:
    """runs/<version>/<algo>/seed_<n>/"""
    return (root or RUNS_DIR) / level_name(level) / algo_name / f"seed_{seed}"


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "desconocido"


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for mod in ("stable_baselines3", "sb3_contrib", "gymnasium", "torch", "numpy", "optuna"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    return versions


def pip_freeze() -> list[str]:
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=60
        ).stdout
        return [line for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def fmt_int(n: int) -> str:
    """12345678 -> '12.345.678' (separador de miles español)."""
    return f"{int(n):,}".replace(",", ".")


def fmt_dec(x: float, decimals: int = 1) -> str:
    """83.25 -> '83,2' (coma decimal española)."""
    return f"{x:.{decimals}f}".replace(".", ",")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
