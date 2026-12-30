"""Baselines del proyecto: el suelo (aleatoria) y el listón (heurística).

    from baselines import HeuristicPolicy, RandomPolicy
    from evaluate import evaluate_model
    evaluate_model(HeuristicPolicy(), "v0", map_seeds)   # igual que un modelo de SB3

Solo ven el vector de observación, como los agentes entrenados.
"""

from .heuristic import HeuristicPolicy
from .random_policy import RandomPolicy

__all__ = ["HeuristicPolicy", "RandomPolicy"]
