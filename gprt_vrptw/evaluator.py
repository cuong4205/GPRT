from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from .grammar import DRONE_FEATURES, Tree, tree_to_string
from .instances import VRPTWInstance

if TYPE_CHECKING:
    from dvrpsim_drone.evaluator import DynamicFitness as Fitness
    from dvrpsim_drone.simulator import Episode


@dataclass(slots=True)
class EvaluationStats:
    fitness_requests: int = 0
    unique_evaluations: int = 0
    cache_hits: int = 0
    instance_evaluations: int = 0
    train_instance_requests: int = 0
    screening_instance_requests: int = 0
    validation_instance_requests: int = 0
    diagnostic_instance_requests: int = 0
    train_instance_evaluations: int = 0
    screening_instance_evaluations: int = 0
    validation_instance_evaluations: int = 0
    diagnostic_instance_evaluations: int = 0
    evaluator_seconds: float = 0.0


class Evaluator(Protocol):
    stats: EvaluationStats
    cache: dict[tuple[str, str, int, str], Episode]
    runtime_info: dict[str, Any]

    def solution(self, tree: Tree, instance: VRPTWInstance, *, phase: str = "train") -> Episode:
        ...

    def fitness(self, tree: Tree, instances: list[VRPTWInstance], *, phase: str = "train") -> Fitness:
        ...


def _bounded(value: float, limit: float = 1e6) -> float:
    if not math.isfinite(value):
        return math.copysign(limit, value if not math.isnan(value) else 1.0)
    return max(-limit, min(limit, value))


def _add(a: float, b: float) -> float: return _bounded(a + b)
def _sub(a: float, b: float) -> float: return _bounded(a - b)
def _mul(a: float, b: float) -> float: return _bounded(a * b)
def _pdiv(a: float, b: float) -> float: return _bounded(a if abs(b) < 1e-9 else a / b)
def _min(a: float, b: float) -> float: return min(a, b)
def _max(a: float, b: float) -> float: return max(a, b)
def _ge(a: float, b: float) -> float: return float(a >= b)
def _le(a: float, b: float) -> float: return float(a <= b)
def _and(a: float, b: float) -> float: return float(bool(a) and bool(b))
def _or(a: float, b: float) -> float: return float(bool(a) or bool(b))
def _if_else(condition: float, true_value: float, false_value: float) -> float:
    return true_value if bool(condition) else false_value


_COMPILE_GLOBALS = {
    "_add": _add, "_sub": _sub, "_mul": _mul, "_pdiv": _pdiv,
    "_min": _min, "_max": _max, "_ge": _ge, "_le": _le,
    "_and": _and, "_or": _or, "_if_else": _if_else,
}
_FEATURE_INDEX = {name: index for index, name in enumerate(DRONE_FEATURES)}
_COMPILED_CACHE: dict[tuple[str, tuple[str, ...]], Any] = {}


def _tree_source(tree: Tree, feature_index: dict[str, int]) -> str:
    if isinstance(tree, str):
        return f"f[{feature_index[tree]}]"
    if isinstance(tree, (int, float)):
        return repr(float(tree))
    op = str(tree[0])
    return f"_{op}({', '.join(_tree_source(child, feature_index) for child in tree[1:])})"


def compile_tree(tree: Tree, features: tuple[str, ...] = DRONE_FEATURES):
    """Compile a grammar-validated tree to fast, still-protected Python bytecode."""
    key = (tree_to_string(tree), features)
    if key not in _COMPILED_CACHE:
        feature_index = _FEATURE_INDEX if features == DRONE_FEATURES else {
            name: index for index, name in enumerate(features)
        }
        _COMPILED_CACHE[key] = eval(
            f"lambda f: _bounded({_tree_source(tree, feature_index)})",
            {"__builtins__": {}, "_bounded": _bounded, **_COMPILE_GLOBALS},
        )
    return _COMPILED_CACHE[key]


def rank_rewards(fitnesses: list[Fitness]) -> list[float]:
    """Rank rewards in [-1, 1], best=1; ties receive their average rank."""
    if not fitnesses:
        return []
    if len(fitnesses) == 1:
        return [0.0]
    order = sorted(range(len(fitnesses)), key=lambda i: fitnesses[i])
    ranks = [0.0] * len(fitnesses)
    pos = 0
    while pos < len(order):
        end = pos + 1
        while end < len(order) and fitnesses[order[end]] == fitnesses[order[pos]]:
            end += 1
        average_rank = (pos + end - 1) / 2
        for index in order[pos:end]:
            ranks[index] = average_rank
        pos = end
    return [1.0 - 2.0 * rank / (len(fitnesses) - 1) for rank in ranks]


def behavior_fingerprint(
    tree: Tree,
    instances: list[VRPTWInstance],
    evaluator: Evaluator,
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Observed route decisions on a fixed probe; not a global equivalence proof."""
    return tuple(
        evaluator.solution(tree, instance, phase="diagnostic").routes
        for instance in instances
    )
