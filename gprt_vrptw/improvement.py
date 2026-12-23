"""Same-batch comparisons and the shared action space for GP parent edits."""
from __future__ import annotations

import math
from typing import Any, NamedTuple, TYPE_CHECKING

from .grammar import (
    Grammar, Tree, replace_subtree, subtree_at, tree_depth, tree_paths, tree_size, tree_to_string,
)

if TYPE_CHECKING:
    from .evaluator import Fitness
    from .instances import VRPTWInstance


def _extra_deliveries(child: Fitness, reference: Fitness, customers: int) -> int:
    return round((reference.mean_unserved_fraction - child.mean_unserved_fraction) * customers)


def _distance_gain(child: Fitness, reference: Fitness) -> float:
    distance = reference.mean_normalized_distance
    return math.tanh((distance - child.mean_normalized_distance) / max(0.05 * distance, 1e-8))


def improvement(child: Fitness, reference: Fitness, customers: int) -> float:
    """Signed service gain, then bounded distance gain when service ties.

    The drone training folds have a common customer count per instance.
    Vehicle count and tree complexity remain selection tie-breakers only.
    """
    delta = _extra_deliveries(child, reference, customers)
    if delta:
        return math.copysign(math.sqrt(abs(delta)), delta)
    return 0.25 * _distance_gain(child, reference)


def gp_best_reward(child: Fitness, parent: Fitness, gp_best: Fitness, customers: int) -> float:
    """Online reward against the frozen GP best and the sampled parent on this batch."""
    if _extra_deliveries(child, gp_best, customers) > 0:
        return 1.0
    delta = _extra_deliveries(child, parent, customers)
    if delta > 0:
        return 0.2
    if delta < 0:
        return -0.5
    return 0.025 * _distance_gain(child, parent)


def gp_margin_reward(child: Fitness, gp_best: Fitness, customers: int, instances: int) -> float:
    """Use the same GP reference for every edit, scaled by the batch size."""
    delta = _extra_deliveries(child, gp_best, customers)
    if delta:
        return math.tanh(delta / instances)
    return 0.10 * _distance_gain(child, gp_best)


def edit_reward(mode: str, child: Fitness, parent: Fitness, gp_best: Fitness,
                customers: int, instances: int) -> float:
    if mode == "gp_best":
        return gp_best_reward(child, parent, gp_best, customers)
    if mode == "gp_margin":
        return gp_margin_reward(child, gp_best, customers, instances)
    return improvement(child, parent, customers)


def customer_total(instances: list[VRPTWInstance]) -> int:
    counts = {instance.customer_count for instance in instances}
    if len(counts) != 1 or min(counts) < 1:
        raise ValueError("Service gain requires a common positive customer count per instance")
    return counts.pop() * len(instances)


def edit_features(grammar: Grammar, op: str, parent: Tree) -> list[str]:
    # These three features are constant across insertions of the same request.
    return [
        name for name in grammar.features
        if name not in {"current_time", "order_age", "demand"}
        and not (op == "sub" and name == parent)
    ]


def edit_contexts(
    ranked: list[tuple[Fitness, Tree]], grammar: Grammar, count: int, *, subtree: bool = False,
) -> list[tuple[str, Tree]]:
    """Fix the shortlist and signs before sampling any neural actions."""
    if subtree:
        choices = [("replace_subtree", tree) for tree in dict.fromkeys(tree for _, tree in ranked) for _ in range(2)]
        return [choices[i % len(choices)] for i in range(count)]
    parents = dict.fromkeys(
        tree for _, tree in ranked
        if tree_depth(tree) < grammar.max_depth and tree_size(tree) + 2 <= grammar.max_tokens
    )
    contexts = [(op, tree) for tree in parents for op in ("add", "sub")
                if edit_features(grammar, op, tree)]
    if not contexts:
        raise ValueError("No evaluated GP parent fits an additive edit")
    return [contexts[i % len(contexts)] for i in range(count)]


class EditSite(NamedTuple):
    parent: Tree
    rank: int
    path: tuple[int, ...]

    def apply(self, op: str, feature: str) -> Tree:
        return replace_subtree(self.parent, self.path, (op, subtree_at(self.parent, self.path), feature))


def replacement_sites(contexts: list[tuple[str, Tree]], cycle: int) -> list[EditSite]:
    ranks = {tree: rank for rank, tree in enumerate(dict.fromkeys(tree for _, tree in contexts), start=1)}
    paths = {tree: tree_paths(tree)[1:] or [()] for tree in ranks}
    return [EditSite(tree, ranks[tree], paths[tree][(2 * (cycle - 1) + index % 2) % len(paths[tree])])
            for index, (_, tree) in enumerate(contexts)]


def site_options(
    contexts: list[tuple[str, Tree]], grammar: Grammar, op: str,
) -> dict[Tree, dict[int, tuple[int, ...]]]:
    """Map each parent to its legal nodes, indexed in prefix order.

    edit_contexts leaves room to wrap the root, so all subtrees also fit.
    """
    result = {}
    for parent in dict.fromkeys(tree for _, tree in contexts):
        paths = {i: path for i, path in enumerate(tree_paths(parent))
                 if edit_features(grammar, op, subtree_at(parent, path))}
        if paths:
            result[parent] = paths
    return result


def edit_log(
    contexts: list[tuple[str, Tree]],
    children: list[Tree],
    fitnesses: list[Fitness],
    scores: dict[str, Fitness],
    batch: list[VRPTWInstance],
    sites: list[EditSite | None] | None = None,
    *,
    reward_mode: str = "parent",
) -> list[dict[str, Any]]:
    total = customer_total(batch)
    gp_best = min(scores.values())
    rows = []
    if sites is None:
        sites = [None] * len(contexts)
    for (op, fixed), child, score, site in zip(contexts, children, fitnesses, sites, strict=True):
        parent = site.parent if site else fixed
        path = site.path if site else ()
        node = subtree_at(child, path)
        if op == "replace_subtree":
            original = subtree_at(parent, path)
            detail = {"replacement": tree_to_string(node)}
        elif isinstance(node, tuple) and len(node) == 3 and node[0] == op:
            original = node[1]
            detail = {"feature": node[2]}
        else:
            raise ValueError("Invalid edit operator at the selected site")
        if replace_subtree(child, path, original) != parent:
            raise ValueError("The sampled edit must preserve the parent outside its insertion")
        reference = scores[tree_to_string(parent)]
        rows.append({
            "parent": tree_to_string(parent), "operator": op, **detail,
            **({"parent_rank": site.rank, "path": list(path)} if site else {}),
            "child": tree_to_string(child), "parent_fitness": list(reference),
            "child_fitness": list(score), "gain": improvement(score, reference, total),
            "beats_gp_best": score < gp_best,
        })
        if reward_mode in {"gp_best", "gp_margin"}:
            rows[-1]["reward"] = edit_reward(reward_mode, score, reference, gp_best, total, len(batch))
    return rows
