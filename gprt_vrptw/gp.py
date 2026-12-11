from __future__ import annotations

import json
import random
import time
from typing import TYPE_CHECKING

from .instances import VRPTWInstance

from .config import GPRTConfig
from .evaluator import Evaluator
from .grammar import Grammar, Tree, prefix_to_tree, simplify_tree, tree_to_prefix, tree_to_string
from .selection import record_observation, screen_archive, select_archive_seeds
from .splits import stratified_batches, stratified_sample

if TYPE_CHECKING:
    from .evaluator import Fitness


def _paths(tree: Tree, prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    paths = [prefix]
    if isinstance(tree, tuple):
        for index, child in enumerate(tree[1:], 1):
            paths.extend(_paths(child, prefix + (index,)))
    return paths


def _at(tree: Tree, path: tuple[int, ...]) -> Tree:
    node = tree
    for index in path:
        assert isinstance(node, tuple)
        node = node[index]
    return node


def _replace(tree: Tree, path: tuple[int, ...], replacement: Tree) -> Tree:
    if not path:
        return replacement
    assert isinstance(tree, tuple)
    values = list(tree)
    values[path[0]] = _replace(values[path[0]], path[1:], replacement)
    return tuple(values)


def valid(tree: Tree, grammar: Grammar) -> bool:
    return grammar.validate_expression(tree_to_prefix(tree))


def crossover(a: Tree, b: Tree, rng: random.Random, grammar: Grammar) -> Tree:
    for _ in range(20):
        path = rng.choice(_paths(a))
        donors = _paths(b)
        child = simplify_tree(_replace(a, path, _at(b, rng.choice(donors))))
        if valid(child, grammar):
            return child
    return a
def mutate(tree: Tree, rng: random.Random, grammar: Grammar) -> Tree:
    for _ in range(20):
        path = rng.choice(_paths(tree))
        replacement = grammar.random_tree(rng, grow=True)
        child = simplify_tree(_replace(tree, path, replacement))
        if valid(child, grammar):
            return child
    return tree
def deduplicate_fill(population: list[Tree], size: int, rng: random.Random, grammar: Grammar) -> list[Tree]:
    unique: dict[str, Tree] = {}
    for tree in population:
        tree = simplify_tree(tree)
        if not valid(tree, grammar):
            raise ValueError("GP seed violates grammar after simplification")
        unique.setdefault(tree_to_string(tree), tree)
    attempts = 0
    while len(unique) < size and attempts < size * 100:
        tree = simplify_tree(grammar.random_tree(rng, grow=bool(attempts % 2)))
        unique.setdefault(tree_to_string(tree), tree)
        attempts += 1
    values = list(unique.values())
    while len(values) < size:  # tiny grammars/tests can legitimately exhaust uniqueness
        values.append(grammar.random_tree(rng, grow=True))
    return values[:size]


def evolve_population(
    seeds: list[Tree],
    instances: list[VRPTWInstance],
    evaluator: Evaluator,
    rng: random.Random,
    grammar: Grammar,
    config: GPRTConfig,
) -> tuple[list[Tree], dict[str, Fitness], list[Fitness]]:
    population = deduplicate_fill(seeds, config.population_size, rng, grammar)
    archive: dict[str, Fitness] = {}
    generation_best: list[Fitness] = []

    for _ in range(config.gp_generations):
        scored_pairs = [(evaluator.fitness(tree, instances), tree) for tree in population]
        scored_pairs.sort(key=lambda item: item[0])
        generation_best.append(scored_pairs[0][0])
        for fitness, tree in scored_pairs:
            key = tree_to_string(tree)
            if key not in archive or fitness < archive[key]:
                archive[key] = fitness

        def tournament() -> Tree:
            contestants = rng.sample(scored_pairs, min(config.tournament_size, len(scored_pairs)))
            return min(contestants, key=lambda item: item[0])[1]

        next_population = [tree for _, tree in scored_pairs[: config.elite_count]]
        while len(next_population) < config.population_size:
            draw = rng.random()
            parent = tournament()
            if draw < config.crossover_rate:
                child = crossover(parent, tournament(), rng, grammar)
            elif draw < config.crossover_rate + config.mutation_rate:
                child = mutate(parent, rng, grammar)
            else:
                child = parent
            next_population.append(child)
        population = deduplicate_fill(next_population, config.population_size, rng, grammar)

    final_pairs = [(evaluator.fitness(tree, instances), tree) for tree in population]
    final_pairs.sort(key=lambda item: item[0])
    for fitness, tree in final_pairs:
        archive[tree_to_string(tree)] = min(archive.get(tree_to_string(tree), fitness), fitness)
    return population, archive, generation_best


def run_gp_baseline(
    train: list[VRPTWInstance],
    validation: list[VRPTWInstance],
    config: GPRTConfig,
    seed: int,
    *,
    evaluator: Evaluator,
    grammar: Grammar | None = None,
    initial_trees: tuple[Tree, ...] = (),
    progress: bool = False,
) -> tuple[Tree, Fitness]:
    rng = random.Random(seed)
    grammar = grammar if grammar is not None else Grammar(config.max_tokens, config.max_depth)
    if len(initial_trees) + config.archive_seed_count > config.population_size - config.transformer_samples:
        raise ValueError("Initial and archive seeds exceed the shared seed budget")
    batches = stratified_batches(train, config.batch_size_instances, seed=seed)
    if config.require_full_train_coverage and config.cycles < len(batches):
        raise ValueError(
            f"cycles={config.cycles} covers only {config.cycles}/{len(batches)} training batches"
        )
    screening = stratified_sample(train, config.screening_train_size)
    archive: dict[str, dict[str, Any]] = {}
    best_tree: Tree | None = None
    best_validation: Fitness | None = None
    for cycle in range(1, config.cycles + 1):
        cycle_started = time.perf_counter()
        batch = batches[(cycle - 1) % len(batches)]
        old_elites, _ = select_archive_seeds(
            archive, evaluator, screening, screening[:config.behavior_probe_size],
            config.archive_seed_count,
        )
        seeds = old_elites + list(initial_trees)
        while len(seeds) < config.population_size:
            seeds.append(grammar.random_tree(rng, grow=len(seeds) % 2 == 0))
        population, _, _ = evolve_population(
            seeds,
            batch,
            evaluator,
            rng,
            grammar,
            config,
        )
        for tree in population:
            fitness = evaluator.fitness(tree, batch)
            record_observation(archive, tree, fitness, cycle, batch)
        # Match GPRT's additional N=32 on-policy fitness requests. GP receives
        # these as ordinary random exploration candidates, so the budget is both
        # equal and usable by the baseline search.
        for _ in range(config.transformer_samples):
            tree = grammar.random_tree(rng, grow=True)
            fitness = evaluator.fitness(tree, batch)
            record_observation(archive, tree, fitness, cycle, batch)
        if cycle % config.validation_interval == 0 or cycle == config.cycles:
            candidates = screen_archive(
                archive, evaluator, screening, config.validation_candidates
            )
            for _, item in candidates:
                tree = item["tree"]
                fitness = evaluator.fitness(tree, validation, phase="validation")
                if best_validation is None or fitness < best_validation:
                    best_tree, best_validation = tree, fitness
        if progress:
            print(json.dumps({
                "method": "gp", "cycle": cycle,
                "validation_fitness": list(best_validation) if best_validation is not None else None,
                "best_expression": tree_to_string(best_tree) if best_tree is not None else None,
                "wall_seconds": time.perf_counter() - cycle_started,
            }), flush=True)
    assert best_tree is not None and best_validation is not None
    return best_tree, best_validation
