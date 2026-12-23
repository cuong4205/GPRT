from __future__ import annotations

import json
import random
import time
from typing import NamedTuple, TYPE_CHECKING

from .instances import VRPTWInstance

from .config import GPRTConfig
from .evaluator import Evaluator
from .grammar import (
    Grammar, Tree, replace_subtree, simplify_tree, subtree_at, tree_paths, tree_to_prefix, tree_to_string,
)
from .improvement import EditSite, edit_contexts, edit_features, edit_log, replacement_sites, site_options
from .selection import Archive, instance_set_id, record_observation, select_archive_seeds, validation_candidates
from .splits import stratified_batches, stratified_sample, training_batch

if TYPE_CHECKING:
    from .evaluator import Fitness


def valid(tree: Tree, grammar: Grammar) -> bool:
    return grammar.validate_expression(tree_to_prefix(tree))


def crossover(a: Tree, b: Tree, rng: random.Random, grammar: Grammar) -> Tree:
    for _ in range(20):
        path = rng.choice(tree_paths(a))
        donors = tree_paths(b)
        child = simplify_tree(replace_subtree(a, path, subtree_at(b, rng.choice(donors))))
        if valid(child, grammar):
            return child
    return a
def mutate(tree: Tree, rng: random.Random, grammar: Grammar) -> Tree:
    for _ in range(20):
        path = rng.choice(tree_paths(tree))
        replacement = grammar.random_tree(rng, grow=True)
        child = simplify_tree(replace_subtree(tree, path, replacement))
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


class ParentPool(NamedTuple):
    population: list[Tree]
    scores: dict[str, Fitness]
    history: list[Fitness]
    contexts: list[tuple[str, Tree]]
    archive_seeds: list[Tree]
    archive_pool_size: int
    random_seeds: list[Tree]


def evolve_parents(
    archive: Archive,
    evaluator: Evaluator,
    screening: list[VRPTWInstance],
    initial_trees: tuple[Tree, ...],
    batch: list[VRPTWInstance],
    rng: random.Random,
    grammar: Grammar,
    config: GPRTConfig,
) -> ParentPool:
    """Run GP before editing. All reference scores come from this batch."""
    old, pool_size = select_archive_seeds(
        archive, evaluator, screening, screening[:config.behavior_probe_size],
        config.archive_seed_count,
        excluded_expressions={tree_to_string(tree) for tree in initial_trees},
    )
    seeds = old + list(initial_trees)
    random_seeds = []
    while len(seeds) < config.population_size:
        tree = grammar.random_tree(rng, grow=len(seeds) % 2 == 0)
        random_seeds.append(tree)
        seeds.append(tree)
    # Guarantee an editable fallback even if the final population fills the grammar.
    if not any(not isinstance(tree, tuple) for tree in seeds) and random_seeds:
        seeds[-1] = random_seeds[-1] = rng.choice(grammar.features)
    population, scores, history = evolve_population(seeds, batch, evaluator, rng, grammar, config)
    # Include scored initial parents too. Simplification can change their expression.
    candidates = dict.fromkeys([*population, *map(simplify_tree, seeds)])
    ranked = sorted(
        [(scores[tree_to_string(tree)], tree) for tree in candidates],
        key=lambda item: (item[0], tree_to_string(item[1])),
    )
    contexts = edit_contexts(ranked, grammar, config.transformer_samples,
                             subtree=config.guided_mode == "subtree_replacement")
    return ParentPool(population, scores, history, contexts, old, pool_size, random_seeds)


def screen_elites(
    pairs: list[tuple[Fitness, Tree]],
    evaluator: Evaluator,
    screening: list[VRPTWInstance],
    config: GPRTConfig,
    archive: Archive,
) -> list[tuple[Fitness, Tree]]:
    top = sorted(pairs, key=lambda item: item[0])[:config.elite_screening_candidates]
    screened = sorted(
        [(evaluator.fitness(tree, screening, phase="screening"), tree) for _, tree in top],
        key=lambda item: (item[0], tree_to_string(item[1])),
    )
    if config.reuse_screened_elites:
        screening_id = instance_set_id(screening)
        for fitness, tree in screened:
            entry = archive[tree_to_string(tree)]
            entry["screening_fitness"] = fitness
            entry["screening_batch_id"] = screening_id
    return screened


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
    archive: Archive = {}
    best_tree: Tree | None = None
    best_validation: Fitness | None = None
    validated = set() if config.reserve_initial_validation else None
    edit_rng = random.Random(seed)
    for cycle in range(1, config.cycles + 1):
        cycle_started = time.perf_counter()
        batch = training_batch(batches, cycle, config.stress_train_fleet)
        edits = []
        if config.advantage_mode == "parent_delta":
            # Same GP, grammar, edit slots and screening as the learned editor.
            pool = evolve_parents(
                archive, evaluator, screening, initial_trees, batch, rng, grammar, config
            )
            children, sites = [], []
            subtree_edit = config.guided_mode == "subtree_replacement"
            if subtree_edit:
                sites = replacement_sites(pool.contexts, cycle)
                for site in sites:
                    tokens, depth = grammar.replacement_budget(site.parent, site.path)
                    replacement = Grammar(tokens, depth, features=grammar.features).random_tree(edit_rng)
                    children.append(replace_subtree(site.parent, site.path, replacement))
            else:
                for op, parent in pool.contexts:
                    if config.learn_edit_sites:
                        choices = site_options(pool.contexts, grammar, op)
                        rank = edit_rng.randrange(len(choices))
                        parent = list(choices)[rank]
                        path = edit_rng.choice(list(choices[parent].values()))
                        site = EditSite(parent, rank + 1, path)
                        feature = edit_rng.choice(edit_features(grammar, op, subtree_at(parent, path)))
                        children.append(site.apply(op, feature))
                        sites.append(site)
                    else:
                        children.append((op, parent, edit_rng.choice(edit_features(grammar, op, parent))))
            fitnesses = [evaluator.fitness(tree, batch) for tree in children]
            edits = edit_log(pool.contexts, children, fitnesses, pool.scores, batch, sites or None,
                             reward_mode=config.edit_reward if subtree_edit else "parent")
            pairs = [(pool.scores[tree_to_string(t)], t) for t in pool.population]
            pairs.extend(zip(fitnesses, children))
            for fitness, tree in pairs:
                record_observation(archive, tree, fitness, cycle, batch)
            screen_elites(pairs, evaluator, screening, config, archive)
        else:
            old_elites, _ = select_archive_seeds(
                archive, evaluator, screening, screening[:config.behavior_probe_size],
                config.archive_seed_count,
                excluded_expressions={tree_to_string(tree) for tree in initial_trees}
                if config.reuse_screened_elites else None,
            )
            seeds = old_elites + list(initial_trees)
            while len(seeds) < config.population_size:
                seeds.append(grammar.random_tree(rng, grow=len(seeds) % 2 == 0))
            population, _, _ = evolve_population(seeds, batch, evaluator, rng, grammar, config)
            final_pairs = []
            for tree in population:
                fitness = evaluator.fitness(tree, batch)
                record_observation(archive, tree, fitness, cycle, batch)
                final_pairs.append((fitness, tree))
            # Match the extra on-policy requests with random exploration.
            for _ in range(config.transformer_samples):
                tree = grammar.random_tree(rng, grow=True)
                fitness = evaluator.fitness(tree, batch)
                record_observation(archive, tree, fitness, cycle, batch)
            if config.reuse_screened_elites:
                screen_elites(final_pairs, evaluator, screening, config, archive)
        if cycle % config.validation_interval == 0 or cycle == config.cycles:
            candidates = validation_candidates(
                archive, evaluator, screening, config.validation_candidates, initial_trees, validated
            )
            for tree in candidates:
                fitness = evaluator.fitness(tree, validation, phase="validation")
                if validated is not None:
                    validated.add(tree)
                if best_validation is None or fitness < best_validation:
                    best_tree, best_validation = tree, fitness
        if progress:
            print(json.dumps({
                "method": "gp", "cycle": cycle,
                **({"edits": edits} if edits else {}),
                "validation_fitness": list(best_validation) if best_validation is not None else None,
                "best_expression": tree_to_string(best_tree) if best_tree is not None else None,
                "wall_seconds": time.perf_counter() - cycle_started,
            }), flush=True)
    assert best_tree is not None and best_validation is not None
    return best_tree, best_validation
