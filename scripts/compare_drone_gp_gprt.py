"""Tune GPRT on each fold's validation data, then compare locked policies with GP."""

from __future__ import annotations

import argparse
import errno
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dvrpsim_drone.benchmark import DATA, INITIAL_TREES, ROOT, RULE_POOL, identity, write_json
from dvrpsim_drone.data import load_dataset
from dvrpsim_drone.evaluator import DynamicEvaluator
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.gp import run_gp_baseline
from gprt_vrptw.grammar import DRONE_FEATURES, Grammar, tree_to_prefix, tree_to_string
from gprt_vrptw.splits import stratified_sample
from gprt_vrptw.trainer import GPRTTrainer
from scripts._drone_experiment import (
    DISPATCH, FLEET, FOLDS, SETTINGS, benchmark, read_json, source_memo,
)


GP_ARMS = {"gp", "gp_stress", "gp_archive", "gp_paired_subtree"}


def arm_config(arm, cycles):
    base = replace(GPRTConfig.load("additive"), cycles=cycles, reserve_initial_validation=True,
                   validation_interval=cycles, validation_candidates=24)
    if arm in {"gp", "elite4"}:
        return base
    if arm == "gp_stress":
        return replace(base, stress_train_fleet=6)
    if arm == "gp_archive":
        return replace(base, reuse_screened_elites=True)
    elite2 = replace(base, elite_fraction=2 / base.population_size)
    paired = replace(elite2, gp_generations=2, guided_samples=base.transformer_samples,
                     guided_mode="subtree_replacement", advantage_mode="parent_delta",
                     reuse_screened_elites=True)
    variants = {
        "elite2": elite2,
        "stress": replace(elite2, stress_train_fleet=6),
        "reference": replace(elite2, advantage_mode="reference_delta"),
        "subtree": replace(elite2, guided_mode="subtree_replacement"),
        "larger": replace(elite2, d_model=64, num_layers=2, dim_feedforward=128),
        "elite2_archive": replace(elite2, reuse_screened_elites=True),
        "gp_paired_subtree": paired,
        "gprt_paired_subtree": paired,
        "gprt_paired_margin": replace(paired, edit_reward="gp_margin"),
    }
    return variants[arm]


class ValidationEvaluator(DynamicEvaluator):
    def __init__(self, complexity_penalty, memo):
        super().__init__(SETTINGS, DISPATCH, complexity_penalty, memo=memo)
        self.candidates = {}

    def fitness(self, tree, instances, *, phase="train"):
        result = super().fitness(tree, instances, phase=phase)
        if phase == "validation":
            self.candidates[tree] = result
        return result


def atomic_json(path, payload):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    write_json(temporary, payload)
    temporary.replace(path)


def lock_json(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Protocol changed: {path}")
    else:
        atomic_json(path, payload)


@contextmanager
def exclusive_training(output):
    """Keep two controllers from publishing into the same study directory."""
    with (output / ".training.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(5)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
            yield


def run_fold(output, fold, seed, configs, source, memo_from):
    torch.set_num_threads(1)
    instances = load_dataset(DATA, SETTINGS, FLEET)
    manifest, split = benchmark(instances, fold)
    train = [i for i in instances if split[i.name] == "train"]
    validation = [i for i in instances if split[i.name] == "validation"]
    if {i.sha256 for i in train} & {i.sha256 for i in validation}:
        raise ValueError(f"Training/validation overlap in fold {fold}")
    base = output / f"fold_{fold}" / str(seed)
    base.mkdir(parents=True, exist_ok=True)
    lock_json(base / "benchmark.json", manifest)
    first = next(iter(configs.values()))
    runtime = ValidationEvaluator(first.complexity_penalty, None).runtime_info
    allowed = {item.sha256 for item in train + validation}
    memo = source_memo(source, fold, manifest, split, runtime, allowed) if source else {}
    for directory in memo_from:
        previous = directory / f"fold_{fold}" / str(seed)
        if not previous.is_dir():
            continue
        if read_json(previous / "benchmark.json") != manifest:
            raise ValueError(f"Mismatched memo benchmark: {previous}")
        for checkpoint in previous.glob("*/last.pt"):
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state["routing_runtime"] != runtime or state["split"] != split:
                raise ValueError(f"Mismatched memo protocol: {checkpoint}")
            memo.update({key: episode for key, episode in state["evaluator_cache"].items() if key[1] in allowed})
    screen = stratified_sample(train, first.screening_train_size)
    screening = ValidationEvaluator(first.complexity_penalty, memo)
    ranking = sorted((screening.fitness(tree, screen, phase="screening"), tree_to_string(tree), tree)
                     for tree in RULE_POOL)
    initial = tuple(tree for _, _, tree in ranking[:len(INITIAL_TREES)])
    memo.update(screening.cache)
    lock_json(base / "initial_screening.json", {"instances": [i.name for i in screen],
                                               "trees": [tree_to_prefix(t) for t in initial]})
    for arm, config in configs.items():
        start = time.perf_counter()
        destination = base / arm
        destination.mkdir(exist_ok=True)
        policy_path = destination / "policy.json"
        checkpoint = destination / "last.pt"
        if policy_path.exists():
            existing = read_json(policy_path)
            if (GPRTConfig(**existing["config"]) != config
                    or existing["benchmark"] != identity(manifest)):
                raise ValueError(f"Existing policy uses another protocol: {policy_path}")
            if checkpoint.exists():
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                memo.update(state["evaluator_cache"])
            continue
        evaluator = ValidationEvaluator(config.complexity_penalty, memo)
        grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)
        with (destination / "train.log").open("a", encoding="utf-8") as log, redirect_stdout(log):
            if arm in GP_ARMS:
                tree, fitness = run_gp_baseline(train, validation, config, seed, evaluator=evaluator,
                                                grammar=grammar, initial_trees=initial, progress=True)
            else:
                trainer = GPRTTrainer(config, evaluator=evaluator, grammar=grammar, initial_trees=initial)
                result = trainer.train(train, validation, seed=seed, output_dir=destination,
                                       split_manifest=split, resume=checkpoint if checkpoint.exists() else None)
                if result.logs[-1]["training_coverage"] != 1.0:
                    raise ValueError(f"Incomplete coverage: {destination}")
                tree, fitness = result.best_tree, result.best_validation_fitness
                # Recover candidates if a final checkpoint was saved before policy publication.
                if not evaluator.candidates:
                    audit = ValidationEvaluator(config.complexity_penalty, evaluator.cache)
                    for candidate in sorted(trainer.validated, key=tree_to_string):
                        evaluator.candidates[candidate] = audit.fitness(candidate, validation)
        candidates = evaluator.candidates
        if (len(candidates) != config.validation_candidates or not set(initial) <= candidates.keys()
                or evaluator.stats.validation_instance_requests != len(candidates) * len(validation)
                or candidates.get(tree) != min(candidates.values())):
            raise ValueError(f"Invalid validation budget or winner: {destination}")
        memo.update(evaluator.cache)
        policy = {"fold": fold, "seed": seed, "arm": arm, "benchmark": identity(manifest),
                  "config": config.to_dict(), "tokens": tree_to_prefix(tree), "expression": tree_to_string(tree),
                  "validation_fitness": fitness._asdict(), "validation_customers": 100 * len(validation),
                  "stats": asdict(evaluator.stats), "memo_hits": evaluator.reused,
                  "wall_seconds": time.perf_counter() - start}
        if arm not in GP_ARMS:
            direct = {expression for cycle in result.logs for expression in cycle.get("neural_expressions", ())}
            policy["first_rules"] = [tree_to_string(item) for item in initial]
            policy["selected_was_neural_sample"] = policy["expression"] in direct
        atomic_json(destination / "validation.json", [
            {"tokens": tree_to_prefix(candidate), "fitness": score._asdict()}
            for candidate, score in candidates.items()
        ])
        atomic_json(policy_path, policy)
        print(f"fold={fold} seed={seed} {arm} {policy['wall_seconds']/60:.2f} min "
              f"validation={(1 - fitness.mean_unserved_fraction):.4%} "
              f"km={fitness.mean_normalized_distance * 100:.2f} {policy['expression']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=("gp", "elite4", "elite2", "gp_stress", "stress",
                                                     "reference", "subtree", "larger", "gp_archive", "elite2_archive",
                                                     "gp_paired_subtree", "gprt_paired_subtree", "gprt_paired_margin"))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--folds", type=int, nargs="+", default=FOLDS, choices=FOLDS)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cache-source", type=Path, default=ROOT / "outputs/gprt_fixed_validation_1217")
    parser.add_argument("--memo-from", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.plan:
        if args.arms or args.seeds or tuple(args.folds) != FOLDS:
            parser.error("The confirmation plan already declares its arms, folds and seeds")
        plan = read_json(args.plan)
        seeds = plan["seeds"]
        by_fold = {fold: {arm: GPRTConfig(**settings)
                          for arm, settings in plan["folds"][str(fold)]["configs"].items()}
                   for fold in args.folds}
        protocol = {"seeds": seeds, "folds": list(args.folds), "plan": identity(plan)}
    else:
        if not args.arms or not args.seeds:
            parser.error("Tuning requires --arms and --seeds")
        seeds = args.seeds
        configs = {arm: arm_config(arm, args.cycles) for arm in args.arms}
        by_fold = dict.fromkeys(args.folds, configs)
        protocol = {"seeds": seeds, "folds": list(args.folds),
                    "configs": {name: config.to_dict() for name, config in configs.items()}}
    if len(set(seeds)) != len(seeds) or len(set(args.folds)) != len(args.folds) or args.workers < 1:
        parser.error("Use distinct seeds and folds and positive workers")
    for configs in by_fold.values():
        for config in configs.values():
            config.validate()
    args.output.mkdir(parents=True, exist_ok=True)
    with exclusive_training(args.output):
        train_study(args, by_fold, seeds, protocol)


def train_study(args, by_fold, seeds, protocol):
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and not args.plan:
        existing = read_json(protocol_path)
        normalized = {**existing, "configs": {name: GPRTConfig(**settings).to_dict()
                                             for name, settings in existing["configs"].items()}}
        if normalized != protocol:
            raise ValueError(f"Protocol changed: {protocol_path}")
    else:
        lock_json(protocol_path, protocol)
    source = args.cache_source if args.cache_source.exists() else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_fold, args.output, fold, seed, by_fold[fold], source, args.memo_from)
                for seed in seeds for fold in args.folds]
        for future in as_completed(jobs):
            future.result()


if __name__ == "__main__":
    main()
