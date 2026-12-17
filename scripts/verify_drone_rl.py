"""Paired intervention on REINFORCE during GP parent edits."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dvrpsim_drone.benchmark import DATA, INITIAL_TREES, RULE_POOL, identity, write_json
from dvrpsim_drone.data import load_dataset
from dvrpsim_drone.evaluator import DynamicEvaluator
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.grammar import DRONE_FEATURES, Grammar, tree_to_prefix, tree_to_string
from gprt_vrptw.splits import stratified_sample
from gprt_vrptw.trainer import GPRTTrainer
from scripts._drone_experiment import (
    ARMS, DISPATCH, FLEET, FOLDS, SETTINGS, add_run_arguments, benchmark, read_json, replay, source_memo,
    validate_policy_pair, validate_run_arguments,
)


def train_pair(output, fold, seed, config, source):
    torch.set_num_threads(1)
    instances = load_dataset(DATA, SETTINGS, FLEET)
    manifest, split = benchmark(instances, fold)
    train = [item for item in instances if split[item.name] == "train"]
    validation = [item for item in instances if split[item.name] == "validation"]
    base = output / f"fold_{fold}" / str(seed)
    base.mkdir(parents=True, exist_ok=True)
    if (base / "benchmark.json").exists() and read_json(base / "benchmark.json") != manifest:
        raise ValueError(f"Benchmark changed: {base}")
    write_json(base / "benchmark.json", manifest)
    allowed = {item.sha256 for item in train + validation}
    runtime = DynamicEvaluator(SETTINGS, DISPATCH, config.complexity_penalty).runtime_info
    memo = source_memo(source, fold, manifest, split, runtime, allowed) if source else {}
    screening = DynamicEvaluator(SETTINGS, DISPATCH, config.complexity_penalty, memo=memo)
    screen = stratified_sample(train, config.screening_train_size)
    ranking = sorted((screening.fitness(tree, screen, phase="screening"), tree_to_string(tree), tree)
                     for tree in RULE_POOL)
    initial = tuple(tree for _, _, tree in ranking[:len(INITIAL_TREES)])
    memo.update(screening.cache)
    write_json(base / "initial_screening.json", {"instances": [item.name for item in screen],
                                                "selected": [tree_to_prefix(tree) for tree in initial]})

    policies = []
    for arm in ARMS:
        arm_config = replace(config, use_reinforce=arm == "on")
        destination = base / arm
        destination.mkdir(exist_ok=True)
        policy_file = destination / "policy.json"
        checkpoint = destination / "last.pt"
        if policy_file.exists():
            policy = read_json(policy_file)
            if policy["config"] != arm_config.to_dict() or policy["protocol"] != identity(manifest):
                raise ValueError(f"Policy belongs to a different run: {policy_file}")
            memo.update(torch.load(checkpoint, map_location="cpu", weights_only=False)["evaluator_cache"])
            policies.append(policy)
            continue

        start = time.perf_counter()
        evaluator = DynamicEvaluator(SETTINGS, DISPATCH, config.complexity_penalty, memo=memo)
        grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)
        trainer = GPRTTrainer(arm_config, evaluator=evaluator, grammar=grammar, initial_trees=initial)
        with (destination / "train.log").open("a", encoding="utf-8") as log, redirect_stdout(log):
            result = trainer.train(train, validation, seed=seed, output_dir=destination,
                                   split_manifest=split, resume=checkpoint if checkpoint.exists() else None)

        count = len(trainer.validated)
        if count != config.validation_candidates or not set(initial) <= trainer.validated:
            raise ValueError(f"Expected {config.validation_candidates} distinct validation trees: {destination}")
        if (result.logs[-1]["training_coverage"] != 1.0
                or evaluator.stats.validation_instance_requests != count * len(validation)):
            raise ValueError(f"Training coverage or validation budget mismatch: {destination}")
        edits = [edit for cycle in result.logs for edit in cycle["edits"]]
        updates = sum(cycle["online_steps"] for cycle in result.logs)
        if bool(updates) != (arm == "on"):
            raise ValueError(f"RL toggle did not take effect: {destination}")
        memo.update(evaluator.cache)
        policy = {
            "fold": fold, "seed": seed, "arm": arm, "config": arm_config.to_dict(),
            "protocol": identity(manifest), "tokens": tree_to_prefix(result.best_tree),
            "expression": tree_to_string(result.best_tree),
            "validation_fitness": result.best_validation_fitness._asdict(),
            "validation_customers": sum(item.customer_count for item in validation),
            "validation_trees": count, "stats": asdict(evaluator.stats),
            "cache_reused": evaluator.reused, "wall_seconds": time.perf_counter() - start,
            "edits": len(edits), "rl_updates": updates,
            "edits_with_more_deliveries_than_gp": sum(
                edit["child_fitness"][1] < cycle["gp_best_before_edits"][1]
                for cycle in result.logs for edit in cycle["edits"]),
        }
        write_json(policy_file, policy)
        policies.append(policy)
        print(f"fold={fold} seed={seed} arm={arm} minutes={policy['wall_seconds']/60:.2f} "
              f"reused={evaluator.reused} / {evaluator.stats.instance_evaluations}", flush=True)

    validate_policy_pair(policies, base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser, ("train", "test", "transfer"))
    parser.add_argument("--config", default="rl_margin", help="Built-in preset name or path to a standalone JSON file")
    parser.add_argument("--cache-source", type=Path)
    args = parser.parse_args()
    run_info = validate_run_arguments(parser, args)
    if args.stage != "train":
        replay(args.output, args.seeds, args.stage, args.workers, args.prefilter, sources=args.replay_source)
        return

    if args.prefilter:
        parser.error("--prefilter only applies to replay")

    config = GPRTConfig.load(args.config)
    if not (config.reserve_initial_validation and config.online_edit_lr
            and config.validation_interval == config.cycles):
        parser.error("Require a single final validation with reserved initial trees and an online editor")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {"seeds": args.seeds, "folds": list(FOLDS), "config_on": replace(config, use_reinforce=True).to_dict(),
                "config_off": replace(config, use_reinforce=False).to_dict(), "fleet": FLEET,
                "dispatch": asdict(DISPATCH), "test_primary": "on-time deliveries",
                "test_secondary": "weighted km (truck km + 0.25 * drone km)",
                "validation": f"{config.validation_candidates} distinct trees by training screening, fixed before replay"}
    if run_info.exists() and read_json(run_info) != protocol:
        parser.error("Existing protocol differs")
    write_json(run_info, protocol)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(train_pair, args.output, fold, seed, config, args.cache_source)
                for seed in args.seeds for fold in FOLDS]
        for future in as_completed(jobs):
            future.result()


if __name__ == "__main__":
    main()
