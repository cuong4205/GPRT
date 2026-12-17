"""Train GP/GPRT on dynamic CSV episodes and replay locked expressions."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

from dvrpsim_drone.benchmark import (
    DATA, INITIAL_TREES, ROOT, RULE_POOL, benchmark_manifest, evaluate, identity, write_json,
)
from dvrpsim_drone.data import Settings, layout_split, load_dataset
from dvrpsim_drone.evaluator import DynamicEvaluator
from dvrpsim_drone.simulator import SIMULATOR_VERSION, DispatchConfig
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.gp import run_gp_baseline
from gprt_vrptw.grammar import DRONE_FEATURES, Grammar, prefix_to_tree, tree_to_prefix, tree_to_string
from gprt_vrptw.splits import stratified_sample
from gprt_vrptw.trainer import GPRTTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "train", "validation", "test"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fleet", type=int, required=True, help="Truck count per instance")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--methods", nargs="+", choices=("gp", "gprt"), default=["gp", "gprt"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "dvrpsim_drone_additive.json",
                        help="Built-in preset name or path to a standalone JSON file")
    parser.add_argument("--hold-minutes", type=float, default=5.0)
    parser.add_argument("--drone-cost-ratio", type=float, default=0.25)
    parser.add_argument("--truck-only", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--depart-after-hold", action="store_true",
                        help="Depart after the hold even when the first customers are not ready")
    parser.add_argument("--insertion-gaps", type=int, default=DispatchConfig.gaps,
                        help="Maximum insertion gaps per route in the first pass")
    parser.add_argument("--retry-earlier-gaps", action="store_true",
                        help="Try earlier insertion positions when the usual positions all fail")
    parser.add_argument("--screen-initial-rules", action="store_true",
                        help="Seed both methods with rules selected on training instances")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-workers", type=int, default=1,
                        help="Number of policy replay processes for test or transfer")
    parser.add_argument("--trip-refinement-passes", type=int, default=0,
                        help="Post-commit distance improvement passes for validation or test")
    parser.add_argument("--resume", action="store_true", help="Continue GPRT from last.pt")
    args = parser.parse_args()
    if args.output is None and args.stage != "inspect":
        parser.error("--output is required for train, validation and test")
    if any(not math.isfinite(value) or value < 0
           for value in (args.hold_minutes, args.drone_cost_ratio)):
        parser.error("hold and drone cost ratio must be finite and nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        parser.error("seeds and methods must be unique")
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.eval_workers < 1:
        parser.error("--eval-workers must be positive")
    if args.insertion_gaps < 1:
        parser.error("--insertion-gaps must be positive")
    if args.trip_refinement_passes < 0 or (
        args.trip_refinement_passes and args.stage not in ("validation", "test")
    ):
        parser.error("--trip-refinement-passes applies to validation and test and must be nonnegative")
    if args.transfer and args.stage == "validation":
        parser.error("--transfer requires the test stage")
    if args.resume and (args.stage != "train" or args.methods != ["gprt"]):
        parser.error("--resume requires train --methods gprt")
    import torch
    torch.set_num_threads(args.threads)

    settings = Settings.read(args.data / "dvrptw-setting.txt")
    dispatch = DispatchConfig(hold_minutes=args.hold_minutes, gaps=args.insertion_gaps,
                              drone_enabled=not args.truck_only,
                              drone_cost_ratio=args.drone_cost_ratio,
                              wait_at_depot=not args.depart_after_hold,
                              retry_earlier_gaps=args.retry_earlier_gaps)
    instances = load_dataset(args.data, settings, args.fleet)
    split = layout_split(instances, args.fold)
    manifest = benchmark_manifest(
        instances, split, settings, dispatch, args.fleet, args.fold,
        screen_initial_rules=args.screen_initial_rules,
    )
    if args.stage == "inspect":
        print(json.dumps(Counter(split.values()), sort_keys=True))
        return

    output = args.output
    manifest_path = output / "benchmark.json"
    if args.stage == "train":
        if args.resume and not manifest_path.is_file():
            parser.error("--resume requires an existing benchmark manifest")
        output.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error("output directory belongs to another benchmark protocol")
        write_json(manifest_path, manifest)
        config = GPRTConfig.load(args.config)
        train = [item for item in instances if split[item.name] == "train"]
        validation = [item for item in instances if split[item.name] == "validation"]
        initial_trees = INITIAL_TREES
        rule_screening = None
        if args.screen_initial_rules:
            evaluator = DynamicEvaluator(settings, dispatch, config.complexity_penalty)
            grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)
            screen = stratified_sample(train, config.screening_train_size)
            ranked = sorted(
                (evaluator.fitness(tree, screen, phase="screening"), tree_to_string(tree), tree)
                for tree in RULE_POOL if grammar.validate_expression(tree_to_prefix(tree))
            )
            initial_trees = tuple(tree for _, _, tree in ranked[:len(INITIAL_TREES)])
            rule_screening = asdict(evaluator.stats)
            write_json(output / "initial_rule_screening.json", {
                "instances": [item.name for item in screen],
                "rules": [{"expression": name, "fitness": fitness._asdict()}
                          for fitness, name, _ in ranked],
                "selected": [tree_to_prefix(tree) for tree in initial_trees],
                "evaluation": rule_screening,
            })
        for seed in args.seeds:
            for method in args.methods:
                folder = output / method / str(seed)
                resume = folder / "last.pt" if args.resume else None
                if resume is None:
                    folder.mkdir(parents=True, exist_ok=False)
                elif not resume.is_file() or (folder / "policy.json").exists():
                    parser.error(f"Expected an unfinished GPRT run with a checkpoint: {folder}")
                evaluator = DynamicEvaluator(settings, dispatch, config.complexity_penalty)
                grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)
                if method == "gp":
                    tree, fitness = run_gp_baseline(train, validation, config, seed,
                                                       evaluator=evaluator, grammar=grammar,
                                                       initial_trees=initial_trees, progress=True)
                else:
                    trainer = GPRTTrainer(config, evaluator=evaluator, grammar=grammar,
                                          initial_trees=initial_trees)
                    result = trainer.train(train, validation, seed=seed, output_dir=folder,
                                           split_manifest=split, resume=resume)
                    tree, fitness = result.best_tree, result.best_validation_fitness
                if tree is None or fitness is None:
                    raise RuntimeError("Validation did not select a heuristic")
                (folder / "final_heuristic.txt").write_text(tree_to_string(tree) + "\n", encoding="utf-8")
                write_json(folder / "policy.json", {
                    "protocol": identity(manifest), "method": method, "seed": seed,
                    "tokens": tree_to_prefix(tree), "validation_fitness": fitness._asdict(),
                    "training": asdict(evaluator.stats), "config": config.to_dict(),
                    "initial_rule_screening": rule_screening,
                })
        return

    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("test data and dispatch rules must match training")
    part = "transfer" if args.transfer else args.stage
    test = [item for item in instances if split[item.name] == part]
    policies = [("greedy", None, None), ("edd", None, "slack"),
                ("trip_duration", None, "trip_duration")]
    for seed in args.seeds:
        for method in args.methods:
            policy = json.loads((output / method / str(seed) / "policy.json").read_text(encoding="utf-8"))
            if (policy["protocol"], policy["method"], policy["seed"]) != (identity(manifest), method, seed):
                raise ValueError("Policy identity does not match requested run")
            config = policy["config"]
            grammar = Grammar(config["max_tokens"], config["max_depth"], features=DRONE_FEATURES)
            if not grammar.validate_expression(policy["tokens"]):
                raise ValueError("Policy does not match the dynamic grammar")
            policies.append((method, seed, prefix_to_tree(policy["tokens"])))
    replay = partial(evaluate, instances=test, settings=settings, dispatch=dispatch,
                     refinement_passes=args.trip_refinement_passes)
    trees = [tree for _, _, tree in policies]
    if args.eval_workers == 1:
        replay_rows = [replay(tree) for tree in trees]
    else:
        unique_trees = list(dict.fromkeys(trees))
        with ProcessPoolExecutor(max_workers=min(args.eval_workers, len(unique_trees))) as pool:
            rows_by_tree = dict(zip(unique_trees, pool.map(replay, unique_trees), strict=True))
        replay_rows = [rows_by_tree[tree] for tree in trees]
    results = []
    for (method, seed, tree), rows in zip(policies, replay_rows, strict=True):
        result = {"method": method, "seed": seed, "rows": rows}
        if seed is not None:
            result["tokens"] = tree_to_prefix(tree)
        results.append(result)
    suffix = f"_refinement_{args.trip_refinement_passes}" if args.trip_refinement_passes else ""
    write_json(output / f"{part}{suffix}_results.json", results)


if __name__ == "__main__":
    main()
