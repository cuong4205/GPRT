"""Shared protocol, cache checks and replay for paired RL experiments."""

from __future__ import annotations

import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import chain
from pathlib import Path

from dvrpsim_drone.benchmark import DATA, benchmark_manifest, evaluate, identity, write_json
from dvrpsim_drone.data import Settings, layout_split, load_dataset
from dvrpsim_drone.simulator import SIMULATOR_VERSION, DispatchConfig
from gprt_vrptw.grammar import prefix_to_tree


ARMS = ("off", "on")
FOLDS = (0, 1, 2, 3)
SETTINGS = Settings.read(DATA / "dvrptw-setting.txt")
DISPATCH = DispatchConfig(gaps=5, retry_earlier_gaps=True)
FLEET = 10
RELEASE_SCENARIOS = ((2026121801, "earlier"), (2026121802, "later"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def add_run_arguments(parser, stages):
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prefilter", action="store_true", help="Skip infeasible insertions early during replay")
    parser.add_argument("--replay-source", type=Path, action="append", default=[])


def validate_run_arguments(parser, args):
    if len(set(args.seeds)) != len(args.seeds) or args.workers < 1:
        parser.error("Use distinct seeds and at least one worker")
    run_info = args.output / "protocol.json"
    if args.stage != "train" and read_json(run_info)["seeds"] != args.seeds:
        parser.error("Replay must use the predeclared set of seeds")
    return run_info


def validate_policy_pair(pair, location):
    off, on = pair
    if off["config"]["use_reinforce"] or {**off["config"], "use_reinforce": True} != on["config"]:
        raise ValueError(f"Expected a matched RL toggle: {location}")
    for key in ("train_instance_requests", "validation_instance_requests"):
        if off["stats"][key] != on["stats"][key]:
            raise ValueError(f"Unequal paired budget for {key}: {location}")
    if off["validation_trees"] != on["validation_trees"]:
        raise ValueError(f"Unequal validation candidate counts: {location}")


def write_episode_csv(target, rows):
    rows = iter(rows)
    first = next(rows)
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerows(chain((first,), rows))
    temporary.replace(target)


def benchmark(instances, fold):
    split = layout_split(instances, fold)
    manifest = benchmark_manifest(instances, split, SETTINGS, DISPATCH, FLEET, fold, screen_initial_rules=True)
    return manifest, split


def source_memo(source, fold, manifest, split, runtime, allowed):
    import torch

    memo = {}
    directory = source / f"fold_{fold}"
    for checkpoint in sorted(directory.glob("*/*/last.pt")):
        if read_json(checkpoint.parent.parent / "benchmark.json") != manifest:
            raise ValueError(f"Mismatched cache benchmark: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["routing_runtime"] != runtime or state["split"] != split:
            raise ValueError(f"Mismatched cache protocol: {checkpoint}")
        for key, episode in state["evaluator_cache"].items():
            if key[1] not in allowed:
                raise ValueError(f"Episode outside train and validation: {checkpoint}")
            memo[key] = episode
    return memo


@lru_cache(maxsize=1)
def replay_dataset():
    return {item.name: item for item in load_dataset(DATA, SETTINGS, FLEET)}


def shift_release(instance, scenario):
    seed, direction = scenario
    rng = random.Random(f"{instance.sha256}:{seed}")
    releases = [0.0]
    for customer, release in zip(instance.customers[1:], instance.release[1:], strict=True):
        fraction = rng.uniform(0.20, 0.60)
        if direction == "earlier":
            altered = release * (1 - fraction)
        else:
            altered = release + fraction * (customer.ready_time - release)
        releases.append(altered if release > 0 else release)
    return replace(instance, release=tuple(releases), sha256=identity((instance.sha256, releases)))


@lru_cache(maxsize=128)
def geometry_case(name, seed, span_fraction):
    from dvrpsim_drone.data import perturb_geometry

    return perturb_geometry(replay_dataset()[name], seed, span_fraction)


def replay_group(tokens, names, prefilter, scenario=None, audit=False):
    model_class = None
    if prefilter:
        from scripts._insertion_prefilter import PrefilteredDroneModel

        model_class = PrefilteredDroneModel
    data = replay_dataset()
    if isinstance(scenario, dict) and scenario.get("kind") == "geometry-jitter-v1":
        instances = [geometry_case(name, scenario["seed"], scenario["span_fraction"]) for name in names]
    elif scenario is not None:
        instances = [shift_release(data[name], scenario) for name in names]
    else:
        instances = [data[name] for name in names]
    return evaluate(prefix_to_tree(tokens), instances, SETTINGS, DISPATCH, model_class=model_class, audit=audit)


def replay_episodes(names_by_tree, workers, prefilter, scenario=None, checkpoint_dir=None, prior_dirs=(), *,
                    audit=False):
    rows_by_tree = {}
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        data = replay_dataset()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for tokens, names in names_by_tree.items():
            ordered = sorted(names)
            for start in range(0, len(ordered), 8):
                batch = ordered[start:start + 8]
                checkpoint = None
                if checkpoint_dir is not None:
                    identity_data = [tokens, [(name, data[name].sha256) for name in batch], FLEET,
                                     asdict(SETTINGS), asdict(DISPATCH), SIMULATOR_VERSION, scenario, prefilter]
                    if audit:
                        identity_data.append("trace-audit-v1")
                    key = identity(identity_data)
                    checkpoint = checkpoint_dir / f"{key}.json"
                    existing = next((folder / checkpoint.name for folder in (checkpoint_dir, *prior_dirs)
                                     if (folder / checkpoint.name).is_file()), None)
                    if existing is not None:
                        rows_by_tree.setdefault(tokens, {}).update(
                            (row["instance"], row) for row in read_json(existing))
                        continue
                future = pool.submit(replay_group, tokens, batch, prefilter, scenario, audit)
                futures[future] = (tokens, checkpoint)
        for future in as_completed(futures):
            tokens, checkpoint = futures[future]
            rows = future.result()
            rows_by_tree.setdefault(tokens, {}).update((row["instance"], row) for row in rows)
            if checkpoint is not None:
                temporary = checkpoint.with_suffix(".tmp")
                write_json(temporary, rows)
                temporary.replace(checkpoint)
    return rows_by_tree


def prior_replays(sources, manifests, names_by_tree, stage):
    matched = {}
    for source in sources:
        for path in sorted(source.glob(f"fold_*/replay/{stage}_results.json")):
            manifest = read_json(path.parent / "benchmark.json")
            if manifest not in manifests:
                raise ValueError(f"Mismatched replay benchmark: {path}")
            names = {name for name, info in manifest["instances"].items() if info["split"] == stage}
            for policy in read_json(path):
                if "tokens" not in policy:
                    continue
                tokens = tuple(policy["tokens"])
                if tokens not in names_by_tree:
                    continue
                if {row["instance"] for row in policy["rows"]} != names:
                    raise ValueError(f"Incomplete replay for {tokens}: {path}")
                for row in policy["rows"]:
                    if row["instance"] not in names_by_tree[tokens]:
                        continue
                    table = matched.setdefault(tokens, {})
                    previous = table.setdefault(row["instance"], row)
                    if any(previous.get(key) != row[key] for key in row if key != "decision_p95_seconds"):
                        raise ValueError(f"Prior replays disagree for {row['instance']}: {path}")
    return matched


def replay(output, seeds, stage, workers, prefilter=False, *, policy_file="policy.json", artifact=None,
           sources=(), scenario=None):
    artifact = artifact or stage
    if scenario is not None and sources:
        raise ValueError("Altered releases require fresh replay")
    instances = load_dataset(DATA, SETTINGS, FLEET)
    policies = []
    names_by_tree = {}
    manifests = []
    for fold in FOLDS:
        manifest, split = benchmark(instances, fold)
        manifests.append(manifest)
        names = [item.name for item in instances if split[item.name] == stage]
        hashes = {manifest["instances"][name]["sha256"] for name in names}
        if hashes & {item.sha256 for item in instances if split[item.name] in {"train", "validation"}}:
            raise ValueError("A replay instance was used for training or validation")
        for seed in seeds:
            pair = []
            for arm in ARMS:
                path = output / f"fold_{fold}" / str(seed) / arm / policy_file
                policy = read_json(path)
                if (policy["protocol"], policy["fold"], policy["seed"], policy["arm"]) != (
                    identity(manifest), fold, seed, arm
                ):
                    raise ValueError(f"Policy identity changed: {path}")
                key = tuple(policy["tokens"])
                pair.append(policy)
                names_by_tree.setdefault(key, set()).update(names)
                policies.append((policy, key, names))
            if policy_file == "policy.json":
                validate_policy_pair(pair, f"fold {fold}, seed {seed}")
    write_json(output / f"{artifact}_locked_policies.json", [policy for policy, _, _ in policies])

    rows_by_tree = prior_replays(sources, manifests, names_by_tree, stage)
    missing = {tokens: names - rows_by_tree.get(tokens, {}).keys() for tokens, names in names_by_tree.items()}
    write_json(output / f"{artifact}_replay_info.json", {
        "unique_tree_instances": sum(map(len, names_by_tree.values())),
        "replayed": sum(map(len, missing.values())), "reused": sum(map(len, rows_by_tree.values())),
        "sources": [str(source.resolve()) for source in sources], "prefilter": prefilter, "scenario": scenario,
    })
    chunks = f"{artifact}_chunks"
    for tokens, rows in replay_episodes(missing, workers, prefilter, scenario, output / chunks,
                                        tuple(source / chunks for source in sources)).items():
        rows_by_tree.setdefault(tokens, {}).update(rows)
    rows = ({"fold": policy["fold"], "seed": policy["seed"], "arm": policy["arm"],
             "expression": policy["expression"], **rows_by_tree[tokens][name]}
            for policy, tokens, names in policies for name in names)
    write_episode_csv(output / f"{artifact}_episodes.csv", rows)
