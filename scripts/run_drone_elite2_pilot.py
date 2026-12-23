"""Train GP and elite2, then select heuristics using only pilot validation data."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dvrpsim_drone.benchmark import identity
from gprt_vrptw.grammar import prefix_to_tree, tree_to_string
from gprt_vrptw.splits import stratified_sample
from scripts._drone_experiment import benchmark, read_json, replay_dataset, replay_episodes
from scripts.compare_drone_gp_gprt import arm_config, exclusive_training, lock_json, run_fold
from scripts.verify_drone_gp_gprt import fitness_key, validate_policy


FOLDS = (1, 2)
SEEDS = (101, 102)
ARMS = ("gp", "elite2")
CYCLES = 16
SCREEN_SIZE = 12
RELEASE_SCENARIOS = ((202612230501, "later"), (202612230502, "later"))


def pilot_configs():
    return {arm: replace(arm_config(arm, CYCLES), screening_train_size=SCREEN_SIZE) for arm in ARMS}


def validation_finalists(candidates):
    """Retain every tree tied for best service on the original validation split."""
    best = min(fitness_key(row["fitness"])[:2] for row in candidates)
    return [row for row in candidates if fitness_key(row["fitness"])[:2] == best]


def finalist_key(candidate):
    return (-sum(candidate["delayed_release_on_time"]), *fitness_key(candidate["fitness"])[2:],
            tuple(candidate["tokens"]))


def train_pilot(output, configs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for fold in FOLDS:
            for seed in SEEDS:
                directory = output / f"fold_{fold}" / str(seed)
                if all((directory / arm / "policy.json").is_file() for arm in ARMS):
                    print(f"Fold {fold}, seed {seed}: using saved training results", flush=True)
                    continue
                print(f"Fold {fold}, seed {seed}: queued GP and elite2", flush=True)
                jobs[pool.submit(run_fold, output, fold, seed, configs, None, ())] = (fold, seed)
        for future in as_completed(jobs):
            future.result()
            fold, seed = jobs[future]
            print(f"Fold {fold}, seed {seed}: GP and elite2 training complete", flush=True)


def select_policies(output, configs, workers):
    dataset = list(replay_dataset().values())
    runs = []
    names_by_tree = defaultdict(set)
    for fold in FOLDS:
        manifest, split = benchmark(dataset, fold)
        train = [item for item in dataset if split[item.name] == "train"]
        screen_names = [item.name for item in stratified_sample(train, SCREEN_SIZE)]
        validation_names = {name for name, part in split.items() if part == "validation"}
        for seed in SEEDS:
            directory = output / f"fold_{fold}" / str(seed)
            screening = read_json(directory / "initial_screening.json")
            if (screening["instances"] != screen_names or len(screen_names) != SCREEN_SIZE
                    or len({tuple(tokens) for tokens in screening["trees"]}) != 4):
                raise ValueError(f"Unexpected training screen: {directory}")
            policies = [validate_policy(directory / arm, fold, seed, arm, manifest, configs[arm]) for arm in ARMS]
            for key in ("train_instance_requests", "validation_instance_requests"):
                if policies[0]["stats"][key] != policies[1]["stats"][key]:
                    raise ValueError(f"Unequal paired budget for {key}: {directory}")
            for policy in policies:
                candidates = read_json(directory / policy["arm"] / "validation.json")
                finalists = validation_finalists(candidates)
                for row in finalists:
                    names_by_tree[tuple(row["tokens"])].update(validation_names)
                runs.append((policy, validation_names, finalists))

    replays = []
    for release_seed, direction in RELEASE_SCENARIOS:
        print(f"Replaying validation finalists with delayed releases, seed {release_seed}", flush=True)
        replays.append(replay_episodes(
            names_by_tree, workers, False, (release_seed, direction),
            checkpoint_dir=output / "validation_replays" / str(release_seed), audit=True,
        ))

    selected = []
    for policy, names, finalists in runs:
        for candidate in finalists:
            tokens = tuple(candidate["tokens"])
            candidate["delayed_release_on_time"] = [
                sum(replay[tokens][name]["on_time"] for name in names) for replay in replays
            ]
        ranked = sorted(finalists, key=finalist_key)
        winner = ranked[0]
        customers = policy["validation_customers"]
        result = {
            "fold": policy["fold"], "seed": policy["seed"], "arm": policy["arm"],
            "benchmark": policy["benchmark"], "tokens": winner["tokens"],
            "expression": tree_to_string(prefix_to_tree(winner["tokens"])),
            "validation_customers": customers,
            "validation_on_time": round(customers * (1 - winner["fitness"]["mean_unserved_fraction"])),
            "validation_fitness": winner["fitness"],
            "delayed_release_on_time": winner["delayed_release_on_time"],
            "validation_finalists": len(finalists),
            "original_winner_tokens": policy["tokens"], "stats": policy["stats"],
        }
        directory = output / f"fold_{policy['fold']}" / str(policy["seed"]) / policy["arm"]
        lock_json(directory / "validation_selection.json", {"selected": result, "finalists": ranked})
        selected.append(result)
    return selected


def summarize(policies):
    lookup = {(p["fold"], p["seed"], p["arm"]): p for p in policies}
    paired = []
    for fold in FOLDS:
        for seed in SEEDS:
            gp, elite = (lookup[fold, seed, arm] for arm in ARMS)
            paired.append({
                "fold": fold, "seed": seed, "customers": gp["validation_customers"],
                "gp_on_time": gp["validation_on_time"], "elite2_on_time": elite["validation_on_time"],
                "elite2_minus_gp_on_time": elite["validation_on_time"] - gp["validation_on_time"],
                "gp_delayed_release_on_time": gp["delayed_release_on_time"],
                "elite2_delayed_release_on_time": elite["delayed_release_on_time"],
                "gp_weighted_km_per_instance": 100 * gp["validation_fitness"]["mean_normalized_distance"],
                "elite2_weighted_km_per_instance": 100 * elite["validation_fitness"]["mean_normalized_distance"],
            })
    overall = {key: sum(row[key] for row in paired) for key in (
        "customers", "gp_on_time", "elite2_on_time", "elite2_minus_gp_on_time",
    )}
    overall["elite2_minus_gp_pp"] = 100 * overall["elite2_minus_gp_on_time"] / overall["customers"]
    return {"pairs": paired, "overall": overall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    configs = pilot_configs()
    protocol = {
        "folds": list(FOLDS), "seeds": list(SEEDS), "configs": {arm: c.to_dict() for arm, c in configs.items()},
        "release_scenarios": [list(scenario) for scenario in RELEASE_SCENARIOS],
        "selection_order": ["original_validation_on_time", "delayed_release_on_time", "original_weighted_km"],
    }
    with exclusive_training(output):
        lock_json(output / "protocol.json", protocol)
        train_pilot(output, configs, args.workers)
        policies = select_policies(output, configs, args.workers)
        lock_json(output / "selected_policies.json", {"protocol": identity(protocol), "policies": policies})
        summary = summarize(policies)
        lock_json(output / "summary.json", summary)
    overall = summary["overall"]
    print(f"Original validation: GP {overall['gp_on_time']}/{overall['customers']}, "
          f"elite2 {overall['elite2_on_time']}/{overall['customers']} "
          f"({overall['elite2_minus_gp_pp']:+.3f} percentage points).", flush=True)


if __name__ == "__main__":
    main()
