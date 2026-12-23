"""Lock a fold-wise GPRT/GP study from validation, then audit and replay it."""

from __future__ import annotations

import argparse
import csv
import platform
import sys
from hashlib import sha256
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dvrpsim_drone.benchmark import ROOT, identity
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.grammar import DRONE_FEATURES, Grammar, tree_to_prefix
from scripts._drone_experiment import (
    FOLDS, benchmark, read_json, replay_dataset, replay_episodes, write_episode_csv,
)
from scripts.compare_drone_gp_gprt import GP_ARMS, arm_config, atomic_json, lock_json, run_fold
from scripts.summarize_drone_rl import aggregate, breakdown, grouped, paired_rows


RELEASE_CHALLENGES = {"release_earlier": [202612178301, "earlier"], "release_later": [202612178302, "later"]}


def fitness_key(fitness):
    return tuple(fitness[key] for key in ("infeasible_instances", "mean_unserved_fraction",
                                         "mean_normalized_distance", "mean_vehicles", "complexity"))


def validate_policy(path, fold, seed, arm, manifest, config):
    policy = read_json(path / "policy.json")
    if ((policy["fold"], policy["seed"], policy["arm"], policy["benchmark"])
            != (fold, seed, arm, identity(manifest)) or GPRTConfig(**policy["config"]) != config):
        raise ValueError(f"Unexpected policy identity: {path}")
    candidates = read_json(path / "validation.json")
    by_tree = {tuple(row["tokens"]): row["fitness"] for row in candidates}
    initial = {tuple(tokens) for tokens in read_json(path.parent / "initial_screening.json")["trees"]}
    validation_size = sum(item["split"] == "validation" for item in manifest["instances"].values())
    grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)

    if (len(by_tree) != len(candidates) or len(candidates) != config.validation_candidates
            or not initial <= by_tree.keys() or not all(map(grammar.validate_expression, by_tree))
            or policy["stats"]["validation_instance_requests"] != len(candidates) * validation_size
            or policy["validation_customers"] != 100 * validation_size
            or by_tree.get(tuple(policy["tokens"])) != policy["validation_fitness"]
            or fitness_key(policy["validation_fitness"]) != min(map(fitness_key, by_tree.values()))):
        raise ValueError(f"Validation selection failed audit: {path}")
    return policy


def plan_study(output, pilots, seeds, cycles):
    instances = list(replay_dataset().values())
    protocols = [read_json(pilot / "protocol.json") for pilot in pilots]
    tune_seeds = protocols[0]["seeds"]
    if set(tune_seeds) & set(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct confirmation seeds unused in tuning")
    code_paths = [*ROOT.joinpath("dvrpsim_drone").glob("*.py"), *ROOT.joinpath("gprt_vrptw").glob("*.py"),
                  ROOT / "scripts/compare_drone_gp_gprt.py", Path(__file__).resolve()]
    plan = {"seeds": seeds, "cycles": cycles, "tune_seeds": tune_seeds, "folds": {},
            "pilot_paths": [str(pilot.resolve()) for pilot in pilots],
            "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "code_sha256": {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
                                        for path in code_paths}},
            "selection": "For each fold and model family, maximize validation service over tuning seeds. "
                         "Break ties by weighted km, then predeclared arm order. Never pool other folds.",
            "primary": "100 customers; lower bound of paired 95% bootstrap for difference in on-time "
                       "rate must be above zero; no sign reversal after removing any one fold.",
            "transfer": "Replay identical frozen policies on every 200- and 400-customer instance.",
            "release_challenges": RELEASE_CHALLENGES,
            "portfolio": "As a secondary result, select one of the six trained policies per fold and family by "
                         "validation fitness, then by seed. Lock this choice before test.",
            "arm_order": ["gp", "gp_stress", "elite4", "elite2", "stress", "reference", "subtree", "larger",
                          "gp_archive", "elite2_archive"]}
    for fold in FOLDS:
        manifest, _ = benchmark(instances, fold)
        scores = {}
        budgets = {seed: set() for seed in tune_seeds}
        for pilot, protocol in zip(pilots, protocols, strict=True):
            if protocol["seeds"] != tune_seeds or fold not in protocol["folds"]:
                raise ValueError("Tuning rounds must share seeds and cover all folds")
            for arm, settings in protocol["configs"].items():
                if arm in scores:
                    raise ValueError(f"Duplicate tuning arm: {arm}")
                policies = [validate_policy(pilot / f"fold_{fold}" / str(seed) / arm, fold, seed, arm,
                                            manifest, GPRTConfig(**settings)) for seed in tune_seeds]
                for policy in policies:
                    budgets[policy["seed"]].add(tuple(policy["stats"][key] for key in
                                                       ("train_instance_requests", "validation_instance_requests")))
                scores[arm] = {
                    "on_time": sum(round((1 - policy["validation_fitness"]["mean_unserved_fraction"])
                                         * policy["validation_customers"]) for policy in policies),
                    "weighted_km_per_instance": 100 * sum(policy["validation_fitness"]["mean_normalized_distance"]
                                                          for policy in policies) / len(policies),
                    "policies": [identity(policy) for policy in policies],
                }
        if set(scores) != set(plan["arm_order"]):
            raise ValueError(f"Missing planned tuning arms for fold {fold}")
        if any(len(counts) != 1 for counts in budgets.values()):
            raise ValueError(f"Tuning arms used different train or validation budgets in fold {fold}")
        ranked = sorted(scores, key=lambda arm: (-scores[arm]["on_time"], scores[arm]["weighted_km_per_instance"],
                                                 plan["arm_order"].index(arm)))
        gp = next(arm for arm in ranked if arm in GP_ARMS)
        gprt = next(arm for arm in ranked if arm not in GP_ARMS)
        plan["folds"][str(fold)] = {"gp": gp, "gprt": gprt, "scores": scores,
                                    "configs": {arm: arm_config(arm, cycles).to_dict() for arm in (gp, gprt)}}
    output.mkdir(parents=True, exist_ok=True)
    lock_json(output / "selection_plan.json", plan)


def freeze(output):
    plan = read_json(output / "selection_plan.json")
    training_protocol = read_json(output / "protocol.json")
    if training_protocol.get("plan") != identity(plan):
        raise ValueError("Confirmation training must use the locked selection plan")
    instances = list(replay_dataset().values())
    policies = []
    for fold in FOLDS:
        manifest, split = benchmark(instances, fold)
        groups = {part: {item.sha256 for item in instances if split[item.name] == part}
                  for part in ("train", "validation", "test", "transfer")}
        if any(groups[a] & groups[b] for a in groups for b in groups if a != b):
            raise ValueError(f"Data overlaps in fold {fold}")
        choice = plan["folds"][str(fold)]
        for seed in plan["seeds"]:
            pair = []
            for family in ("gp", "gprt"):
                name = choice[family]
                folder = output / f"fold_{fold}" / str(seed) / name
                config = GPRTConfig(**choice["configs"][name])
                policy = validate_policy(folder, fold, seed, name, manifest, config)
                if family == "gprt":
                    state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
                    if (state["split"] != split or state["training_step"] != plan["cycles"]
                            or tree_to_prefix(state["best_validation_heuristic"]) != policy["tokens"]
                            or state["best_validation_fitness"]._asdict() != policy["validation_fitness"]):
                        raise ValueError(f"Policy and final checkpoint differ: {folder}")
                pair.append({**policy, "family": family})
            for key in ("train_instance_requests", "validation_instance_requests"):
                if pair[0]["stats"][key] != pair[1]["stats"][key]:
                    raise ValueError(f"GP and GPRT used different {key}, fold={fold} seed={seed}")
            policies.extend(pair)
    deployment = []
    for _, group in sorted(grouped(policies, "fold", "family").items()):
        winner = min(group, key=lambda policy: (fitness_key(policy["validation_fitness"]), policy["seed"]))
        deployment.append({field: winner[field] for field in ("fold", "family", "seed", "arm", "tokens")})
    lock_json(output / "locked_policies.json", {"plan": identity(plan), "policies": policies,
                                               "deployment_portfolio": deployment})


def replay(output, part, workers, prefilter):
    locked = read_json(output / "locked_policies.json")
    plan = read_json(output / "selection_plan.json")
    if locked["plan"] != identity(plan):
        raise ValueError("The selection plan changed after the policies were locked")
    instances = replay_dataset()
    policies = locked["policies"]
    benchmarks = {fold: benchmark(list(instances.values()), fold) for fold in FOLDS}
    scenario = plan["release_challenges"].get(part)
    split_part = "test" if scenario else part
    names_by_tree = {}
    for policy in policies:
        manifest, split = benchmarks[policy["fold"]]
        if policy["benchmark"] != identity(manifest):
            raise ValueError(f"The benchmark changed after the policies for fold {policy['fold']} were locked")
        names = {name for name, role in split.items() if role == split_part}
        names_by_tree.setdefault(tuple(policy["tokens"]), set()).update(names)
    phase = f"{part}_prefilter" if prefilter else part
    rows_by_tree = replay_episodes(names_by_tree, workers, prefilter, scenario,
                                   checkpoint_dir=output / f"{phase}_chunks", audit=True)
    rows = []
    for policy in policies:
        tree_rows = rows_by_tree[tuple(policy["tokens"])]
        selected = [tree_rows[name] for name, split in benchmarks[policy["fold"]][1].items() if split == split_part]
        if part == "validation":
            customers = sum(row["customers"] for row in selected)
            missing = sum(row["unserved"] for row in selected)
            km_per_customer = sum(row["weighted_km"] for row in selected) / customers
            fitness = policy["validation_fitness"]
            if (round(fitness["mean_unserved_fraction"] * customers) != missing
                    or abs(km_per_customer - fitness["mean_normalized_distance"]) > 1e-9):
                raise ValueError(f"Independent validation disagrees: {policy['fold']}, {policy['seed']}")
        for row in selected:
            if (not row["audited_trace_sha256"] or row["customers"] != row["on_time"] + row["unserved"]
                    or row["vehicles"] > 10
                    or abs(row["weighted_km"] - row["truck_km"] - 0.25 * row["drone_km"]) > 1e-8):
                raise ValueError(f"Invalid replay totals: {row['instance']}")
            rows.append({"fold": policy["fold"], "seed": policy["seed"],
                         "arm": "off" if policy["family"] == "gp" else "on", "variant": policy["arm"],
                         "expression": policy["expression"], **row})
    write_episode_csv(output / f"{phase}_episodes.csv", rows)


def portfolio_result(path, selected):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            fold = int(row["fold"])
            if int(row["seed"]) == selected[fold, row["arm"]]:
                rows.setdefault((fold, row["instance"]), {})[row["arm"]] = row
    pairs = []
    for (_, name), arms in rows.items():
        gp, gprt = arms["off"], arms["on"]
        pairs.append({"instance": name, "customers": int(gp["customers"]), "off": int(gp["on_time"]),
                      "on": int(gprt["on_time"]), "off_km": float(gp["weighted_km"]),
                      "on_km": float(gprt["weighted_km"]),
                      "same_customers": gp["served_ids_sha256"] == gprt["served_ids_sha256"]})
    return {str(size): aggregate(group) for (size,), group in grouped(pairs, "customers").items()}


def summarize(output):
    plan = read_json(output / "selection_plan.json")
    locked = read_json(output / "locked_policies.json")
    selected = {(policy["fold"], "off" if policy["family"] == "gp" else "on"): policy["seed"]
                for policy in locked["deployment_portfolio"]}
    summary = {"deployment_portfolio": {}}
    for phase in ("validation", "test", "transfer", *RELEASE_CHALLENGES):
        path = output / f"{phase}_episodes.csv"
        if not path.is_file():
            continue
        summary["deployment_portfolio"][phase] = portfolio_result(path, selected)
        rows = list(paired_rows(path, phase != "transfer"))
        for (size,), group in grouped(rows, "customers").items():
            expected = (60 * len(FOLDS) if phase == "transfer" else 56) * len(plan["seeds"])
            if len(group) != expected:
                raise ValueError(f"Wrong number of pairs at {phase}/{size}: {len(group)} != {expected}")
            summary[f"{phase}_{size}"] = breakdown(group)
    primary = summary.get("test_100")
    summary["primary_superiority"] = bool(primary
        and primary["conditional_bootstrap_95"]["on_time_delta_pp"][0] > 0
        and all(row["delta"] > 0 for row in primary["leave_one_fold_out"]))
    summary["complete_replay"] = {"validation_100", "test_100", "transfer_200", "transfer_400"} <= summary.keys()
    summary["cold_repeat_complete"] = (output / "cold_repeat.json").is_file()
    summary["full_verification_complete"] = summary["complete_replay"] and summary["cold_repeat_complete"]
    summary["verified_gprt_over_gp_at_100"] = summary["primary_superiority"] and summary["full_verification_complete"]
    policies = locked["policies"]
    summary["training_budget"] = {}
    for family in ("gp", "gprt"):
        subset = [policy for policy in policies if policy["family"] == family]
        summary["training_budget"][family] = {
            field: sum(policy["stats"][field] for policy in subset)
            for field in ("train_instance_requests", "validation_instance_requests", "screening_instance_requests",
                          "diagnostic_instance_requests", "instance_evaluations")
        }
    summary["gprt_neural_winners"] = sum(policy.get("selected_was_neural_sample", False)
                                         for policy in policies if policy["family"] == "gprt")
    summary["gprt_neural_winners_outside_initial_rules"] = sum(
        policy.get("selected_was_neural_sample", False) and policy["expression"] not in policy.get("first_rules", [])
        for policy in policies if policy["family"] == "gprt"
    )
    atomic_json(output / "summary.json", summary)


def reproduce_policy(output, original):
    fold, seed, name = (original[field] for field in ("fold", "seed", "arm"))
    config = GPRTConfig(**original["config"])
    target = output / "cold_repeat"
    run_fold(target, fold, seed, {name: config}, None, ())
    relative = Path(f"fold_{fold}") / str(seed) / name
    repeated = read_json(target / relative / "policy.json")
    for key in ("tokens", "validation_fitness", "config", "benchmark"):
        if repeated[key] != original[key]:
            raise ValueError(f"Cold repetition changed {relative} {key}")
    for key in ("train_instance_requests", "validation_instance_requests"):
        if repeated["stats"][key] != original["stats"][key]:
            raise ValueError(f"Cold repetition changed {relative} {key}")
    if read_json(target / relative / "validation.json") != read_json(output / relative / "validation.json"):
        raise ValueError(f"Cold repetition changed {relative} validation candidates")
    if original["family"] == "gprt":
        observed = torch.load(target / relative / "last.pt", map_location="cpu", weights_only=False)["model"]
        expected = torch.load(output / relative / "last.pt", map_location="cpu", weights_only=False)["model"]
        if observed.keys() != expected.keys() or any(not torch.equal(observed[key], expected[key])
                                                     for key in observed):
            raise ValueError(f"Cold repetition changed {relative} final Transformer weights")
    return {"expression": repeated["expression"], "validation_matches": True}


def reproduce(output):
    plan = read_json(output / "selection_plan.json")
    locked = read_json(output / "locked_policies.json")
    if locked["plan"] != identity(plan):
        raise ValueError("The selection plan changed after the policies were locked")
    fold, seed = FOLDS[0], plan["seeds"][0]
    result = {policy["family"]: reproduce_policy(output, policy) for policy in locked["policies"]
              if (policy["fold"], policy["seed"]) == (fold, seed)}
    if result.keys() != {"gp", "gprt"}:
        raise ValueError("The reproduction pair is incomplete")
    atomic_json(output / "cold_repeat.json", {"fold": fold, "seed": seed, "arms": result})
    if (output / "transfer_episodes.csv").is_file():
        summarize(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "freeze", "validation", "test", "transfer", "summary", "reproduce",
                                          *RELEASE_CHALLENGES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, action="append", default=[])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(85, 91)))
    parser.add_argument("--cycles", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prefilter", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "plan":
        plan_study(args.output, args.pilot, args.seeds, args.cycles)
    elif args.stage == "freeze":
        freeze(args.output)
    elif args.stage == "summary":
        summarize(args.output)
    elif args.stage == "reproduce":
        reproduce(args.output)
    else:
        replay(args.output, args.stage, args.workers, args.prefilter)


if __name__ == "__main__":
    main()
