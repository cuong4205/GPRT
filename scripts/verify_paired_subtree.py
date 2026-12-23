"""Evaluate paired subtree search on the benchmark and a sealed spatial challenge."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dvrpsim_drone.benchmark import identity
from dvrpsim_drone.data import perturb_geometry
from gprt_vrptw.config import GPRTConfig
from scripts._drone_experiment import FOLDS, benchmark, read_json, replay_dataset, replay_episodes, write_episode_csv
from scripts.compare_drone_gp_gprt import arm_config, atomic_json, lock_json
from scripts.verify_drone_gp_gprt import reproduce_policy, validate_policy


NEW_ARMS = {"gp": ("gp_paired_subtree",), "gprt": ("gprt_paired_subtree", "gprt_paired_margin")}
RADII = {100: (0.03, 0.03, 0.03, 0.06, 0.06, 0.06), 200: (0.03, 0.06), 400: (0.03, 0.06)}


def geometry_manifest():
    data = replay_dataset()
    variants = {}
    for size, fractions in RADII.items():
        cases = [instance for instance in data.values() if instance.customer_count == size]
        scenarios = []
        for index, fraction in enumerate(fractions):
            scenario = {"kind": "geometry-jitter-v1", "seed": 261218000 + size * 10 + index,
                        "span_fraction": fraction}
            hashes = {}
            for case in cases:
                perturbed = perturb_geometry(case, scenario["seed"], fraction)
                if perturbed.layout == case.layout or perturbed.sha256 == case.sha256:
                    raise ValueError(f"Case geometry did not change: {case.name}")
                hashes[case.name] = {"base": case.sha256, "synthetic": perturbed.sha256}
            scenarios.append({"settings": scenario, "instances": hashes})
        variants[str(size)] = scenarios
    return {"scope": "Synthetic changes in coordinates of held-out instances, conditional on their base layouts.",
            "primary": "At 100 customers, lower bound of the paired 95% bootstrap of the on-time-rate difference "
                       "above zero and a positive difference after excluding each fold.",
            "bootstrap_seed": 261218329, "bootstrap_draws": 10000, "variants": variants}


def prepare(output, pilot, previous):
    geometry = read_json(output / "geometry_protocol.json")
    if geometry != geometry_manifest():
        raise ValueError("Sealed geometry cases changed before policy selection")
    earlier = read_json(previous / "selection_plan.json")
    new = read_json(pilot / "protocol.json")
    if new["seeds"] != earlier["tune_seeds"] or set(new["folds"]) != set(FOLDS):
        raise ValueError("The paired subtree pilot must use the same validation seeds and folds")
    previous_pilot = {}
    for path in map(Path, earlier["pilot_paths"]):
        for arm in read_json(path / "protocol.json")["configs"]:
            previous_pilot[arm] = path
    result = {"seeds": earlier["seeds"], "tune_seeds": new["seeds"], "cycles": 32,
              "release_challenges": {}, "geometry_protocol": identity(geometry), "folds": {},
              "selection": "For each fold retain the previous validation winner unless a paired-subtree variant "
                           "wins on total validation deliveries, then weighted km, on both tuning seeds combined."}
    cohorts_to_copy = []
    for fold in FOLDS:
        manifest, _ = benchmark(list(replay_dataset().values()), fold)
        anchor = earlier["folds"][str(fold)]
        selected = {"configs": {}, "tuning": {}}
        budgets = defaultdict(set)
        for family, challengers in NEW_ARMS.items():
            control = anchor[family]
            ranks = []
            for index, arm in enumerate((control, *challengers)):
                src = previous_pilot[arm] if index == 0 else pilot
                config = GPRTConfig(**read_json(src / "protocol.json")["configs"][arm])
                policies = [validate_policy(src / f"fold_{fold}" / str(seed) / arm, fold, seed, arm, manifest, config)
                            for seed in new["seeds"]]
                for policy in policies:
                    budgets[policy["seed"]].add(tuple(policy["stats"][field] for field in
                                                       ("train_instance_requests", "validation_instance_requests")))
                delivered = sum(round((1 - p["validation_fitness"]["mean_unserved_fraction"])
                                      * p["validation_customers"]) for p in policies)
                km = sum(p["validation_fitness"]["mean_normalized_distance"] * p["validation_customers"]
                         for p in policies)
                ranks.append((-delivered, km, index, arm))
                selected["tuning"][arm] = {"on_time": delivered, "weighted_km": km,
                                            "policy_digests": [identity(p) for p in policies]}
            winner = min(ranks)[-1]
            selected[family] = winner
            if winner == control:
                selected["configs"][winner] = anchor["configs"][winner]
                cohorts_to_copy.extend((fold, seed, winner) for seed in earlier["seeds"])
            else:
                selected["configs"][winner] = arm_config(winner, result["cycles"]).to_dict()
        if any(len(values) != 1 for values in budgets.values()):
            raise ValueError(f"Validation selection budgets differ at fold {fold}: {dict(budgets)}")
        result["folds"][str(fold)] = selected
    destination = output / "confirmation"
    destination.mkdir(parents=True, exist_ok=True)
    lock_json(destination / "selection_plan.json", result)
    for fold, seed, arm in cohorts_to_copy:
        relative = Path(f"fold_{fold}") / str(seed)
        src, dst = previous / relative, destination / relative
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("benchmark.json", "initial_screening.json"):
            lock_json(dst / name, read_json(src / name))
        if not (dst / arm).exists():
            shutil.copytree(src / arm, dst / arm)
        if fold == FOLDS[0] and seed == earlier["seeds"][0]:
            cold_source = previous / "cold_repeat" / relative
            if (cold_source / arm / "policy.json").is_file():
                cold_target = destination / "cold_repeat" / relative
                cold_target.mkdir(parents=True, exist_ok=True)
                for name in ("benchmark.json", "initial_screening.json"):
                    lock_json(cold_target / name, read_json(cold_source / name))
                if not (cold_target / arm).exists():
                    shutil.copytree(cold_source / arm, cold_target / arm)
    return result


def spatial_statistics(pairs, size, geometry):
    torch.set_num_threads(1)
    grouped: dict[tuple[int, int, str, int], dict[str, dict]] = defaultdict(dict)
    train_seeds = sorted({row["seed"] for row in pairs})
    for row in pairs:
        key = (row["scenario"], row["fold"], row["instance"], row["seed"])
        if row["family"] in grouped[key] or len(row["audited_trace_sha256"]) != 64:
            raise ValueError(f"Missing audit or duplicate case/seed pair: {key}")
        grouped[key][row["family"]] = row
    expected = (56 if size == 100 else 60 * len(FOLDS)) * len(train_seeds) * len(RADII[size])
    if len(grouped) != expected:
        raise ValueError(f"Wrong number of {size}-customer pairs: {len(grouped)} != {expected}")
    by_fold = defaultdict(int)
    sources = defaultdict(lambda: torch.zeros(4, dtype=torch.float64))
    overall = torch.zeros(4, dtype=torch.float64)
    off_service = on_service = 0
    for (scenario, fold, name, seed), policy in grouped.items():
        gp, gprt = policy["gp"], policy["gprt"]
        if gp["customers"] != size or gprt["customers"] != size or gp["geometry"] != gprt["geometry"]:
            raise ValueError(f"Unmatched synthetic geometry: {name}, {scenario}")
        delta = gprt["on_time"] - gp["on_time"]
        off_service += gp["on_time"]
        on_service += gprt["on_time"]
        by_fold[fold] += delta
        values = torch.tensor([delta, size, gp["weighted_km"], gprt["weighted_km"]], dtype=torch.float64)
        # Transfer uses the same base cases for all folds, so preserve that pairing.
        sources[scenario, fold if size == 100 else 0, name, seed] += values
        overall += values
    draws = geometry["bootstrap_draws"]
    rng = torch.Generator().manual_seed(geometry["bootstrap_seed"])

    def weights(count):
        sampled = torch.randint(count, (draws, count), generator=rng)
        return torch.zeros((draws, count), dtype=torch.float64).scatter_add_(
            1, sampled, torch.ones((draws, count), dtype=torch.float64))

    seed_weights = weights(len(train_seeds))
    radii = sorted(set(RADII[size]))
    strata = [[index for index, radius in enumerate(RADII[size]) if radius == r] for r in radii]
    scenarios_per_stratum = [(indexes, weights(len(indexes))) for indexes in strata]
    totals = torch.zeros((draws, 4), dtype=torch.float64)
    for block in (FOLDS if size == 100 else (0,)):
        cases = sorted({name for _, group, name, _ in sources if group == block})
        case_weights = weights(len(cases))
        for indexes, perturbation_weights in scenarios_per_stratum:
            table = torch.stack([torch.stack([torch.stack([sources[i, block, name, seed] for name in cases])
                                               for seed in train_seeds]) for i in indexes])
            totals += torch.einsum("rp,rt,rc,ptcq->rq", perturbation_weights, seed_weights, case_weights, table)
    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float64)
    delta, customers, gp_km, gprt_km = overall.tolist()
    interval = torch.quantile(100 * totals[:, 0] / totals[:, 1], quantiles).tolist()
    return {"pairs": expected, "gp_on_time": off_service, "gprt_on_time": on_service,
            "delta_on_time": int(delta), "delta_pp": 100 * delta / customers, "delta_pp_ci95": interval,
            "km_delta_pct": 100 * (gprt_km / gp_km - 1),
            "km_delta_pct_ci95": torch.quantile(100 * (totals[:, 3] / totals[:, 2] - 1), quantiles).tolist(),
            "by_fold_delta": dict(by_fold), "passes_primary": size == 100 and interval[0] > 0
            and all(delta - contribution > 0 for contribution in by_fold.values())}


def replay_geometry(output, workers):
    geometry = read_json(output / "geometry_protocol.json")
    if geometry != geometry_manifest():
        raise ValueError("Synthetic holdout manifest changed")
    confirmation = output / "confirmation"
    plan = read_json(confirmation / "selection_plan.json")
    locked = read_json(confirmation / "locked_policies.json")
    if locked["plan"] != identity(plan) or identity(geometry) != plan["geometry_protocol"]:
        raise ValueError("Policy or geometry changed after sealing")
    data = replay_dataset()
    result = {}
    for size, scenarios in geometry["variants"].items():
        policies = []
        by_tree = defaultdict(set)
        for policy in locked["policies"]:
            manifest, split = benchmark(list(data.values()), policy["fold"])
            if identity(manifest) != policy["benchmark"]:
                raise ValueError(f"Base test data changed for fold {policy['fold']}")
            names = sorted(name for name, part in split.items() if data[name].customer_count == int(size)
                           and part == ("test" if size == "100" else "transfer"))
            tokens = tuple(policy["tokens"])
            policies.append((policy, tokens, names))
            by_tree[tokens].update(names)
        rows = []
        for index, item in enumerate(scenarios):
            values = replay_episodes(by_tree, workers, False, item["settings"],
                                     checkpoint_dir=output / "geometry_chunks", audit=True)
            rows.extend({"scenario": index, "geometry": item["instances"][name]["synthetic"],
                         "fold": policy["fold"], "seed": policy["seed"], "family": policy["family"],
                         "variant": policy["arm"], "expression": policy["expression"], **values[tokens][name]}
                        for policy, tokens, names in policies for name in names)
            print(f"Audited synthetic replay {size} customers, scenario {index + 1}/{len(scenarios)}", flush=True)
        write_episode_csv(output / f"geometry_{size}.csv", rows)
        result[size] = spatial_statistics(rows, int(size), geometry)
        atomic_json(output / "geometry_summary.json", result)


def reproduce_new(output):
    confirmation = output / "confirmation"
    plan = read_json(confirmation / "selection_plan.json")
    locked = read_json(confirmation / "locked_policies.json")
    if locked["plan"] != identity(plan):
        raise ValueError("The selection plan changed after the policies were locked")
    new_arms = set().union(*NEW_ARMS.values())
    first_seed = plan["seeds"][0]
    results = {}
    for policy in locked["policies"]:
        arm = policy["arm"]
        if policy["seed"] != first_seed or arm not in new_arms or arm in results:
            continue
        results[arm] = {"fold": policy["fold"], "seed": first_seed,
                        **reproduce_policy(confirmation, policy)}
    lock_json(output / "cold_new_variants.json", results)


def audit_outputs(output):
    confirmation = output / "confirmation"
    geometry = read_json(output / "geometry_protocol.json")
    plan = read_json(confirmation / "selection_plan.json")
    locked = read_json(confirmation / "locked_policies.json")
    native = read_json(confirmation / "summary.json")
    spatial = read_json(output / "geometry_summary.json")
    cold_new = read_json(output / "cold_new_variants.json")
    if (geometry != geometry_manifest() or identity(geometry) != plan["geometry_protocol"]
            or locked["plan"] != identity(plan) or not native["full_verification_complete"]):
        raise ValueError("Incomplete study or changed protocol")
    new_arms = set().union(*NEW_ARMS.values())
    if (set(cold_new) != {p["arm"] for p in locked["policies"] if p["arm"] in new_arms}
            or not all(result["validation_matches"] for result in cold_new.values())):
        raise ValueError("Cold reproduction is required for every selected new variant")
    splits = {fold: benchmark(list(replay_dataset().values()), fold)[1] for fold in FOLDS}
    data = replay_dataset()
    files = {}
    for phase in ("validation", "test", "transfer", *(f"geometry_{size}" for size in RADII)):
        is_spatial = phase.startswith("geometry_")
        if is_spatial:
            size = phase.split("_")[1]
            scenarios = geometry["variants"][size]
            part = "test" if size == "100" else "transfer"
            path = output / f"{phase}.csv"
        else:
            part, scenarios = phase, (None,)
            path = confirmation / f"{phase}_episodes.csv"
        expected = {}
        for policy in locked["policies"]:
            fold, seed, family, expression = (policy[k] for k in ("fold", "seed", "family", "expression"))
            for name, role in splits[fold].items():
                if role == part and (not is_spatial or data[name].customer_count == int(size)):
                    for index, scenario in enumerate(scenarios):
                        digest = scenario["instances"][name]["synthetic"] if scenario else None
                        expected[index, fold, seed, family, name] = (expression, policy["arm"], digest)
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        typed = []
        for row in rows:
            index, fold, seed = int(row.get("scenario", 0)), int(row["fold"]), int(row["seed"])
            family = row["family"] if is_spatial else {"off": "gp", "on": "gprt"}[row["arm"]]
            key = index, fold, seed, family, row["instance"]
            customers, on_time, unserved = (int(row[field]) for field in ("customers", "on_time", "unserved"))
            if (expected.pop(key, None) != (row["expression"], row["variant"], row.get("geometry"))
                    or not re.fullmatch(r"[\da-f]{64}", row["audited_trace_sha256"])
                    or not 0 <= on_time <= customers or customers != on_time + unserved):
                raise ValueError(f"Invalid audited replay row in {path}: {key}")
            if is_spatial:
                typed.append({**row, "scenario": index, "fold": fold, "seed": seed, "customers": customers,
                              "on_time": on_time, "weighted_km": float(row["weighted_km"])})
        if expected or (is_spatial and identity(spatial_statistics(typed, int(size), geometry))
                        != identity(spatial[size])):
            raise ValueError(f"Incomplete or inconsistent report: {path}")
        files[str(path.relative_to(output))] = {"rows": len(rows), "sha256": sha256(path.read_bytes()).hexdigest()}
    lock_json(output / "verification_integrity.json", {"files": files, "geometry_protocol": identity(geometry),
              "selection_plan": identity(plan), "locked_policies": identity(locked), "cold_new": cold_new,
              "native_superiority": native["verified_gprt_over_gp_at_100"],
              "synthetic_superiority": spatial["100"]["passes_primary"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal_geometry", "prepare", "replay_geometry", "reproduce_new", "audit"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "seal_geometry":
        args.output.mkdir(parents=True, exist_ok=True)
        lock_json(args.output / "geometry_protocol.json", geometry_manifest())
    elif args.stage == "prepare":
        if args.pilot is None or args.previous is None:
            parser.error("prepare requires --pilot and --previous")
        prepare(args.output, args.pilot, args.previous)
    elif args.stage == "replay_geometry":
        replay_geometry(args.output, args.workers)
    elif args.stage == "reproduce_new":
        reproduce_new(args.output)
    else:
        audit_outputs(args.output)


if __name__ == "__main__":
    main()
