"""Summarize paired validation and held-out episode results by seed and fold."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def paired_rows(path, primary, expected=False):
    grouped = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["fold"]), row["instance"]
            if row["arm"] in grouped[key]:
                raise ValueError(f"Duplicate episode: {key} {row['arm']}")
            grouped[key][row["arm"]] = row
    for (seed, fold, name), arms in sorted(grouped.items()):
        off, on = arms["off"], arms["on"]
        if off["customers"] != on["customers"]:
            raise ValueError(f"Customer count differs: {name}")
        number = float if expected else int
        yield {"seed": seed, "fold": fold, "instance": name, "customers": int(off["customers"]),
               "off": number(off["on_time"]), "on": number(on["on_time"]),
               "off_km": float(off["weighted_km"]), "on_km": float(on["weighted_km"]),
               "same_customers": bool(off["served_ids_sha256"]) and off["served_ids_sha256"] == on["served_ids_sha256"],
               "same_expression": bool(off["expression"]) and off["expression"] == on["expression"],
               "block": fold if primary else 0}


def aggregate(rows):
    customers = sum(row["customers"] for row in rows)
    off = sum(row["off"] for row in rows)
    on = sum(row["on"] for row in rows)
    off_km, on_km = (sum(row[f"{arm}_km"] for row in rows) for arm in ("off", "on"))
    same = [row for row in rows if row["same_customers"]]
    return {"episodes": len(rows), "unique_instances": len({row["instance"] for row in rows}),
            "customers": customers, "off": off, "on": on, "delta": on - off,
            "off_pct": 100 * off / customers, "on_pct": 100 * on / customers,
            "delta_pp": 100 * (on - off) / customers,
            "off_km_per_instance": off_km / len(rows), "on_km_per_instance": on_km / len(rows),
            "km_delta_pct": 100 * (on_km / off_km - 1), "same_customers": len(same),
            "same_customers_km_pct": (100 * (sum(row["on_km"] for row in same)
                                              / sum(row["off_km"] for row in same) - 1)) if same else None}


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def intervals(rows, repeats=10_000):
    """Resample independent training seeds and test instance IDs, holding folds fixed."""
    rng = torch.Generator().manual_seed(20261217)

    def weights(count):
        samples = torch.randint(count, (repeats, count), generator=rng)
        return torch.zeros((repeats, count), dtype=torch.float64).scatter_add_(
            1, samples, torch.ones((repeats, count), dtype=torch.float64))

    seeds = sorted({row["seed"] for row in rows})
    seed_weights = weights(len(seeds))
    totals = torch.zeros((repeats, 4), dtype=torch.float64)
    for block in grouped(rows, "block").values():
        names = sorted({row["instance"] for row in block})
        name_index = {name: index for index, name in enumerate(names)}
        seed_index = {seed: index for index, seed in enumerate(seeds)}
        values = torch.zeros((len(seeds), len(names), 4), dtype=torch.float64)
        for row in block:
            index = seed_index[row["seed"]], name_index[row["instance"]]
            values[index] += torch.tensor([row["on"] - row["off"], row["customers"], row["off_km"], row["on_km"]],
                                          dtype=torch.float64)
        totals += torch.einsum("rs,siq,ri->rq", seed_weights, values, weights(len(names)))
    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float64)
    return {"on_time_delta_pp": torch.quantile(100 * totals[:, 0] / totals[:, 1], quantiles).tolist(),
            "weighted_km_delta_pct": torch.quantile(100 * (totals[:, 3] / totals[:, 2] - 1), quantiles).tolist()}


def sign_test(totals):
    wins = sum(row["delta"] > 0 for row in totals)
    losses = sum(row["delta"] < 0 for row in totals)
    count = wins + losses
    p_value = min(1, 2 * sum(math.comb(count, k) for k in range(min(wins, losses) + 1)) / 2 ** count)
    return {"wins": wins, "ties": len(totals) - count, "losses": losses, "sign_test_two_sided": p_value}


def breakdown(rows):
    by_seed = [{"seed": seed, **aggregate(group)} for (seed,), group in sorted(grouped(rows, "seed").items())]
    by_fold = [{"fold": fold, **aggregate(group)} for (fold,), group in sorted(grouped(rows, "fold").items())]
    pairs = [{"fold": fold, "seed": seed, "same_expression": all(row["same_expression"] for row in group),
              **aggregate(group)} for (fold, seed), group in sorted(grouped(rows, "fold", "seed").items())]
    return {"overall": aggregate(rows), "by_seed": by_seed, "by_fold": by_fold, "pairs": pairs,
            "seed_signs": sign_test(by_seed), "conditional_bootstrap_95": intervals(rows),
            "leave_one_fold_out": [{"removed_fold": item["fold"], **aggregate(
                [row for row in rows if row["fold"] != item["fold"]])} for item in by_fold]}


def training(output, seeds, folds):
    rows = []
    for seed in seeds:
        for fold in folds:
            for arm in ("off", "on"):
                data = json.loads((output / f"fold_{fold}" / str(seed) / arm / "policy.json").read_text())
                fitness = data["validation_fitness"]
                rows.append({"seed": seed, "fold": fold, "arm": arm, "expression": data["expression"],
                             "validation_customers": data["validation_customers"],
                             "validation_trees": data["validation_trees"],
                             "validation_on_time": round((1 - fitness["mean_unserved_fraction"])
                                                         * data["validation_customers"]),
                             "validation_weighted_km_mean": fitness["mean_normalized_distance"] * 100,
                             "edits": data["edits"], "rl_updates": data["rl_updates"],
                             "edits_with_more_deliveries_than_gp": data["edits_with_more_deliveries_than_gp"],
                             **{key: value for key, value in data["stats"].items() if key.endswith("_requests")}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    summary = {"training": training(args.output, protocol["seeds"], protocol["folds"])}
    for stage in ("test", "transfer", "proposal", "expected_proposal", "release_earlier", "release_later"):
        path = args.output / f"{stage}_episodes.csv"
        if path.exists():
            rows = list(paired_rows(path, stage != "transfer", stage == "expected_proposal"))
            expected = {100: 56 * len(protocol["seeds"]),
                        200: 60 * len(protocol["folds"]) * len(protocol["seeds"]),
                        400: 60 * len(protocol["folds"]) * len(protocol["seeds"])}
            groups = grouped(rows, "customers")
            if set(groups) != ({(200,), (400,)} if stage == "transfer" else {(100,)}):
                raise ValueError(f"Unexpected customer sizes in {path}")
            for (size,), group in sorted(groups.items()):
                if len(group) != expected[size]:
                    raise ValueError(f"Wrong episode count at size {size}: {len(group)}")
                key = {"proposal": "first_proposal", "expected_proposal": "expected_proposal",
                       "release_earlier": "release_earlier", "release_later": "release_later"}.get(stage, str(size))
                summary[key] = breakdown(group)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
