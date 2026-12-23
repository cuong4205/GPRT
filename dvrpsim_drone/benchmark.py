"""Shared benchmark protocol and fixed-policy evaluation for the drone runners."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from gprt_vrptw.grammar import DRONE_FEATURES, tree_to_prefix

from .simulator import SIMULATOR_VERSION, run_episode


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Dataset_DVRPTW_drone_GP_RNN"
INITIAL_TREES = ("trip_duration", "extra_duration", "extra_cost", "service_delay")
RULE_POOL = INITIAL_TREES + (
    ("sub", "extra_cost", "min_route_slack"),
    ("sub", "extra_cost", ("mul", 0.5, "min_route_slack")),
    ("sub", "extra_cost", ("mul", 2.0, "min_route_slack")),
    ("sub", "extra_duration", "min_route_slack"),
    ("sub", "extra_duration", ("mul", 0.5, "min_route_slack")),
    ("sub", "extra_duration", ("mul", 2.0, "min_route_slack")),
    ("add", "trip_duration", "extra_truck_km"),
    ("add", "extra_cost", "extra_duration"),
    ("add", "extra_cost", "service_wait"),
    "extra_truck_km", "slack",
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def benchmark_manifest(instances, split, settings, dispatch, fleet, fold, *, screen_initial_rules=False):
    manifest = {
        "settings": asdict(settings),
        "dispatch": asdict(dispatch),
        "fleet": fleet,
        "fold": fold,
        "features": list(DRONE_FEATURES),
        "simulator": SIMULATOR_VERSION,
        "initial_trees": list(INITIAL_TREES),
        "batching": "benchmark-family-v2",
        "instances": {
            item.name: {"sha256": item.sha256, "layout": item.layout, "split": split[item.name]}
            for item in instances
        },
    }
    if screen_initial_rules:
        manifest["initial_rule_pool"] = [tree_to_prefix(tree) for tree in RULE_POOL]
    return manifest


def evaluate(tree, instances, settings, dispatch, refinement_passes=0, *, model_class=None, audit=False):
    if audit:
        from .audit import audit_episode

    rows = []
    for instance in instances:
        result = run_episode(instance, settings, dispatch, tree, refinement_passes=refinement_passes,
                             model_class=model_class, capture_events=audit)
        if audit:
            audit_episode(instance, settings, result)
        latencies = sorted(result.decision_seconds)
        p95 = latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else 0
        served_ids = sorted(cid for route in result.routes for cid in route[1:] if cid > 0)
        rows.append({
            "instance": instance.name,
            "customers": instance.customer_count,
            "on_time": result.delivered,
            "served_ids_sha256": identity(served_ids),
            "on_time_rate": result.delivered / instance.customer_count,
            "unserved": instance.customer_count - result.delivered,
            "truck_km": result.truck_km,
            "drone_km": result.drone_km,
            "weighted_km": result.truck_km + dispatch.drone_cost_ratio * result.drone_km,
            "vehicles": result.vehicles,
            "drone_deliveries": result.drone_deliveries,
            "rendezvous_wait": result.rendezvous_wait,
            "reassignments": result.assignments_changed,
            "refined_trips": result.refined_trips,
            "refinement_wait_minutes": result.refinement_wait_minutes,
            "decision_p95_seconds": p95,
            **({"audited_trace_sha256": identity(result.events)} if audit else {}),
        })
    return rows
