from __future__ import annotations

import argparse
import ctypes
import csv
import json
import os
import random
import statistics
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vrptw_baselines.data import VRPTWInstance, discover_instances

from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.evaluator import Fitness, FitnessEvaluator, distance_scale, routing_runtime_info
from gprt_vrptw.gp import evolve_population
from gprt_vrptw.grammar import Grammar, Tree, prefix_to_tree, tree_to_string
from gprt_vrptw.selection import record_observation, screen_archive, select_archive_seeds
from gprt_vrptw.splits import family, split_solomon, stratified_batches, stratified_sample
from gprt_vrptw.trainer import GPRTTrainer


METHODS = (
    "gp",
    "gprt",
)
DEFAULT_METHODS = ("gprt",)


def current_process_rss_bytes() -> int:
    """Current resident memory without an optional third-party dependency."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return 0
        return int(counters.WorkingSetSize)
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
    except (FileNotFoundError, IndexError, OSError, ValueError):
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if os.uname().sysname == "Darwin" else peak * 1024


class MemorySampler:
    def __init__(self, interval_seconds: float = 0.1):
        self.interval_seconds = interval_seconds
        self.peak_bytes = current_process_rss_bytes()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            self.peak_bytes = max(self.peak_bytes, current_process_rss_bytes())

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> int:
        self.stop_event.set()
        self.thread.join()
        self.peak_bytes = max(self.peak_bytes, current_process_rss_bytes())
        return self.peak_bytes


def run_gp_baseline(
    train: list[VRPTWInstance],
    validation: list[VRPTWInstance],
    config: GPRTConfig,
    seed: int,
    *,
    evaluator=None,
    grammar: Grammar | None = None,
    initial_trees: tuple[Tree, ...] = (),
    progress: bool = False,
) -> tuple[Tree, Fitness, dict[str, Any]]:
    rng = random.Random(seed)
    grammar = grammar if grammar is not None else Grammar(config.max_tokens, config.max_depth)
    evaluator = evaluator if evaluator is not None else FitnessEvaluator(config.complexity_penalty)
    if len(initial_trees) + config.archive_seed_count > config.population_size - config.transformer_samples:
        raise ValueError("Initial and archive seeds exceed the shared seed budget")
    batches = stratified_batches(train, config.batch_size_instances, seed=seed)
    if config.require_full_train_coverage and config.cycles < len(batches):
        raise ValueError(
            f"cycles={config.cycles} covers only {config.cycles}/{len(batches)} training batches"
        )
    screening = stratified_sample(train, config.screening_train_size)
    archive: dict[str, dict[str, Any]] = {}
    best_tree: Tree | None = None
    best_validation: Fitness | None = None
    seen_training_instances: set[str] = set()
    started = time.perf_counter()
    for cycle in range(1, config.cycles + 1):
        cycle_started = time.perf_counter()
        seen_training_instances.update(i.name.lower() for i in batches[(cycle - 1) % len(batches)])
        old_elites, _ = select_archive_seeds(
            archive, evaluator, screening, screening[:config.behavior_probe_size],
            config.archive_seed_count,
        )
        seeds = old_elites + list(initial_trees)
        while len(seeds) < config.population_size:
            seeds.append(grammar.random_tree(rng, grow=len(seeds) % 2 == 0))
        population, _, _ = evolve_population(
            seeds,
            batches[(cycle - 1) % len(batches)],
            evaluator,
            rng,
            grammar,
            config,
        )
        batch = batches[(cycle - 1) % len(batches)]
        for tree in population:
            fitness = evaluator.fitness(tree, batch)
            record_observation(archive, tree, fitness, cycle, batch)
        # Match GPRT's additional on-policy fitness requests. GP receives
        # these as ordinary random exploration candidates, so the budget is both
        # equal and usable by the baseline search.
        for _ in range(config.transformer_samples):
            tree = grammar.random_tree(rng, grow=True)
            fitness = evaluator.fitness(tree, batch)
            record_observation(archive, tree, fitness, cycle, batch)
        if cycle % config.validation_interval == 0 or cycle == config.cycles:
            candidates = screen_archive(
                archive, evaluator, screening, config.validation_candidates
            )
            for _, item in candidates:
                tree = item["tree"]
                fitness = evaluator.fitness(tree, validation, phase="validation")
                if best_validation is None or fitness < best_validation:
                    best_tree, best_validation = tree, fitness
        if progress:
            print(json.dumps({
                "method": "gp", "cycle": cycle,
                "validation_fitness": list(best_validation) if best_validation is not None else None,
                "best_expression": tree_to_string(best_tree) if best_tree is not None else None,
                "wall_seconds": time.perf_counter() - cycle_started,
            }), flush=True)
    assert best_tree is not None and best_validation is not None
    return best_tree, best_validation, {
        "completed_cycles": config.cycles,
        "seen_training_instances": sorted(seen_training_instances),
        "training_coverage_count": len(seen_training_instances),
        "training_coverage_rate": len(seen_training_instances) / len(train),
        "fitness_requests": evaluator.stats.fitness_requests,
        "unique_evaluations": evaluator.stats.unique_evaluations,
        "instance_evaluations": evaluator.stats.instance_evaluations,
        "train_instance_requests": evaluator.stats.train_instance_requests,
        "screening_instance_requests": evaluator.stats.screening_instance_requests,
        "validation_instance_requests": evaluator.stats.validation_instance_requests,
        "diagnostic_instance_requests": evaluator.stats.diagnostic_instance_requests,
        "train_instance_evaluations": evaluator.stats.train_instance_evaluations,
        "screening_instance_evaluations": evaluator.stats.screening_instance_evaluations,
        "validation_instance_evaluations": evaluator.stats.validation_instance_evaluations,
        "diagnostic_instance_evaluations": evaluator.stats.diagnostic_instance_evaluations,
        "cache_hits": evaluator.stats.cache_hits,
        "search_seconds": time.perf_counter() - started,
        "archive_size": len(archive),
        "route_backend": evaluator.runtime_info["selected"],
    }


def test_rows(method: str, seed: int, tree: Tree, instances: list[VRPTWInstance]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    evaluator = FitnessEvaluator()
    for instance in sorted(instances, key=lambda item: item.name.lower()):
        started = time.perf_counter()
        solution = evaluator.solution(tree, instance)
        expression = tree_to_string(tree)
        rows.append(
            {
                "method": method,
                "seed": seed,
                "instance": instance.name.upper(),
                "family": family(instance.name),
                "feasible": solution.feasible,
                "unserved_count": len(solution.unserved),
                "vehicles": solution.vehicle_count,
                "distance": solution.distance,
                "normalized_distance": solution.distance / (instance.customer_count * distance_scale(instance)),
                "runtime_ms": (time.perf_counter() - started) * 1000,
                "expression": expression,
            }
        )
    return rows


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["method"]), int(row["seed"])), []).append(row)
    summaries: list[dict[str, Any]] = []
    for (method, seed), values in sorted(groups.items()):
        summaries.append(
            {
                "method": method,
                "seed": seed,
                "test_instances": len(values),
                "feasibility_rate": statistics.fmean(float(v["feasible"]) for v in values),
                "mean_unserved": statistics.fmean(float(v["unserved_count"]) for v in values),
                "mean_vehicles": statistics.fmean(float(v["vehicles"]) for v in values),
                "mean_distance": statistics.fmean(float(v["distance"]) for v in values),
                "mean_normalized_distance": statistics.fmean(float(v["normalized_distance"]) for v in values),
                "total_runtime_ms": sum(float(v["runtime_ms"]) for v in values),
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train full GPRT or the GP-only baseline on Solomon VRPTW")
    parser.add_argument("--config", type=Path, help="Optional JSON runner preset")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--cycles", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--transformer-samples", type=int)
    parser.add_argument("--gp-generations", type=int)
    parser.add_argument("--screening-train-size", type=int)
    parser.add_argument("--archive-seed-count", type=int)
    parser.add_argument(
        "--screening-run",
        action="store_true",
        help="Allow 1-2 seeds for train/validation screening before the main protocol",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Train/select on train+validation only; do not evaluate the held-out test split",
    )
    parser.add_argument("--device")
    parser.add_argument("--route-backend", choices=("auto", "python", "numba"),
                        help="CPU route construction backend; auto uses Numba when installed")
    args = parser.parse_args()
    preset: dict[str, Any] = {}
    if args.config:
        preset = json.loads(args.config.read_text(encoding="utf-8"))

    def choose(name: str, default: Any) -> Any:
        value = getattr(args, name)
        return value if value is not None else preset.get(name, default)

    methods = list(choose("methods", list(DEFAULT_METHODS)))
    default_output = (
        "outputs/gprt_vrptw/gp_main" if methods == ["gp"] else "outputs/gprt_vrptw/main"
    )
    data_dir = Path(choose("data_dir", "data/data/Solomon"))
    output_dir = Path(choose("output_dir", default_output))
    seeds = list(choose("seeds", list(range(20260914, 20260919))))
    cycles = int(choose("cycles", 32))
    population_size = int(choose("population", preset.get("population_size", 64)))
    transformer_samples = int(choose("transformer_samples", 32))
    gp_generations = int(choose("gp_generations", 3))
    screening_train_size = int(choose("screening_train_size", 8))
    archive_seed_count = int(choose("archive_seed_count", 0))
    screening_run = args.screening_run or bool(preset.get("screening_run", False))
    skip_test = args.skip_test or bool(preset.get("skip_test", False))
    device = choose("device", "cpu")
    route_backend = choose("route_backend", os.environ.get("GPRT_ROUTE_BACKEND", "auto"))
    os.environ["GPRT_ROUTE_BACKEND"] = route_backend
    routing_runtime = routing_runtime_info(route_backend)

    if not methods or set(methods) - set(METHODS):
        raise SystemExit(f"methods must be selected from: {', '.join(METHODS)}")
    if len(methods) != len(set(methods)):
        raise SystemExit("--methods cannot contain duplicates")

    config_fields = set(GPRTConfig.__dataclass_fields__)
    config_values = {key: value for key, value in preset.items() if key in config_fields}
    config_values.update(
        cycles=cycles,
        population_size=population_size,
        transformer_samples=transformer_samples,
        gp_generations=gp_generations,
        screening_train_size=screening_train_size,
        archive_seed_count=archive_seed_count,
    )
    if not seeds or len(seeds) != len(set(seeds)):
        raise SystemExit("Training seeds must be nonempty and unique")
    if not screening_run and len(seeds) < 5:
        raise SystemExit("The main protocol requires at least five independent training seeds")
    if screening_run and len(seeds) > 2:
        raise SystemExit("A screening run uses at most two seeds")
    if screening_run and not skip_test:
        raise SystemExit("--screening-run requires --skip-test")
    if archive_seed_count < 0:
        raise SystemExit("--archive-seed-count cannot be negative")
    instances = discover_instances(data_dir)
    if len(instances) != 56 or any(instance.source != "Solomon" for instance in instances):
        raise SystemExit("Expected exactly 56 Solomon instances and no Gehring-Homberger data")
    split = split_solomon(instances)
    train = [i for i in instances if split[i.name.lower()] == "train"]
    validation = [i for i in instances if split[i.name.lower()] == "validation"]
    test = [i for i in instances if split[i.name.lower()] == "test"]
    config = GPRTConfig(**config_values)
    config.validate()
    initial_rule_tokens = preset.get("initial_rule_tokens", [])
    grammar = Grammar(config.max_tokens, config.max_depth)
    if not isinstance(initial_rule_tokens, list) or not all(
        isinstance(tokens, list) and grammar.validate_expression(tokens)
        for tokens in initial_rule_tokens
    ):
        raise ValueError("initial_rule_tokens must contain valid Solomon prefix expressions")
    initial_trees = tuple(prefix_to_tree(tokens) for tokens in initial_rule_tokens)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, Any]] = []
    searches: list[dict[str, Any]] = []

    for method in methods:
        for seed in seeds:
            run_dir = output_dir / method / str(seed)
            run_dir.mkdir(parents=True, exist_ok=True)
            run_started = time.perf_counter()
            memory_sampler = MemorySampler()
            memory_sampler.start()
            if method == "gp":
                tree, validation_fitness, search = run_gp_baseline(
                    train, validation, config, seed, initial_trees=initial_trees
                )
                (run_dir / "final_heuristic.txt").write_text(tree_to_string(tree) + "\n", encoding="utf-8")
                (run_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
                (run_dir / "split_manifest.json").write_text(json.dumps(split, indent=2, sort_keys=True), encoding="utf-8")
                (run_dir / "training_summary.json").write_text(json.dumps({
                    "seed": seed,
                    "completed_cycles": search["completed_cycles"],
                    "seen_training_instances": search["seen_training_instances"],
                    "training_coverage_count": search["training_coverage_count"],
                    "training_coverage_rate": search["training_coverage_rate"],
                    "best_validation_fitness": list(validation_fitness),
                    "best_expression": tree_to_string(tree),
                }, indent=2), encoding="utf-8")
            else:
                trainer = GPRTTrainer(config, device=device, initial_trees=initial_trees)
                search_started = time.perf_counter()
                result = trainer.train(
                    train,
                    validation,
                    seed=seed,
                    output_dir=run_dir,
                    split_manifest=split,
                )
                tree = result.best_tree
                validation_fitness = result.best_validation_fitness
                search = {
                    **asdict(trainer.evaluator.stats),
                    "route_backend": trainer.evaluator.runtime_info["selected"],
                    # Includes neural work, GP, evaluator, checkpoint and final artifacts.
                    "search_seconds": time.perf_counter() - search_started,
                }
            peak_rss_bytes = memory_sampler.stop()
            search["end_to_end_seconds"] = time.perf_counter() - run_started
            search["peak_rss_mb"] = peak_rss_bytes / (1024 * 1024)
            # This is the only point where test instances may enter the run,
            # after validation has locked the checkpoint/heuristic above.
            if not skip_test:
                raw_rows.extend(test_rows(method, seed, tree, test))
            searches.append(
                {
                    "method": method,
                    "seed": seed,
                    "validation_fitness": list(validation_fitness) if validation_fitness else None,
                    "expression": tree_to_string(tree),
                    **search,
                }
            )

    summaries = aggregate(raw_rows)
    payload = {
        "protocol": {
            "data": "56 Solomon VRPTW instances only",
            "distance": "unrounded Euclidean",
            "split_counts": {part: sum(v == part for v in split.values()) for part in ("train", "validation", "test")},
            "test_policy": (
                "skipped; train and validation only"
                if skip_test
                else "used once after validation locks each checkpoint/heuristic"
            ),
            "seeds": seeds,
            "screening_run": screening_run,
            "config": config.to_dict(),
            "initial_rule_tokens": initial_rule_tokens,
            "methods": methods,
            "routing_runtime": routing_runtime,
        },
        "searches": searches,
        "summary_by_seed": summaries,
        "test_results": raw_rows,
    }
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "split_manifest.json").write_text(json.dumps(split, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(output_dir / "test_results.csv", raw_rows)
    write_csv(output_dir / "summary_by_seed.csv", summaries)
    write_csv(output_dir / "search_metrics.csv", searches)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
