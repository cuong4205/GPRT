from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


ACTIVE_METHODS = {"gp", "gprt"}


def validate(root: Path) -> dict[str, object]:
    payload = json.loads((root / "results.json").read_text(encoding="utf-8"))
    split = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    protocol = payload["protocol"]
    settings = protocol["config"]
    cycles = int(settings["cycles"])
    test_skipped = protocol["test_policy"].startswith("skipped")
    methods = set(protocol["methods"])
    seeds = set(protocol["seeds"])
    assert len(methods) == len(protocol["methods"])
    assert len(seeds) == len(protocol["seeds"])
    assert protocol["split_counts"] == {"train": 32, "validation": 12, "test": 12}
    screening_run = protocol["screening_run"]
    if screening_run:
        assert test_skipped
        assert 1 <= len(seeds) <= 2
    else:
        assert len(seeds) >= 5
    assert methods and methods.issubset(ACTIVE_METHODS)
    if settings["require_full_train_coverage"]:
        assert cycles >= math.ceil(32 / int(settings["batch_size_instances"]))
    assert settings["screening_train_size"] > 0
    assert settings["advantage_mode"] in {"batch_standardize", "ewma_scale", "none"}

    rows = payload["test_results"]
    assert len(rows) == (0 if test_skipped else len(methods) * len(seeds) * 12)
    keys = [(row["method"], row["seed"], row["instance"]) for row in rows]
    assert len(keys) == len(set(keys))
    test_names = {name.upper() for name, part in split.items() if part == "test"}
    assert not rows or {row["instance"] for row in rows} == test_names
    assert all(row["feasible"] or row["unserved_count"] > 0 for row in rows)
    assert all(
        math.isfinite(float(row[field]))
        for row in rows
        for field in ("vehicles", "distance", "normalized_distance", "runtime_ms")
    )

    searches = {(row["method"], row["seed"]): row for row in payload["searches"]}
    assert set(method for method, _ in searches) == methods
    assert all({seed for method, seed in searches if method == name} == seeds for name in methods)
    assert len(searches) == len(payload["searches"])
    assert all(int(row["fitness_requests"]) > 0 for row in searches.values())
    for method in methods:
        for seed in seeds:
            run_dir = root / method / str(seed)
            expression = (run_dir / "final_heuristic.txt").read_text(encoding="utf-8").strip()
            assert expression == searches[(method, seed)]["expression"]
            if not test_skipped:
                assert {row["expression"] for row in rows if row["method"] == method and row["seed"] == seed} == {expression}
            if method == "gprt":
                assert (run_dir / "best.pt").is_file()
                assert (run_dir / "last.pt").is_file()
                config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                assert config == settings
                run_split = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
                assert run_split == split
                summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
                if settings["require_full_train_coverage"]:
                    assert summary["training_coverage_count"] == 32
                    assert summary["training_coverage_rate"] == 1.0
                assert len(summary["screening_instance_names"]) == min(config["screening_train_size"], 32)
                archive = json.loads((run_dir / "candidate_archive.json").read_text(encoding="utf-8"))
                assert archive and all("observations" in item for item in archive)

    return {
        "status": "valid",
        "methods": len(methods),
        "training_seeds_per_method": len(seeds),
        "test_rows": len(rows),
        "test_skipped": test_skipped,
        "screening_run": screening_run,
        "split_counts": protocol["split_counts"],
        "neural_checkpoints": len(seeds) * 2 if "gprt" in methods else 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/gprt_vrptw/main"))
    args = parser.parse_args()
    print(json.dumps(validate(args.results_dir), indent=2))
