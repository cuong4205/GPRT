"""Compare policy-gradient reranking of the same GP archive in both GPRT arms."""
from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dvrpsim_drone.benchmark import DATA, ROOT, identity, write_json
from dvrpsim_drone.data import load_dataset
from dvrpsim_drone.evaluator import DynamicEvaluator
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.grammar import DRONE_FEATURES, Grammar, prefix_to_tree, tree_size, tree_to_prefix, tree_to_string
from gprt_vrptw.improvement import customer_total, gp_margin_reward
from gprt_vrptw.splits import stratified_sample
from gprt_vrptw.trainer import seed_everything
from gprt_vrptw.transformer import CausalTransformer
from scripts._drone_experiment import (
    ARMS, DISPATCH, FLEET, FOLDS, RELEASE_SCENARIOS, SETTINGS, add_run_arguments, benchmark, read_json,
    replay, replay_episodes, source_memo, validate_run_arguments, write_episode_csv,
)


BANK_SIZE = 48
VALIDATION_TREES = 8
STEPS = 64
DRAWS = 12
TEMPERATURE = 0.25


def gp_archive(source, fold):
    trees, edit_names = {}, set()
    observations = defaultdict(list)
    for path in sorted((source / f"fold_{fold}").glob("*/off/last.pt")):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["config"]["use_reinforce"] or (state["best_validation_heuristic"] is None):
            raise ValueError(f"Expected a completed control checkpoint: {path}")
        for key, entry in state["archive"].items():
            trees[key] = entry["tree"]
            for batch, observation in entry["observations"].items():
                observations[batch].append((observation["fitness"], key))
        edit_names.update(edit["child"] for log in state["logs"] for edit in log["edits"])
    # Training records contain GP trees and neural edits. Excluding every logged edit
    # leaves trees with a known GP origin, including shared initialization rules.
    return {key: tree for key, tree in trees.items() if key not in edit_names}, observations


def fit(seed, enabled, config, grammar, bank, initial, targets, rewards):
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    chooser = random.Random(seed)
    model = CausalTransformer(grammar, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    lengths = torch.tensor([tree_size(tree) + 1 for tree in bank])
    for _ in range(config.imitation_warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model.teacher_forced(list(initial))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()

    stats = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        logits, _, _ = model.teacher_forced(bank)
        policy = torch.log_softmax(logits / (lengths * TEMPERATURE), dim=0)
        probabilities = policy.detach().exp()
        samples = torch.multinomial(probabilities, DRAWS, replacement=True, generator=generator)
        expected = torch.dot(probabilities, rewards)
        loss_rl = -((rewards[samples] - expected) * policy[samples]).mean()
        model.train()
        _, nll, entropy = model.teacher_forced([chooser.choice(targets), chooser.choice(targets)])
        loss = config.alpha * nll - config.beta * entropy + (loss_rl if enabled else 0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        stats.append({"expected_reward": float(expected), "sample_reward": float(rewards[samples].mean()),
                      "rl_loss": float(loss_rl.detach()) if enabled else 0.0})

    model.eval()
    with torch.no_grad():
        scores, _, _ = model.teacher_forced(bank)
    ranked = (scores / lengths).argsort(descending=True, stable=True).tolist()
    return model, ranked, stats


def run_fold(output, source, fold, seeds, config):
    torch.set_num_threads(1)
    instances = load_dataset(DATA, SETTINGS, FLEET)
    manifest, split = benchmark(instances, fold)
    train = [item for item in instances if split[item.name] == "train"]
    validation = [item for item in instances if split[item.name] == "validation"]
    runtime = DynamicEvaluator(SETTINGS, DISPATCH, config.complexity_penalty).runtime_info
    memo = source_memo(source, fold, manifest, split, runtime, {item.sha256 for item in train + validation})
    evaluator = DynamicEvaluator(SETTINGS, DISPATCH, config.complexity_penalty, memo=memo)
    grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)
    screening = stratified_sample(train, config.screening_train_size)
    initial = tuple(prefix_to_tree(value) for value in read_json(
        source / f"fold_{fold}" / "62" / "initial_rule_screening.json")["selected"])
    candidates, observations = gp_archive(source, fold)
    candidates.update((tree_to_string(tree), tree) for tree in initial)
    # Require existing episode outcomes on the same six training cases for every action.
    scores = {key: evaluator.fitness(tree, screening) for key, tree in candidates.items()
              if all((key, item.sha256, FLEET, evaluator.config_hash) in memo for item in screening)}
    incumbent = min(initial, key=lambda tree: scores[tree_to_string(tree)])
    reference = scores[tree_to_string(incumbent)]
    context_winners = []
    for choices in observations.values():
        eligible = sorted((score, key) for score, key in choices if key in scores)
        if eligible:
            context_winners.append(candidates[eligible[0][1]])
    # Keep the most promising common-screen trees and represent individual GP batches.
    ranked = sorted(scores, key=lambda key: (scores[key], key))
    finalists = dict.fromkeys([*initial, *(candidates[key] for key in ranked[:24]), *context_winners,
                              *(candidates[key] for key in ranked[24:])])
    bank = [tree for tree in finalists if tree != incumbent][:BANK_SIZE]
    if len(bank) != BANK_SIZE or not context_winners:
        raise ValueError(f"GP archive has insufficient coverage: fold {fold}")
    rewards = torch.tensor([gp_margin_reward(scores[tree_to_string(tree)], reference,
                                             customer_total(screening), len(screening)) for tree in bank])
    fold_path = output / f"fold_{fold}"
    fold_path.mkdir(parents=True, exist_ok=True)
    bank_file = fold_path / "bank.json"
    bank_data = {
        "incumbent": tree_to_prefix(incumbent), "train": [item.name for item in screening],
        "bank": [tree_to_prefix(tree) for tree in bank], "reward": rewards.tolist(),
        "imitation": [tree_to_prefix(tree) for tree in context_winners],
    }
    if bank_file.exists() and read_json(bank_file) != bank_data:
        raise ValueError(f"GP archive changed since the start of this run: {bank_file}")
    write_json(bank_file, bank_data)

    for seed in seeds:
        for arm in ARMS:
            destination = fold_path / str(seed) / arm
            destination.mkdir(parents=True, exist_ok=True)
            policy_file = destination / "policy.json"
            if policy_file.exists():
                continue
            enabled = arm == "on"
            model, order, stats = fit(seed, enabled, config, grammar, bank, initial, context_winners, rewards)
            trees = [incumbent, *(bank[index] for index in order[:VALIDATION_TREES - 1])]
            validation_evaluator = DynamicEvaluator(SETTINGS, DISPATCH, config.complexity_penalty, memo=memo)
            scored = sorted((validation_evaluator.fitness(tree, validation, phase="validation"),
                             tree_to_string(tree), tree) for tree in trees)
            memo.update(validation_evaluator.cache)
            result, name, winner = scored[0]
            write_json(destination / "validation.json", [{"tokens": tree_to_prefix(tree), "fitness": fitness._asdict()}
                                                         for fitness, _, tree in scored])
            write_json(destination / "training.json", stats)
            torch.save(model.state_dict(), destination / "model.pt")
            write_json(policy_file, {"fold": fold, "seed": seed, "arm": arm, "protocol": identity(manifest),
                      "config": replace(config, use_reinforce=enabled).to_dict(), "tokens": tree_to_prefix(winner),
                      "expression": name, "validation_fitness": result._asdict(), "validation_trees": len(trees),
                      "validation_customers": customer_total(validation),
                      "stats": {**asdict(validation_evaluator.stats),
                                "train_instance_requests": BANK_SIZE * len(screening)},
                      "edits": 0, "rl_updates": STEPS if enabled else 0, "edits_with_more_deliveries_than_gp": 0})
            print(f"fold={fold} seed={seed} arm={arm} winner={name}", flush=True)


def lock_distributions(output, seeds):
    torch.set_num_threads(1)
    distributions = []
    for fold in FOLDS:
        fold_path = output / f"fold_{fold}"
        tokens = read_json(fold_path / "bank.json")["bank"]
        bank = [prefix_to_tree(value) for value in tokens]
        lengths = torch.tensor([tree_size(tree) + 1 for tree in bank])
        for seed in seeds:
            for arm in ARMS:
                path = fold_path / str(seed) / arm
                policy = read_json(path / "policy.json")
                config = GPRTConfig(**policy["config"])
                grammar = Grammar(config.max_tokens, config.max_depth, features=DRONE_FEATURES)
                model = CausalTransformer(grammar, config)
                model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
                model.eval()
                with torch.no_grad():
                    scores, _, _ = model.teacher_forced(bank)
                best = int((scores / lengths).argmax())
                weights = torch.softmax(scores.double() / (lengths * TEMPERATURE), dim=0).tolist()
                distributions.append({"fold": fold, "seed": seed, "arm": arm, "protocol": policy["protocol"],
                                      "tokens": tokens, "probabilities": weights})
                write_json(path / "first_proposal.json", {"fold": fold, "seed": seed, "arm": arm,
                           "protocol": policy["protocol"], "tokens": tokens[best],
                           "expression": tree_to_string(bank[best])})
    write_json(output / "proposal_distributions.json", distributions)
    return distributions


def expected_test(output, seeds, workers, prefilter):
    """Compute the expected outcome of one draw from each frozen Transformer policy."""
    distributions = lock_distributions(output, seeds)
    instances = load_dataset(DATA, SETTINGS, FLEET)
    names_by_tree = defaultdict(set)
    names_by_fold = {}
    for fold in FOLDS:
        manifest, split = benchmark(instances, fold)
        names_by_fold[fold] = [item.name for item in instances if split[item.name] == "test"]
        for policy in distributions:
            if policy["fold"] == fold:
                if policy["protocol"] != identity(manifest):
                    raise ValueError(f"Distribution does not match held-out fold {fold}")
                for tokens in policy["tokens"]:
                    names_by_tree[tuple(tokens)].update(names_by_fold[fold])
    outcomes = replay_episodes(names_by_tree, workers, prefilter, checkpoint_dir=output / "bank_test_chunks")
    with (output / "bank_test_outcomes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["tokens", "instance", "customers", "on_time", "weighted_km"])
        writer.writeheader()
        for tokens, entries in sorted(outcomes.items(), key=lambda row: str(row[0])):
            for name, row in sorted(entries.items()):
                writer.writerow({"tokens": list(tokens), **{key: row[key]
                                for key in ("instance", "customers", "on_time", "weighted_km")}})

    rows = []
    for policy in distributions:
        for name in names_by_fold[policy["fold"]]:
            scores = [outcomes[tuple(tokens)][name] for tokens in policy["tokens"]]
            weights = policy["probabilities"]
            rows.append({
                "fold": policy["fold"], "seed": policy["seed"], "arm": policy["arm"],
                "instance": name, "customers": scores[0]["customers"],
                "on_time": math.fsum(weight * row["on_time"] for weight, row in zip(weights, scores, strict=True)),
                "weighted_km": math.fsum(weight * row["weighted_km"]
                                         for weight, row in zip(weights, scores, strict=True)),
                "served_ids_sha256": "", "expression": "",
            })
    write_episode_csv(output / "expected_proposal_episodes.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser, ("train", "test", "transfer", "proposal", "expected_proposal", "release_test"))
    parser.add_argument("--source", type=Path, default=ROOT / "outputs" / "gprt_fixed_validation_1217")
    args = parser.parse_args()
    path = validate_run_arguments(parser, args)
    if args.stage != "train":
        if args.stage == "proposal":
            lock_distributions(args.output, args.seeds)
            replay(args.output, args.seeds, "test", args.workers, args.prefilter,
                   policy_file="first_proposal.json", artifact="proposal", sources=args.replay_source)
        elif args.stage == "expected_proposal":
            expected_test(args.output, args.seeds, args.workers, args.prefilter)
        elif args.stage == "release_test":
            for scenario in RELEASE_SCENARIOS:
                replay(args.output, args.seeds, "test", args.workers, args.prefilter,
                       artifact=f"release_{scenario[1]}", scenario=scenario)
        else:
            replay(args.output, args.seeds, args.stage, args.workers, args.prefilter, sources=args.replay_source)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    design = {"seeds": args.seeds, "folds": list(FOLDS), "candidate_count": BANK_SIZE,
              "validation_candidates": VALIDATION_TREES, "steps": STEPS, "draws": DRAWS,
              "temperature": TEMPERATURE, "source": str(args.source.resolve()),
              "selection": "Same incumbent plus seven highest-scored programs. Choose by validation fitness.",
              "primary": "On-time deliveries on all 56 layout-held-out instances per seed.",
              "secondary": "Weighted distance and transfer to 200 and 400 customers."}
    if path.exists() and read_json(path) != design:
        parser.error("Protocol changed")
    write_json(path, design)
    config = GPRTConfig.load("rl_margin")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_fold, args.output, args.source, fold, args.seeds, config) for fold in FOLDS]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
