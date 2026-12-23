from __future__ import annotations

import csv
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TYPE_CHECKING

import torch

from .instances import VRPTWInstance

from .config import GPRTConfig
from .evaluator import (
    EvaluationStats,
    Evaluator,
    behavior_fingerprint,
    rank_rewards,
)
from .gp import evolve_parents, evolve_population, screen_elites
from .grammar import Grammar, Tree, simplify_tree, tree_depth, tree_paths, tree_size, tree_to_prefix, tree_to_string
from .improvement import customer_total, edit_log, edit_reward, improvement, replacement_sites
from .selection import record_observation, select_archive_seeds, validation_candidates
from .splits import stratified_batches, stratified_sample, training_batch
from .transformer import CausalTransformer, GeneratedExpression

if TYPE_CHECKING:
    from .evaluator import Fitness


@dataclass(slots=True)
class TrainingResult:
    seed: int
    completed_cycles: int
    best_validation_fitness: Fitness | None
    best_tree: Tree | None
    best_checkpoint: Path | None
    last_checkpoint: Path
    logs: list[dict[str, Any]]
    archive: dict[str, dict[str, Any]]
    training_instance_names: tuple[str, ...]
    validation_instance_names: tuple[str, ...]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _fitness_json(fitness: Fitness | None) -> list[float] | None:
    return None if fitness is None else list(fitness)


def _stats_delta(before: EvaluationStats, after: EvaluationStats) -> dict[str, float | int]:
    return {field: getattr(after, field) - getattr(before, field) for field in asdict(before)}


def _branch_gradient_metrics(
    policy_loss: torch.Tensor,
    imitation_loss: torch.Tensor,
    parameters: list[torch.nn.Parameter],
) -> tuple[float, float, float]:
    """Norms and cosine before clipping; zero is reported for inactive branches."""
    vectors: list[torch.Tensor] = []
    for loss in (policy_loss, imitation_loss):
        gradients = torch.autograd.grad(
            loss, parameters, retain_graph=True, allow_unused=True
        )
        vectors.append(
            torch.cat(
                [
                    (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
                    for gradient, parameter in zip(gradients, parameters)
                ]
            )
        )
    policy_vector, imitation_vector = vectors
    policy_norm = float(torch.linalg.vector_norm(policy_vector).item())
    imitation_norm = float(torch.linalg.vector_norm(imitation_vector).item())
    cosine = 0.0
    if policy_norm > 0 and imitation_norm > 0:
        cosine = float(
            torch.dot(policy_vector, imitation_vector).item()
            / (policy_norm * imitation_norm)
        )
    return policy_norm, imitation_norm, cosine


def normalized_advantages(
    rewards: torch.Tensor,
    baseline: float,
    mode: str,
) -> torch.Tensor:
    advantages = (rewards - baseline).detach()
    scale = float(rewards.std(unbiased=False).item())
    if mode == "ewma_scale" and scale > 0:
        return advantages / scale
    if mode == "batch_standardize" and scale > 0:
        return (advantages - advantages.mean()) / scale
    return advantages


def _behaviorally_diverse_elites(
    scored_trees: list[tuple[Fitness, Tree]],
    count: int,
    probe: list[VRPTWInstance],
    evaluator: Evaluator,
) -> list[Tree]:
    selected: list[Tree] = []
    fingerprints: set[tuple[tuple[tuple[int, ...], ...], ...]] = set()
    for _, tree in scored_trees:
        fingerprint = behavior_fingerprint(tree, probe, evaluator)
        if fingerprint not in fingerprints:
            selected.append(tree)
            fingerprints.add(fingerprint)
        if len(selected) == count:
            return selected
    for _, tree in scored_trees:
        if tree not in selected:
            selected.append(tree)
        if len(selected) == count:
            break
    return selected


def weighted_elite_nll(
    log_probs: torch.Tensor,
    trees: list[Tree],
    screened: list[tuple[Fitness, Tree]],
    customers: int,
) -> tuple[torch.Tensor, list[float]]:
    """Compare elites on the same screen, then weight each tree's mean token loss."""
    scores = {tree: score for score, tree in screened}
    reference = max(scores.values())
    weights = [1.0 + max(0.0, improvement(scores[tree], reference, customers)) for tree in trees]
    total = sum(weights)
    weights = [w / total for w in weights]
    # EOS is forced by the grammar and contributes zero log probability.
    lengths = log_probs.new_tensor([tree_size(tree) for tree in trees])
    return -(log_probs / lengths * log_probs.new_tensor(weights)).sum(), weights


class GPRTTrainer:
    def __init__(self, config: GPRTConfig, *, evaluator: Evaluator, device: str = "cpu",
                 grammar: Grammar | None = None, initial_trees: tuple[Tree, ...] = ()):
        config.validate()
        self.config = config
        self.grammar = grammar if grammar is not None else Grammar(config.max_tokens, config.max_depth)
        self.initial_trees = initial_trees
        if config.reserve_initial_validation and len(set(initial_trees)) > config.validation_candidates:
            raise ValueError("Initial rules exceed the validation budget")
        self.validated: set[Tree] | None = set() if config.reserve_initial_validation else None
        if len(initial_trees) + config.archive_seed_count > config.population_size - config.transformer_samples:
            raise ValueError("Initial and archive seeds must fit the non-neural population slots")
        if any(not self.grammar.validate_expression(tree_to_prefix(tree)) for tree in initial_trees):
            raise ValueError("Initial tree is outside the configured grammar")
        if config.imitation_warmup_steps and not initial_trees:
            raise ValueError("Imitation warmup requires initial trees")
        self.device = torch.device(device)
        self.model = CausalTransformer(self.grammar, config).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.evaluator = evaluator
        self.baseline: float | None = None
        self.archive: dict[str, dict[str, Any]] = {}
        self.logs: list[dict[str, Any]] = []
        self.best_validation_fitness: Fitness | None = None
        self.best_tree: Tree | None = None
        self.completed_cycles = 0
        self.seen_training_instances: set[str] = set()
        self.screening_instance_names: tuple[str, ...] = ()
        self.rng = random.Random()

    def _validate(
        self,
        screening: list[VRPTWInstance],
        validation: list[VRPTWInstance],
    ) -> tuple[Fitness, Tree]:
        candidates = validation_candidates(
            self.archive, self.evaluator, screening, self.config.validation_candidates,
            self.initial_trees, self.validated,
        )
        if not candidates:
            if self.best_tree is not None and self.best_validation_fitness is not None:
                return self.best_validation_fitness, self.best_tree
            raise RuntimeError("Candidate archive is empty at validation")
        evaluated = [
            (self.evaluator.fitness(tree, validation, phase="validation"), tree)
            for tree in candidates
        ]
        if self.validated is not None:
            self.validated.update(candidates)
        return min(evaluated, key=lambda item: item[0])

    def _root_prefix(self, op: str, parent: Tree) -> tuple[int, ...]:
        return (self.grammar.token_to_id[op], *self.grammar.encode_expression(parent, False))

    def _online_edits(
        self,
        contexts: list[tuple[str, Tree]],
        scores: dict[str, Fitness],
        batch: list[VRPTWInstance],
    ) -> tuple[list[GeneratedExpression], list[Fitness], list[tuple[float, float]], float]:
        """Use each conditional action once, then resample from the updated policy."""
        samples, fitnesses, updates = [], [], []
        customers = customer_total(batch)
        gp_best = min(scores.values())
        evaluation_seconds = 0.0
        # No dropout during action selection. Adam remains dedicated to imitation.
        self.model.eval()
        try:
            for op, parent in contexts:
                if self.config.learn_edit_sites:
                    sample = self.model.sample_edit(op, contexts)
                    assert sample.site is not None
                    parent = sample.site.parent
                else:
                    sample = self.model.generate(1, prefixes=[self._root_prefix(op, parent)])[0]
                start = time.perf_counter()
                score = self.evaluator.fitness(sample.tree, batch)
                evaluation_seconds += time.perf_counter() - start
                reference = scores[tree_to_string(parent)]
                gain = edit_reward(self.config.edit_reward, score, reference, gp_best, customers, len(batch))
                # Limit the influence of outliers while favoring successful edits.
                weight = min(1.0, max(-0.5, gain)) if self.config.use_reinforce else 0.0
                norm = 0.0
                if weight:
                    self.model.zero_grad(set_to_none=True)
                    sample.log_probability.backward()
                    norm = float(torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.gradient_clip, error_if_nonfinite=True
                    ))
                    # Clip the score gradient before weighting to preserve small gains.
                    with torch.no_grad():
                        for parameter in self.model.parameters():
                            if parameter.grad is not None:
                                parameter.add_(parameter.grad, alpha=self.config.online_edit_lr * weight)
                sample.log_probability = sample.log_probability.detach()
                sample.entropy = sample.entropy.detach()
                updates.append((weight, norm))
                samples.append(sample)
                fitnesses.append(score)
        finally:
            self.model.train()
        return samples, fitnesses, updates, evaluation_seconds

    def _state(self, seed: int, split_manifest: dict[str, str]) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
            "vocabulary": list(self.grammar.vocab),
            "initial_trees": self.initial_trees,
            "grammar": {
                "max_tokens": self.grammar.max_tokens,
                "max_depth": self.grammar.max_depth,
            },
            "split": split_manifest,
            "archive": self.archive,
            "logs": self.logs,
            "training_step": self.completed_cycles,
            "baseline": self.baseline,
            "seen_training_instances": sorted(self.seen_training_instances),
            "screening_instance_names": self.screening_instance_names,
            "best_validation_fitness": self.best_validation_fitness,
            "best_validation_heuristic": self.best_tree,
            "validated": self.validated,
            "seed": seed,
            "rng_state": {
                "python_global": random.getstate(),
                "python_local": self.rng.getstate(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "evaluator_cache": self.evaluator.cache,
            "evaluator_stats": self.evaluator.stats,
            "routing_runtime": self.evaluator.runtime_info,
        }

    def save_checkpoint(self, path: Path, seed: int, split_manifest: dict[str, str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(self._state(seed, split_manifest), temporary)
        temporary.replace(path)

    def load_checkpoint(self, path: Path, split_manifest: dict[str, str] | None = None) -> int:
        state = torch.load(path, map_location=self.device, weights_only=False)
        checkpoint_config = {
            "reuse_screened_elites": False, "gain_weighted_elites": False,
            "reserve_initial_validation": False, "online_edit_lr": 0.0, "use_reinforce": True,
            "learn_edit_sites": False, "edit_reward": "parent",
            "stress_train_fleet": None,
            **state["config"]
        }
        if checkpoint_config != self.config.to_dict():
            raise ValueError("Resume config differs from checkpoint config")
        if state["vocabulary"] != list(self.grammar.vocab):
            raise ValueError("Checkpoint vocabulary differs from current grammar")
        if state["initial_trees"] != self.initial_trees:
            raise ValueError("Checkpoint initial trees differ from the current run")
        if state["routing_runtime"] != self.evaluator.runtime_info:
            raise ValueError("Checkpoint evaluator protocol differs from the current run")
        if split_manifest is not None and state["split"] != split_manifest:
            raise ValueError("Checkpoint split differs from the current run")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.archive = state["archive"]
        self.logs = state["logs"]
        self.completed_cycles = int(state["training_step"])
        self.baseline = state["baseline"]
        self.seen_training_instances = set(state["seen_training_instances"])
        self.screening_instance_names = tuple(state["screening_instance_names"])
        self.best_validation_fitness = state["best_validation_fitness"]
        self.best_tree = state["best_validation_heuristic"]
        self.validated = state.get("validated")
        self.evaluator.cache = state["evaluator_cache"]
        self.evaluator.stats = state["evaluator_stats"]
        random.setstate(state["rng_state"]["python_global"])
        self.rng.setstate(state["rng_state"]["python_local"])
        torch.set_rng_state(state["rng_state"]["torch_cpu"])
        if torch.cuda.is_available() and state["rng_state"]["torch_cuda"] is not None:
            torch.cuda.set_rng_state_all(state["rng_state"]["torch_cuda"])
        return int(state["seed"])

    def train(
        self,
        train_instances: list[VRPTWInstance],
        validation_instances: list[VRPTWInstance],
        *,
        seed: int,
        output_dir: Path,
        split_manifest: dict[str, str],
        resume: Path | None = None
    ) -> TrainingResult:
        if not train_instances or not validation_instances:
            raise ValueError("Non-empty train and validation sets are required")
        output_dir.mkdir(parents=True, exist_ok=True)
        if resume is None:
            seed_everything(seed)
            # Model construction happened before the run seed was known; rebuild so
            # the public training seed covers initialization as well as sampling.
            self.model = CausalTransformer(self.grammar, self.config).to(self.device)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
            self.rng.seed(seed)
            for _ in range(self.config.imitation_warmup_steps):
                self.optimizer.zero_grad(set_to_none=True)
                _, loss, _ = self.model.teacher_forced(list(self.initial_trees))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.optimizer.step()
        else:
            checkpoint_seed = self.load_checkpoint(resume, split_manifest)
            if checkpoint_seed != seed:
                raise ValueError("Resume seed differs from checkpoint")
        batches = stratified_batches(
            train_instances, self.config.batch_size_instances, seed=seed
        )
        if self.config.require_full_train_coverage and self.config.cycles < len(batches):
            raise ValueError(
                f"cycles={self.config.cycles} covers only {self.config.cycles}/"
                f"{len(batches)} training batches; use at least {len(batches)} cycles"
            )
        screening_instances = stratified_sample(
            train_instances, self.config.screening_train_size
        )
        expected_screening_names = tuple(
            instance.name.lower() for instance in screening_instances
        )
        if self.screening_instance_names and self.screening_instance_names != expected_screening_names:
            raise ValueError("Resume screening set differs from checkpoint")
        self.screening_instance_names = expected_screening_names
        edit_mode = self.config.advantage_mode == "parent_delta"
        reference_mode = self.config.advantage_mode == "reference_delta"
        behavior_probe = screening_instances[: self.config.behavior_probe_size]
        last_checkpoint = output_dir / "last.pt"
        best_checkpoint = output_dir / "best.pt"

        for cycle in range(self.completed_cycles + 1, self.config.cycles + 1):
            wall_started = time.perf_counter()
            stats_before = EvaluationStats(**asdict(self.evaluator.stats))
            batch = training_batch(batches, cycle, self.config.stress_train_fleet)
            self.seen_training_instances.update(instance.name.lower() for instance in batch)
            self.model.train()
            contexts = []
            if edit_mode:
                gp_started = time.perf_counter()
                pool = evolve_parents(
                    self.archive, self.evaluator, screening_instances, self.initial_trees,
                    batch, self.rng, self.grammar, self.config,
                )
                final_population, gp_scores = pool.population, pool.scores
                generation_best, contexts = pool.history, pool.contexts
                archive_seed_trees, archive_seed_pool_size = pool.archive_seeds, pool.archive_pool_size
                random_seed_trees = pool.random_seeds
                gp_seconds = time.perf_counter() - gp_started
            transformer_started = time.perf_counter()
            online_updates = []
            evaluation_seconds = 0.0
            if self.config.online_edit_lr:
                samples, initial_fitness, online_updates, evaluation_seconds = self._online_edits(
                    contexts, gp_scores, batch
                )
            elif self.config.guided_mode == "subtree_replacement":
                if edit_mode:
                    samples = []
                    for site in replacement_sites(contexts, cycle):
                        sample = self.model.sample_replacement(site.parent, site.path)
                        sample.site = site
                        samples.append(sample)
                else:
                    samples = self._replacement_samples(cycle)
            else:
                prefixes = None
                if edit_mode:
                    prefixes = [self._root_prefix(op, parent) for op, parent in contexts]
                elif self.config.guided_samples:
                    prefixes = self._guided_prefixes(cycle)
                samples = self.model.generate(self.config.transformer_samples, prefixes=prefixes)
            transformer_sample_seconds = time.perf_counter() - transformer_started - evaluation_seconds
            on_policy_trees = [sample.tree for sample in samples]

            neural_expressions = {tree_to_string(tree) for tree in on_policy_trees}
            if not edit_mode:
                excluded_archive_expressions = neural_expressions
                if self.config.reuse_screened_elites:
                    excluded_archive_expressions = neural_expressions | {
                        tree_to_string(tree) for tree in self.initial_trees
                    }
                archive_seed_trees, archive_seed_pool_size = select_archive_seeds(
                    self.archive, self.evaluator, screening_instances, behavior_probe,
                    self.config.archive_seed_count, excluded_expressions=excluded_archive_expressions,
                )
                seeds = on_policy_trees + archive_seed_trees + list(self.initial_trees)
                random_seed_trees = []
                while len(seeds) < self.config.population_size:
                    tree = self.grammar.random_tree(self.rng, grow=len(seeds) % 2 == 0)
                    seeds.append(tree)
                    random_seed_trees.append(tree)
                gp_started = time.perf_counter()
                final_population, gp_scores, generation_best = evolve_population(
                    seeds, batch, self.evaluator, self.rng, self.grammar, self.config
                )
                gp_seconds = time.perf_counter() - gp_started

            if not online_updates:
                initial_fitness = [self.evaluator.fitness(tree, batch) for tree in on_policy_trees]
            # Reuse GP scores in edit mode instead of requesting the final generation twice.
            final_fitness = (
                [gp_scores[tree_to_string(tree)] for tree in final_population] if edit_mode
                else [self.evaluator.fitness(tree, batch) for tree in final_population]
            )
            for tree, fitness in zip(on_policy_trees, initial_fitness):
                record_observation(self.archive, tree, fitness, cycle, batch)
            for tree, fitness in zip(final_population, final_fitness):
                record_observation(self.archive, tree, fitness, cycle, batch)

            # Keep parent gain comparable across reward modes and RL controls.
            edits = []
            if edit_mode:
                edits = edit_log(contexts, on_policy_trees, initial_fitness, gp_scores, batch,
                                 sites=[sample.site for sample in samples], reward_mode=self.config.edit_reward)
                if online_updates:
                    for row, (weight, norm) in zip(edits, online_updates, strict=True):
                        row.update(policy_weight=weight, score_gradient_norm=norm)
                all_rewards = [row.get("reward", row["gain"]) for row in edits]
            elif reference_mode:
                reference = gp_scores[tree_to_string(simplify_tree(self.initial_trees[0]))]
                customers = customer_total(batch)
                all_rewards = [improvement(score, reference, customers) for score in initial_fitness]
            else:
                all_rewards = rank_rewards(initial_fitness)
            rewards = torch.tensor(
                all_rewards, dtype=torch.float32, device=self.device
            ).detach()
            reward_mean = float(rewards.mean().item())
            reward_std = float(rewards.std(unbiased=False).item())
            if edit_mode or reference_mode:
                baseline_for_loss = 0.0
                advantages = rewards
            else:
                baseline_for_loss = (
                    reward_mean
                    if self.config.advantage_mode == "batch_standardize" or self.baseline is None
                    else self.baseline
                )
                advantages = normalized_advantages(
                    rewards, baseline_for_loss, self.config.advantage_mode
                )
            log_probs = torch.stack([sample.log_probability for sample in samples])
            sample_entropy = torch.stack([sample.entropy for sample in samples]).mean()
            if online_updates:
                advantages = rewards.new_tensor([weight for weight, _ in online_updates])
            policy_loss = -(advantages * log_probs).mean() * float(self.config.use_reinforce)

            elite_count = max(1, math.ceil(len(final_population) * self.config.elite_fraction))
            pairs = list(zip(final_fitness, final_population))
            if edit_mode:
                pairs.extend(zip(initial_fitness, on_policy_trees))
            screened_elites = screen_elites(
                pairs, self.evaluator, screening_instances, self.config, self.archive
            )
            elite_trees = _behaviorally_diverse_elites(
                screened_elites, elite_count, screening_instances, self.evaluator
            )
            transformer_train_started = time.perf_counter()
            elite_log_probs, elite_nll, teacher_entropy = self.model.teacher_forced(elite_trees)
            elite_weights = None
            if self.config.gain_weighted_elites:
                elite_nll, elite_weights = weighted_elite_nll(
                    elite_log_probs, elite_trees, screened_elites, customer_total(screening_instances)
                )
            entropy = teacher_entropy if online_updates else 0.5 * (sample_entropy + teacher_entropy)
            weighted_elite_loss = self.config.alpha * elite_nll
            # Online actions have already been consumed. Never replay them in Adam.
            joint_policy = elite_nll * 0.0 if online_updates else policy_loss
            loss = joint_policy + weighted_elite_loss - self.config.beta * entropy
            parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
            policy_gradient_norm, elite_gradient_norm, gradient_cosine = _branch_gradient_metrics(
                joint_policy, weighted_elite_loss, parameters
            )
            if online_updates:
                policy_gradient_norm = sum(abs(w) * n for w, n in online_updates) / len(online_updates)
                gradient_cosine = None

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip))
            self.optimizer.step()
            transformer_train_seconds = time.perf_counter() - transformer_train_started
            self.baseline = (
                reward_mean
                if self.baseline is None
                else self.config.baseline_decay * self.baseline + (1 - self.config.baseline_decay) * reward_mean
            )

            validation_fitness: Fitness | None = None
            previously_validated = set(self.validated or ())
            did_validate = cycle % self.config.validation_interval == 0 or cycle == self.config.cycles
            if did_validate:
                validation_fitness, validation_tree = self._validate(
                    screening_instances, validation_instances
                )
                if self.best_validation_fitness is None or validation_fitness < self.best_validation_fitness:
                    self.best_validation_fitness = validation_fitness
                    self.best_tree = validation_tree

            self.completed_cycles = cycle
            current_best, current_tree = min(pairs, key=lambda item: item[0])
            population_expressions = [tree_to_string(tree) for tree in final_population]
            behavior_fingerprints = [
                behavior_fingerprint(tree, behavior_probe, self.evaluator)
                for tree in final_population
            ]
            random_fitness = [
                self.evaluator.fitness(tree, batch, phase="diagnostic")
                for tree in random_seed_trees
            ]
            random_median = (
                sorted(random_fitness)[len(random_fitness) // 2] if random_fitness else None
            )
            neural_better_than_random = (
                sum(fitness < random_median for fitness in initial_fitness) / len(initial_fitness)
                if random_median is not None and initial_fitness else None
            )
            final_elite_expressions = {
                tree_to_string(tree) for tree in elite_trees
            }
            archive_seed_fitness = [
                list(gp_scores[tree_to_string(tree)])
                for tree in archive_seed_trees
                if tree_to_string(tree) in gp_scores
            ]
            reward_counts = Counter(all_rewards)
            tied_pairs = sum(count * (count - 1) // 2 for count in reward_counts.values())
            total_pairs = len(initial_fitness) * (len(initial_fitness) - 1) // 2
            stats = _stats_delta(stats_before, self.evaluator.stats)
            log = {
                "cycle": cycle,
                "route_backend": self.evaluator.runtime_info["selected"],
                "batch_instances": [instance.name.upper() for instance in batch],
                "loss": float(loss.detach().item()),
                "policy_loss": float(policy_loss.detach().item()),
                "elite_nll": float(elite_nll.detach().item()),
                "entropy": float(entropy.detach().item()),
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "neural_reward_tie_rate": tied_pairs / max(1, total_pairs),
                "neural_mean_vehicles": sum(f.mean_vehicles for f in initial_fitness) / len(initial_fitness),
                "neural_mean_normalized_distance": (
                    sum(f.mean_normalized_distance for f in initial_fitness) / len(initial_fitness)
                ),
                "baseline_ewma": float(self.baseline),
                "advantage_mode": self.config.advantage_mode,
                "baseline_for_loss": float(baseline_for_loss),
                "advantage_mean": float(advantages.mean().item()),
                "advantage_std": float(advantages.std(unbiased=False).item()),
                "train_fitness": list(current_best),
                "validation_fitness": _fitness_json(validation_fitness),
                "feasibility_rate": 1.0 - current_best.infeasible_instances / len(batch),
                "mean_vehicles": current_best.mean_vehicles,
                "mean_normalized_distance": current_best.mean_normalized_distance,
                "best_expression": tree_to_string(current_tree),
                "expression_length": tree_size(current_tree),
                "expression_depth": tree_depth(current_tree),
                "population_diversity": len(set(population_expressions)) / len(population_expressions),
                "behavior_diversity": len(set(behavior_fingerprints)) / len(behavior_fingerprints),
                "seen_training_instances": len(self.seen_training_instances),
                "training_coverage": len(self.seen_training_instances) / len(train_instances),
                "gradient_step": cycle,
                "neural_unique_samples": len(neural_expressions),
                "neural_expressions": sorted(neural_expressions | {
                    tree_to_string(simplify_tree(tree)) for tree in on_policy_trees
                }),
                "neural_seed_count": 0 if edit_mode else len(on_policy_trees),
                "archive_seed_pool_size": archive_seed_pool_size,
                "archive_seed_count": len(archive_seed_trees),
                "archive_seed_fitness": archive_seed_fitness,
                "random_seed_count": len(random_seed_trees),
                "initial_seed_count": self.config.population_size,
                "neural_direct_survival_rate": None if edit_mode else (
                    sum(expression in neural_expressions for expression in population_expressions)
                    / len(population_expressions)
                ),
                "neural_better_than_random_rate": neural_better_than_random,
                "neural_direct_elite_count": len(final_elite_expressions & neural_expressions),
                "fitness_requests": stats["fitness_requests"],
                "unique_evaluations": stats["unique_evaluations"],
                "instance_evaluations": stats["instance_evaluations"],
                "train_instance_requests": stats["train_instance_requests"],
                "screening_instance_requests": stats["screening_instance_requests"],
                "validation_instance_requests": stats["validation_instance_requests"],
                "diagnostic_instance_requests": stats["diagnostic_instance_requests"],
                "train_instance_evaluations": stats["train_instance_evaluations"],
                "screening_instance_evaluations": stats["screening_instance_evaluations"],
                "validation_instance_evaluations": stats["validation_instance_evaluations"],
                "diagnostic_instance_evaluations": stats["diagnostic_instance_evaluations"],
                "cache_hits": stats["cache_hits"],
                "transformer_sample_seconds": transformer_sample_seconds,
                "transformer_train_seconds": transformer_train_seconds,
                "gp_seconds": gp_seconds,
                "evaluator_seconds": stats["evaluator_seconds"],
                "wall_seconds": time.perf_counter() - wall_started,
                "gradient_norm": gradient_norm,
                "policy_gradient_norm": policy_gradient_norm,
                "elite_gradient_norm": elite_gradient_norm,
                "gradient_cosine": gradient_cosine,
                "gp_generation_best": [list(value) for value in generation_best],
            }
            if edit_mode or self.config.gain_weighted_elites:
                log.update({
                    "edits": edits,
                    "gp_best_before_edits": list(min(gp_scores.values())) if edits else None,
                    "screened_elites": [[tree_to_string(t), list(f)] for f, t in screened_elites],
                    "elite_trees": [tree_to_string(t) for t in elite_trees],
                    "elite_weights": elite_weights,
                })
            if self.config.learn_edit_sites:
                log["edit_parents"] = list(dict.fromkeys(tree_to_string(t) for _, t in contexts))
            if self.validated is not None:
                log["validated_now"] = sorted(tree_to_string(t) for t in self.validated - previously_validated)
            if online_updates:
                log["online_steps"] = sum(weight != 0.0 for weight, _ in online_updates)
            self.logs.append(log)
            self.save_checkpoint(last_checkpoint, seed, split_manifest)
            if did_validate and self.best_tree is not None and validation_fitness == self.best_validation_fitness:
                self.save_checkpoint(best_checkpoint, seed, split_manifest)
            print(json.dumps(log, ensure_ascii=False), flush=True)

        self._write_outputs(output_dir, seed, split_manifest)
        return TrainingResult(
            seed=seed,
            completed_cycles=self.completed_cycles,
            best_validation_fitness=self.best_validation_fitness,
            best_tree=self.best_tree,
            best_checkpoint=best_checkpoint if best_checkpoint.exists() else None,
            last_checkpoint=last_checkpoint,
            logs=self.logs,
            archive=self.archive,
            training_instance_names=tuple(i.name.lower() for i in train_instances),
            validation_instance_names=tuple(i.name.lower() for i in validation_instances),
        )

    def _guide_trees(self) -> list[Tree]:
        screened = sorted(
            (entry for entry in self.archive.values() if entry["screening_fitness"] is not None),
            key=lambda entry: (entry["screening_fitness"], tree_to_string(entry["tree"])),
        )
        archive_guides = screened[:self.config.elite_screening_candidates]
        return list(dict.fromkeys([*self.initial_trees, *(entry["tree"] for entry in archive_guides)]))

    def _replacement_samples(self, cycle: int) -> list[GeneratedExpression]:
        sites = [(tree, path) for tree in self._guide_trees() for path in tree_paths(tree) if path]
        guided = self.config.guided_samples if sites else 0
        offset = (cycle - 1) * guided
        samples = [self.model.sample_replacement(*sites[(offset + index) % len(sites)])
                   for index in range(guided)]
        return samples + self.model.generate(self.config.transformer_samples - guided)

    def _guided_prefixes(self, cycle: int) -> list[tuple[int, ...]] | None:
        guides = self._guide_trees()
        if self.config.guided_mode == "additive_feature":
            if not self.grammar.features:
                return None
            # Leave exactly one feature to sample after an intact parent. Both
            # orientations are legal and use the existing grammar and tree budget.
            cuts = dict.fromkeys(
                (self.grammar.token_to_id[op], *self.grammar.encode_expression(tree, include_special=False))
                for tree in guides
                if tree_depth(tree) < self.grammar.max_depth
                and tree_size(tree) + 2 <= self.grammar.max_tokens
                for op in ("add", "sub")
            )
        else:
            cuts = dict.fromkeys(
                tuple(self.grammar.encode_expression(tree, include_special=False)[:-1])
                for tree in guides if isinstance(tree, tuple)
            )
        if not cuts:
            return None
        candidates = list(cuts)
        guided = self.config.guided_samples
        offset = (cycle - 1) * guided
        return [
            *(candidates[(offset + index) % len(candidates)] for index in range(guided)),
            *([()] * (self.config.transformer_samples - guided)),
        ]

    def _write_outputs(self, output_dir: Path, seed: int, split_manifest: dict[str, str]) -> None:
        (output_dir / "config.json").write_text(
            json.dumps(self.config.to_dict(), indent=2), encoding="utf-8"
        )
        (output_dir / "vocabulary.json").write_text(
            json.dumps(list(self.grammar.vocab), indent=2), encoding="utf-8"
        )
        (output_dir / "split_manifest.json").write_text(
            json.dumps(split_manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        serial_archive = []
        for expression, item in sorted(self.archive.items()):
            observations = [
                {
                    "batch_id": batch_id,
                    "fitness": list(observation["fitness"]),
                    "cycle": observation["cycle"],
                    "instances": list(observation["instances"]),
                }
                for batch_id, observation in sorted(item["observations"].items())
            ]
            serial_archive.append(
                {
                    "expression": expression,
                    "tokens": item["tokens"],
                    "observations": observations,
                    "screening_fitness": _fitness_json(item.get("screening_fitness")),
                    "screening_batch_id": item.get("screening_batch_id"),
                }
            )
        (output_dir / "candidate_archive.json").write_text(
            json.dumps(serial_archive, indent=2), encoding="utf-8"
        )
        summary = {
            "seed": seed,
            "routing_runtime": self.evaluator.runtime_info,
            "completed_cycles": self.completed_cycles,
            "best_validation_fitness": _fitness_json(self.best_validation_fitness),
            "best_expression": tree_to_string(self.best_tree) if self.best_tree is not None else None,
            "seen_training_instances": sorted(self.seen_training_instances),
            "screening_instance_names": list(self.screening_instance_names),
            "training_coverage_count": len(self.seen_training_instances),
            "training_coverage_rate": (
                self.logs[-1]["training_coverage"] if self.logs else 0.0
            ),
            "gradient_steps": self.completed_cycles,
            "online_steps": sum(row.get("online_steps", 0) for row in self.logs),
            "imitation_warmup_steps": self.config.imitation_warmup_steps,
        }
        (output_dir / "training_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        if self.best_tree is not None:
            (output_dir / "final_heuristic.txt").write_text(
                tree_to_string(self.best_tree) + "\n", encoding="utf-8"
            )
        if self.logs:
            with (output_dir / "learning_curves.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.logs[0].keys())
                writer.writeheader()
                for row in self.logs:
                    writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
