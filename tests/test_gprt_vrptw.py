from __future__ import annotations

import json
import random
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from dvrpsim_drone.data import DroneInstance, Settings
from dvrpsim_drone.evaluator import DynamicEvaluator, DynamicFitness as Fitness
from dvrpsim_drone.simulator import DispatchConfig
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.evaluator import compile_tree
from gprt_vrptw.gp import crossover, mutate, valid
from gprt_vrptw.grammar import (
    ARITY,
    DRONE_FEATURES,
    Grammar,
    prefix_to_tree,
    safe_evaluate,
    tree_depth,
    tree_to_prefix,
)
from gprt_vrptw.selection import (
    quota_candidates,
    record_observation,
    screen_archive,
    select_archive_seeds,
)
from gprt_vrptw.trainer import GPRTTrainer, normalized_advantages, seed_everything
from gprt_vrptw.transformer import CausalTransformer
from gprt_vrptw.instances import Customer


def tiny_instance(name: str = "tiny", sha: str = "tiny") -> DroneInstance:
    return DroneInstance(
        name=name,
        path=Path(f"{name}.csv"),
        max_vehicles=2,
        capacity=2,
        customers=(
            Customer(0, 0, 0, 0, 0, 100, 0),
            Customer(1, 1, 0, 1, 0, 20, 1),
            Customer(2, 2, 0, 1, 5, 20, 1),
            Customer(3, 8, 0, 1, 0, 20, 1),
        ),
        sha256=sha,
        source="synthetic",
        release=(0, 0, 0, 0),
        drone_allowed=(False, True, True, True),
        layout="tiny",
    )


def tiny_evaluator() -> DynamicEvaluator:
    settings = Settings(1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 30.0, 1.0, 1.0)
    return DynamicEvaluator(settings, DispatchConfig(), 0.0001)


def tiny_config(cycles: int = 2) -> GPRTConfig:
    return GPRTConfig(
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        dropout=0.1,
        max_tokens=7,
        max_depth=2,
        population_size=4,
        transformer_samples=2,
        tournament_size=2,
        elite_count=1,
        gp_generations=1,
        cycles=cycles,
        batch_size_instances=1,
        validation_interval=2,
        validation_candidates=2,
    )


class GrammarTests(unittest.TestCase):
    def test_tree_prefix_round_trip_and_semantics(self) -> None:
        tree = ("if_else", ("ge", "slack", 0.0), ("add", "extra_truck_km", 0.5), ("pdiv", "extra_drone_km", 2.0))
        tokens = tree_to_prefix(tree)
        restored = prefix_to_tree(tokens)
        self.assertEqual(restored, tree)
        values = {name: 0.25 for name in Grammar().vocab if name not in ARITY}
        self.assertEqual(safe_evaluate(tree, values), safe_evaluate(restored, values))

    def test_arity_and_grammar_mask(self) -> None:
        grammar = Grammar(max_tokens=7, max_depth=2)
        state = grammar.initial_state()
        self.assertNotIn("EOS", grammar.valid_tokens(state))
        grammar.step(state, "add")
        self.assertEqual(len(state.pending_depths), 2)
        grammar.step(state, "extra_truck_km")
        self.assertEqual(len(state.pending_depths), 1)
        grammar.step(state, "extra_drone_km")
        self.assertEqual(grammar.valid_tokens(state), ["EOS"])
        with self.assertRaises(ValueError):
            prefix_to_tree(["add", "extra_truck_km"])

    def test_depth_and_length_limits(self) -> None:
        grammar = Grammar(max_tokens=3, max_depth=1)
        self.assertTrue(grammar.validate_expression(["add", "extra_truck_km", "extra_drone_km"]))
        self.assertFalse(grammar.validate_expression(["add", "add", "demand", "demand", "demand"]))
        state = grammar.initial_state()
        grammar.step(state, "add")
        self.assertTrue(all(token not in ARITY for token in grammar.valid_tokens(state)))

    def test_protected_division_and_logic(self) -> None:
        values = {"demand": 3.0, "slack": -1.0}
        self.assertEqual(safe_evaluate(("pdiv", "demand", 0.0), values), 3.0)
        self.assertEqual(safe_evaluate(("ge", "demand", 2.0), values), 1.0)
        self.assertEqual(safe_evaluate(("le", "demand", 2.0), values), 0.0)
        self.assertEqual(safe_evaluate(("and", 1.0, 0.0), values), 0.0)
        self.assertEqual(safe_evaluate(("or", 0.0, -1.0), values), 1.0)
        self.assertEqual(safe_evaluate(("if_else", 1.0, 2.0, -1.0), values), 2.0)

    def test_gp_operators_remain_valid(self) -> None:
        grammar = Grammar(max_tokens=15, max_depth=3)
        rng = random.Random(9)
        for _ in range(50):
            a, b = grammar.random_tree(rng), grammar.random_tree(rng)
            self.assertTrue(valid(crossover(a, b, rng, grammar), grammar))
            self.assertTrue(valid(mutate(a, rng, grammar), grammar))

    def test_compiled_evaluator_matches_tree_interpreter(self) -> None:
        grammar = Grammar(max_tokens=31, max_depth=4)
        rng = random.Random(91)
        values = {name: rng.uniform(-2, 2) for name in grammar.vocab if name not in ARITY}
        vector = tuple(values[name] for name in DRONE_FEATURES)
        for _ in range(100):
            tree = grammar.random_tree(rng)
            self.assertAlmostEqual(compile_tree(tree)(vector), safe_evaluate(tree, values), places=10)

class TransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        seed_everything(123)
        self.config = tiny_config()
        self.grammar = Grammar(self.config.max_tokens, self.config.max_depth)
        self.model = CausalTransformer(self.grammar, self.config)
        self.model.eval()

    def test_causal_mask_blocks_future(self) -> None:
        a = torch.tensor([[self.grammar.bos_id, self.grammar.token_to_id["add"], self.grammar.token_to_id["extra_truck_km"]]])
        b = torch.tensor([[self.grammar.bos_id, self.grammar.token_to_id["add"], self.grammar.token_to_id["extra_drone_km"]]])
        with torch.no_grad():
            logits_a, logits_b = self.model(a), self.model(b)
        self.assertTrue(torch.equal(logits_a[:, :2], logits_b[:, :2]))

    def test_padding_mask_is_independent(self) -> None:
        short = torch.tensor([[self.grammar.bos_id, self.grammar.token_to_id["extra_truck_km"]]])
        padded = torch.tensor([[self.grammar.bos_id, self.grammar.token_to_id["extra_truck_km"], self.grammar.pad_id]])
        with torch.no_grad():
            a = self.model(short)
            b = self.model(padded, padded.eq(self.grammar.pad_id))
        self.assertTrue(torch.allclose(a, b[:, :2], atol=1e-6, rtol=0))

    def test_sampling_always_valid_and_bounded(self) -> None:
        with torch.no_grad():
            samples = self.model.generate(40)
        for sample in samples:
            tokens = [self.grammar.id_to_token[i] for i in sample.token_ids]
            self.assertTrue(self.grammar.validate_expression(tokens))
            self.assertLessEqual(len(tokens), self.config.max_tokens)
            self.assertLessEqual(tree_depth(sample.tree), self.config.max_depth)

    def test_teacher_forced_log_probability(self) -> None:
        trees = ["extra_truck_km", ("add", "extra_truck_km", 1.0)]
        log_probs, nll, entropy = self.model.teacher_forced(trees)
        self.assertEqual(tuple(log_probs.shape), (2,))
        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertGreater(float(nll.detach()), 0)
        self.assertGreater(float(entropy.detach()), 0)

    def test_teacher_forcing_matches_sampling_temperature(self) -> None:
        self.config.temperature = 0.5
        with torch.no_grad():
            sample = self.model.generate(1, greedy=True)[0]
            recomputed = self.model.teacher_forced([sample.tree])[0][0]
        self.assertTrue(torch.allclose(sample.log_probability, recomputed, atol=1e-6, rtol=0))

    def test_guided_sampling_scores_only_the_sampled_suffix(self) -> None:
        prefix = tuple(self.grammar.token_to_id[token] for token in ("sub", "extra_truck_km"))
        state = self.grammar.initial_state()
        history = [self.grammar.bos_id]
        with torch.no_grad():
            sample = self.model.generate(1, greedy=True, prefixes=[prefix])[0]
            prefix_log_probability = 0.0
            for token_id in prefix:
                valid_ids = self.grammar.valid_token_ids(state)
                logits = self.model(torch.tensor([history]))[0, -1, valid_ids]
                prefix_log_probability += logits.log_softmax(dim=0)[valid_ids.index(token_id)]
                self.grammar.step(state, self.grammar.id_to_token[token_id])
                history.append(token_id)
            full_log_probability = self.model.teacher_forced([sample.tree])[0][0]
        self.assertEqual(sample.token_ids[:len(prefix)], prefix)
        self.assertTrue(torch.allclose(sample.log_probability + prefix_log_probability,
                                       full_log_probability, atol=1e-6, rtol=0))

    def test_reinforce_toy_update_moves_probability(self) -> None:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        good, bad = "extra_truck_km", "extra_drone_km"
        before = self.model.teacher_forced([good, bad])[0].detach()
        for _ in range(8):
            log_probs, _, _ = self.model.teacher_forced([good, bad])
            loss = -(torch.tensor([1.0, -1.0]) * log_probs).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        after = self.model.teacher_forced([good, bad])[0].detach()
        self.assertGreater(float(after[0] - after[1]), float(before[0] - before[1]))

    def test_additive_guidance_keeps_parent_and_scores_the_feature_choice(self) -> None:
        self.config.guided_mode = "additive_feature"
        self.config.guided_samples = 1
        parent = ("add", "extra_truck_km", "service_wait")
        trainer = GPRTTrainer(self.config, evaluator=tiny_evaluator(), grammar=self.grammar, initial_trees=(parent,))
        feature_ids = [self.grammar.token_to_id[name] for name in self.grammar.features]
        for cycle, op in enumerate(("add", "sub"), start=1):
            prefixes = trainer._guided_prefixes(cycle)
            self.assertEqual(prefixes[1], ())
            sample, free = self.model.generate(2, prefixes=prefixes)
            self.assertEqual(sample.tree[:2], (op, parent))
            self.assertIn(sample.tree[2], self.grammar.features)
            inputs = torch.tensor([[self.grammar.bos_id, *prefixes[0]]])
            logits = self.model(inputs)[0, -1, feature_ids] / self.config.temperature
            expected = logits.log_softmax(0)[self.grammar.features.index(sample.tree[2])]
            torch.testing.assert_close(sample.log_probability, expected)
            torch.testing.assert_close(free.log_probability, self.model.teacher_forced([free.tree])[0][0])

    def test_additive_guidance_falls_back_when_parent_fills_grammar(self) -> None:
        self.config.max_tokens = 3
        self.config.max_depth = 1
        self.config.guided_mode = "additive_feature"
        self.config.guided_samples = 1
        full = ("sub", "extra_truck_km", "service_wait")
        trainer = GPRTTrainer(self.config, evaluator=tiny_evaluator(), initial_trees=(full,))
        self.assertIsNone(trainer._guided_prefixes(1))


class ProtocolTests(unittest.TestCase):


    def test_incomplete_train_coverage_is_rejected(self) -> None:
        config = tiny_config(cycles=1)
        train = [tiny_instance("a", "a"), tiny_instance("b", "b")]
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "covers only"):
                GPRTTrainer(config, evaluator=tiny_evaluator()).train(
                    train,
                    [tiny_instance("val", "val")],
                    seed=1,
                    output_dir=Path(temp),
                    split_manifest={"a": "train", "b": "train", "val": "validation"},
                )

    def test_ewma_advantage_is_not_cancelled_by_centering(self) -> None:
        rewards = torch.tensor([0.0, 1.0])
        ewma = normalized_advantages(rewards, 0.25, "ewma_scale")
        standardized = normalized_advantages(rewards, 0.25, "batch_standardize")
        self.assertNotAlmostEqual(float(ewma.mean()), 0.0)
        self.assertAlmostEqual(float(standardized.mean()), 0.0)

    def test_archive_quota_includes_different_batches(self) -> None:
        archive = {}
        easy, hard = tiny_instance("easy", "easy"), tiny_instance("hard", "hard")
        record_observation(archive, "extra_truck_km", Fitness(0, 0, 1, 1, 1), 1, [easy])
        record_observation(archive, "extra_drone_km", Fitness(0, 0, 9, 9, 1), 2, [hard])
        chosen = quota_candidates(archive, 2)
        self.assertEqual({item["tree"] for item in chosen}, {"extra_truck_km", "extra_drone_km"})

    def test_archive_seeds_require_common_screening_and_exclude_neural_duplicates(self) -> None:
        archive = {}
        old_batch = tiny_instance("old", "old")
        screening = [tiny_instance("screen", "screen")]
        record_observation(archive, "extra_truck_km", Fitness(0, 0, 1, 1, 1), 1, [old_batch])
        record_observation(archive, "extra_drone_km", Fitness(0, 0, 2, 2, 1), 1, [old_batch])
        evaluator = tiny_evaluator()
        self.assertEqual(
            select_archive_seeds(archive, evaluator, screening, screening, 1)[0],
            [],
        )
        screen_archive(archive, evaluator, screening, 2)
        selected, pool_size = select_archive_seeds(
            archive,
            evaluator,
            screening,
            screening,
            1,
            excluded_expressions={"extra_truck_km"},
        )
        self.assertEqual(pool_size, 1)
        self.assertEqual(selected, ["extra_drone_km"])

    def test_archive_seeding_replaces_random_seed_and_is_reevaluated(self) -> None:
        train = [tiny_instance("a", "a"), tiny_instance("b", "b")]
        validation = [tiny_instance("val", "val")]
        config = tiny_config(cycles=2)
        config.validation_interval = 1
        config.archive_seed_count = 1
        with tempfile.TemporaryDirectory() as temp:
            trainer = GPRTTrainer(config, evaluator=tiny_evaluator())
            trainer.train(
                train,
                validation,
                seed=17,
                output_dir=Path(temp),
                split_manifest={"a": "train", "b": "train", "val": "validation"},
            )
            second = trainer.logs[1]
            self.assertEqual(second["archive_seed_count"], 1)
            self.assertEqual(second["initial_seed_count"], config.population_size)
            self.assertEqual(
                second["neural_seed_count"]
                + second["archive_seed_count"]
                + second["random_seed_count"],
                config.population_size,
            )
            self.assertEqual(len(second["archive_seed_fitness"]), 1)


    def test_checkpoint_resume_is_exact(self) -> None:
        train = [tiny_instance("train", "train")]
        validation = [tiny_instance("val", "val")]
        manifest = {"train": "train", "val": "validation", "secret-test": "test"}
        config = tiny_config(cycles=2)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            full = GPRTTrainer(config, evaluator=tiny_evaluator())
            result_full = full.train(train, validation, seed=77, output_dir=root / "full", split_manifest=manifest)
            interrupted = GPRTTrainer(config, evaluator=tiny_evaluator())
            save_checkpoint = interrupted.save_checkpoint

            def interrupt_after_checkpoint(path, seed, split_manifest):
                save_checkpoint(path, seed, split_manifest)
                if interrupted.completed_cycles == 1:
                    raise RuntimeError("simulated interruption after checkpoint")

            with patch.object(interrupted, "save_checkpoint", side_effect=interrupt_after_checkpoint):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    interrupted.train(
                        train, validation, seed=77, output_dir=root / "resume",
                        split_manifest=manifest,
                    )
            resumed = GPRTTrainer(config, evaluator=tiny_evaluator())
            result_resumed = resumed.train(
                train,
                validation,
                seed=77,
                output_dir=root / "resume",
                split_manifest=manifest,
                resume=root / "resume" / "last.pt",
            )
            self.assertEqual(result_full.best_tree, result_resumed.best_tree)
            self.assertEqual(result_full.best_validation_fitness, result_resumed.best_validation_fitness)
            for key, value in full.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.model.state_dict()[key]), key)
            archive = json.loads((root / "resume" / "candidate_archive.json").read_text())
            self.assertTrue(archive)
            self.assertIn("observations", archive[0])
            self.assertIn("batch_id", archive[0]["observations"][0])
            summary = json.loads((root / "resume" / "training_summary.json").read_text())
            self.assertEqual(summary["training_coverage_rate"], 1.0)
            self.assertEqual(summary["screening_instance_names"], ["train"])

    def test_same_seed_reproduces_model(self) -> None:
        train = [tiny_instance("train", "train")]
        validation = [tiny_instance("val", "val")]
        config = tiny_config(cycles=1)
        with tempfile.TemporaryDirectory() as temp:
            states = []
            trees = []
            for index in range(2):
                trainer = GPRTTrainer(config, evaluator=tiny_evaluator())
                result = trainer.train(
                    train,
                    validation,
                    seed=88,
                    output_dir=Path(temp) / str(index),
                    split_manifest={"train": "train", "val": "validation"},
                )
                states.append({k: v.clone() for k, v in trainer.model.state_dict().items()})
                trees.append(result.best_tree)
            self.assertEqual(trees[0], trees[1])
            self.assertTrue(all(torch.equal(states[0][key], states[1][key]) for key in states[0]))

if __name__ == "__main__":
    unittest.main()
