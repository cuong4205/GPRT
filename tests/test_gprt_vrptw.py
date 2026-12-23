from __future__ import annotations

import io
import json
import math
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch
from pathlib import Path

import torch

from dvrpsim_drone.audit import audit_episode
from dvrpsim_drone.data import DroneInstance, Settings, perturb_geometry
from dvrpsim_drone.evaluator import DynamicEvaluator, DynamicFitness as Fitness
from dvrpsim_drone.simulator import DispatchConfig, run_episode
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.evaluator import compile_tree
from gprt_vrptw.gp import crossover, mutate, run_gp_baseline, valid
from gprt_vrptw.grammar import (
    ARITY,
    DRONE_FEATURES,
    Grammar,
    prefix_to_tree,
    safe_evaluate,
    subtree_at,
    tree_depth,
    tree_size,
    tree_to_prefix,
    tree_to_string,
)
from gprt_vrptw.selection import (
    quota_candidates,
    record_observation,
    screen_archive,
    select_archive_seeds,
    validation_candidates,
)
from gprt_vrptw.improvement import (
    EditSite, customer_total, edit_contexts, edit_features, edit_log, gp_best_reward, gp_margin_reward,
    improvement, site_options,
)
from gprt_vrptw.trainer import (
    GPRTTrainer, normalized_advantages, seed_everything, weighted_elite_nll,
)
from gprt_vrptw.transformer import CausalTransformer
from gprt_vrptw.instances import Customer
from gprt_vrptw.splits import training_batch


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


def test_independent_trace_verifies_delivery_and_distances():
    instance = tiny_instance()
    evaluator = tiny_evaluator()
    episode = run_episode(instance, evaluator.settings, evaluator.dispatch, "extra_cost", capture_events=True)
    audit_episode(instance, evaluator.settings, episode)
    with unittest.TestCase().assertRaisesRegex(ValueError, "reported distance disagree"):
        audit_episode(instance, evaluator.settings, replace(episode, truck_km=episode.truck_km + 1))


def test_spatial_variation_preserves_orders_and_recomputes_distances():
    original = tiny_instance()
    distance = original.distance(0, 1)
    shifted = perturb_geometry(original, 10, 0.1)
    assert shifted == perturb_geometry(original, 10, 0.1)
    assert shifted.sha256 != perturb_geometry(original, 11, 0.1).sha256
    assert shifted.layout != original.layout and shifted.depot == original.depot
    assert shifted.release == original.release and shifted.drone_allowed == original.drone_allowed
    assert shifted.distance(0, 1) != distance
    for old, new in zip(original.customers, shifted.customers, strict=True):
        assert replace(new, x=old.x, y=old.y) == old
    evaluator = tiny_evaluator()
    episode = run_episode(shifted, evaluator.settings, evaluator.dispatch, "extra_cost", capture_events=True)
    audit_episode(shifted, evaluator.settings, episode)


def test_training_stress_changes_only_one_batch_per_block_and_its_identity():
    instances = [tiny_instance(str(i), f"hash-{i}") for i in range(4)]
    batches = [[instance] for instance in instances]
    for cycle in range(1, 17):
        original = instances[(cycle - 1) % 4]
        standard, = training_batch(batches, cycle, None)
        stressed, = training_batch(batches, cycle, 1)
        assert standard is original
        assert stressed.name == original.name and stressed.customers == original.customers
        if cycle in (1, 6, 11, 16):
            assert stressed.max_vehicles == 1 and stressed.sha256 != original.sha256
            assert stressed == training_batch(batches, cycle, 1)[0]
        else:
            assert stressed is original


def test_subtree_replacement_preserves_siblings_and_respects_the_short_budget():
    config = tiny_config()
    config.max_tokens = 19
    config.max_depth = 4
    config.guided_samples = 1
    config.guided_mode = "subtree_replacement"
    parent = ("sub", ("max", "extra_cost", "service_delay"), "min_route_slack")
    trainer = GPRTTrainer(config, evaluator=tiny_evaluator(), initial_trees=(parent,))
    model = trainer.model.eval()
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.bias[trainer.grammar.token_to_id["add"]] = 10
    guided, free = trainer._replacement_samples(2)
    assert guided.tree[0] == parent[0]
    assert guided.tree[1][0] == parent[1][0]
    assert guided.tree[1][2] == parent[1][2]
    assert guided.tree[2] == parent[2]
    assert 1 <= tree_size(guided.tree[1][1]) <= 7
    for sample in (guided, free):
        assert trainer.grammar.validate_expression(tree_to_prefix(sample.tree))
        assert torch.isfinite(sample.log_probability)


def test_reference_reward_uses_same_batch_seed_without_extra_simulations(tmp_path):
    config = tiny_config(cycles=1)
    config.advantage_mode = "reference_delta"
    config.stress_train_fleet = 1
    train, validation = [tiny_instance("train", "train")], [tiny_instance("validation", "val")]
    initial = ("extra_cost",)
    evaluator = tiny_evaluator()
    trainer = GPRTTrainer(config, evaluator=evaluator, initial_trees=initial)
    result = trainer.train(train, validation, seed=8, output_dir=tmp_path,
                           split_manifest={"train": "train", "validation": "validation"})
    baseline = tiny_evaluator()
    run_gp_baseline(train, validation, config, 8, evaluator=baseline, initial_trees=initial)
    assert evaluator.stats.train_instance_requests == baseline.stats.train_instance_requests
    assert result.logs[0]["baseline_for_loss"] == 0
    assert all(key[2] == 2 for key in evaluator.cache if key[1] == "val")
    assert any(key[2] == 1 for key in evaluator.cache)


def test_gp_reuses_train_elites_before_final_validation():
    config = tiny_config()
    config.archive_seed_count = 1
    config.validation_interval = config.cycles
    config.reuse_screened_elites = True
    evaluator = tiny_evaluator()
    train = [tiny_instance("train", "train")]
    observations = []

    def observe(archive, *args, **kwargs):
        observations.append((sum(entry['screening_fitness'] is not None for entry in archive.values()),
                             evaluator.stats.validation_instance_requests))
        return select_archive_seeds(archive, *args, **kwargs)

    with patch("gprt_vrptw.gp.select_archive_seeds", side_effect=observe):
        run_gp_baseline(train, [tiny_instance("validation", "val")], config, 7,
                        evaluator=evaluator, initial_trees=("extra_cost",))
    assert observations[0] == (0, 0)
    assert observations[1][0] > 0 and observations[1][1] == 0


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


class ParentEditTests(unittest.TestCase):
    def setUp(self):
        self.config = tiny_config()
        self.config.gp_generations = 2
        self.config.guided_mode = "additive_feature"
        self.config.guided_samples = self.config.transformer_samples
        self.config.advantage_mode = "parent_delta"
        self.config.reuse_screened_elites = True
        self.config.gain_weighted_elites = True
        self.config.elite_fraction = 0.5
        self.config.elite_screening_candidates = 4
        self.config.archive_seed_count = 1
        self.ref = Fitness(0, 0.10, 20, 10, 0.001)

    def test_paired_subtree_control_shares_contexts_and_budget(self):
        self.config.guided_mode = "subtree_replacement"
        self.config.edit_reward = "gp_margin"
        train, validation = [tiny_instance("train", "train")], [tiny_instance("val", "val")]
        initial = (("sub", "extra_cost", "slack"),)
        gp_eval, neural_eval = tiny_evaluator(), tiny_evaluator()
        progress = io.StringIO()
        with redirect_stdout(progress):
            run_gp_baseline(train, validation, self.config, 62, evaluator=gp_eval,
                            initial_trees=initial, progress=True)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            result = GPRTTrainer(self.config, evaluator=neural_eval, initial_trees=initial).train(
                train, validation, seed=62, output_dir=Path(directory),
                split_manifest={"train": "train", "val": "validation"},
            )
        first_gp = json.loads(progress.getvalue().splitlines()[0])["edits"]
        first_neural = result.logs[0]["edits"]
        for baseline, learned in zip(first_gp, first_neural, strict=True):
            for field in ("parent", "path", "parent_fitness", "operator"):
                self.assertEqual(baseline[field], learned[field])
            self.assertEqual(learned["operator"], "replace_subtree")
            self.assertIn("reward", learned)
        for phase in ("train_instance_requests", "screening_instance_requests", "validation_instance_requests"):
            self.assertEqual(getattr(gp_eval.stats, phase), getattr(neural_eval.stats, phase))

    def test_reward_sign_is_anchored_to_parent(self):
        ref = self.ref
        self.assertEqual(improvement(ref._replace(mean_unserved_fraction=0.09,
                                                mean_normalized_distance=999), ref, 400), 2)
        self.assertEqual(improvement(ref._replace(mean_unserved_fraction=0.11,
                                                mean_normalized_distance=0), ref, 400), -2)
        self.assertAlmostEqual(improvement(ref._replace(mean_normalized_distance=19), ref, 400),
                               0.25 * math.tanh(1))
        self.assertLess(improvement(ref._replace(mean_normalized_distance=21), ref, 400), 0)
        self.assertEqual(improvement(ref._replace(complexity=0), ref, 400), 0)
        self.assertEqual(customer_total([tiny_instance()]), 3)
        with self.assertRaisesRegex(ValueError, "common positive"):
            customer_total([])

    def test_gp_best_reward_prioritizes_deliveries_over_distance(self):
        parent = self.ref  # 40 missed orders on the batch
        best = parent._replace(mean_unserved_fraction=36/400)
        for missed, distance, expected in [
            (35, 999, 1.0),  # one more delivery than the GP best
            (36, 0, 0.2),    # beats GP on distance only, improves parent on service
            (39, 999, 0.2),
            (40, 19, 0.025 * math.tanh(1)),
            (40, 21, -0.025 * math.tanh(1)),
            (40, 20, 0.0),
            (41, 0, -0.5),
        ]:
            with self.subTest(missed=missed, distance=distance):
                child = parent._replace(mean_unserved_fraction=missed/400, mean_normalized_distance=distance)
                self.assertAlmostEqual(gp_best_reward(child, parent, best, 400), expected)
        # A win over the strongest parent by distance alone is still a small reward.
        shorter = best._replace(mean_normalized_distance=0)
        self.assertAlmostEqual(gp_best_reward(shorter, best, best, 400), 0.1 * improvement(shorter, best, 400))

    def test_gp_margin_uses_a_bounded_service_margin_and_distance_only_on_ties(self):
        best = self.ref
        more = best._replace(mean_unserved_fraction=39 / 400, mean_normalized_distance=999)
        less = best._replace(mean_unserved_fraction=44 / 400, mean_normalized_distance=0)
        shorter = best._replace(mean_normalized_distance=19)
        self.assertAlmostEqual(gp_margin_reward(more, best, 400, 4), math.tanh(0.25))
        self.assertAlmostEqual(gp_margin_reward(less, best, 400, 4), -math.tanh(1))
        self.assertAlmostEqual(gp_margin_reward(shorter, best, 400, 4), 0.10 * math.tanh(1))
        self.assertEqual(gp_margin_reward(best, best, 400, 4), 0)

    def test_reject_unpaired_samples_and_impossible_depth(self):
        self.config.guided_samples = 1
        with self.assertRaisesRegex(ValueError, "every sample"):
            self.config.validate()
        self.config.guided_samples = self.config.transformer_samples
        self.config.max_depth = 0
        with self.assertRaisesRegex(ValueError, "space"):
            self.config.validate()

    def test_only_the_edit_contributes_to_the_policy_gradient(self):
        grammar = Grammar(self.config.max_tokens, self.config.max_depth)
        full = ("sub", ("mul", "slack", 2.0), "extra_cost")
        ranked = [(self.ref, full), (self.ref, "slack")]
        self.assertEqual(edit_contexts(ranked, grammar, 2), [("add", "slack"), ("sub", "slack")])
        model = CausalTransformer(grammar, self.config).eval()
        prefix = tuple(grammar.token_to_id[t] for t in ("sub", "slack"))
        features = edit_features(grammar, "sub", "slack")
        self.assertFalse(set(features).intersection({"slack", "demand", "order_age", "current_time"}))
        sample = model.generate(1, prefixes=[prefix])[0]
        self.assertEqual(sample.tree[:2], ("sub", "slack"))
        logits = model(torch.tensor([[grammar.bos_id, *prefix]]))[0, -1]
        allowed = [grammar.token_to_id[name] for name in features]
        expected = logits[allowed].log_softmax(0)[features.index(sample.tree[2])]
        torch.testing.assert_close(sample.log_probability, expected)
        self.assertTrue(sample.log_probability.requires_grad)

    def test_elite_nll_uses_screen_gain_and_normalizes_tree_length(self):
        trees = ["slack", ("add", "extra_cost", "service_wait")]
        screened = [(self.ref._replace(mean_unserved_fraction=0.09), trees[0]),
                    (self.ref, trees[1]), (self.ref, "service_delay")]
        log_probs = torch.tensor([-2.0, -6.0], requires_grad=True)
        loss, weights = weighted_elite_nll(log_probs, trees, screened, 400)
        self.assertEqual(weights, [0.75, 0.25])
        self.assertEqual(float(loss.detach()), 2)
        loss.backward()
        torch.testing.assert_close(log_probs.grad, torch.tensor([-0.75, -0.25 / 3]))

    def test_site_policy_scores_parent_node_and_feature_but_copies_the_suffix(self):
        self.config.online_edit_lr = 0.12
        self.config.learn_edit_sites = True
        self.config.temperature = 0.8
        g = Grammar(self.config.max_tokens, self.config.max_depth)
        net = CausalTransformer(g, self.config).eval()
        parent = ("mul", "slack", "extra_cost")
        contexts = [("add", "service_wait"), ("sub", parent)]
        tokens = [g.encode_expression(t, False) for _, t in contexts]
        # Select the second parent and its first child, not the root or last leaf.
        actions = [torch.tensor(i) for i in (1, 1, 0)]
        with patch.object(torch.distributions.Categorical, "sample", side_effect=actions):
            sample = net.sample_edit("sub", contexts)
        self.assertEqual(sample.site, EditSite(parent, 2, (1,)))
        features = edit_features(g, "sub", "slack")
        self.assertNotIn("slack", features)
        self.assertEqual(sample.tree, ("mul", ("sub", "slack", features[0]), "extra_cost"))
        self.assertEqual(g.decode_expression(sample.token_ids), sample.tree)
        scores = net.edit_scores("sub", tokens) / self.config.temperature
        p = torch.stack([scores[0, 0], scores[1, 2]]).log_softmax(0)[1]
        q = scores[1, :3].log_softmax(0)[1]
        prefix = [g.bos_id] + [g.token_to_id[k] for k in ("mul", "sub", "slack")]
        logits = net(torch.tensor([prefix]))[0, -1, [g.token_to_id[x] for x in features]]
        r = (logits / self.config.temperature).log_softmax(0)[0]
        torch.testing.assert_close(sample.log_probability, p + q + r)
        # The feature distribution cannot contribute to the operator output row.
        weight = net.output.weight
        expected = torch.autograd.grad(p + q, weight)[0]
        actual = torch.autograd.grad(sample.log_probability, weight)[0]
        op = g.token_to_id["sub"]
        self.assertGreater(expected[op].norm().item(), 0)
        torch.testing.assert_close(actual[op], expected[op])

    def test_site_reward_uses_the_selected_parent_and_rejects_changed_siblings(self):
        parent = ("mul", "slack", "extra_cost")
        site = EditSite(parent, 2, (1,))
        child = site.apply("add", "is_drone")
        scores = {"service_wait": self.ref._replace(mean_unserved_fraction=0),
                  tree_to_string(parent): self.ref._replace(mean_unserved_fraction=2/3)}
        def log(tree):
            return edit_log([("add", "service_wait")], [tree],
                            [self.ref._replace(mean_unserved_fraction=1/3)], scores,
                            [tiny_instance()], [site])[0]
        row = log(child)
        self.assertEqual((row["gain"], row["parent_rank"], row["path"]), (1.0, 2, [1]))
        self.assertFalse(row["beats_gp_best"])
        with self.assertRaisesRegex(ValueError, "preserve"):
            log(("mul", child[1], "extra_duration"))

    def test_all_edit_sites_fit_the_grammar_and_singleton_choices_are_finite(self):
        self.config.online_edit_lr = 0.12
        self.config.learn_edit_sites = True
        g = Grammar(7, 2)
        parent = ("if_else", "slack", 0.0, "service_wait")
        contexts = edit_contexts([(self.ref, parent)], g, 6)
        opts = site_options(contexts, g, "sub")
        self.assertEqual(list(opts[parent].values()), [(), (1,), (2,), (3,)])
        for path in opts[parent].values():
            for x in edit_features(g, "sub", subtree_at(parent, path)):
                self.assertTrue(valid(EditSite(parent, 1, path).apply("sub", x), g))
        net = CausalTransformer(g, self.config).eval()
        sample = net.sample_edit("sub", [("sub", "slack")] * 6)
        self.assertEqual(sample.site, EditSite("slack", 1, ()))
        self.assertTrue(torch.isfinite(sample.log_probability))
        self.assertTrue(torch.isfinite(sample.entropy))

    def test_uniform_and_learned_editors_share_budget_and_first_parents(self):
        train, val = [tiny_instance("train", "train")], [tiny_instance("val", "val")]
        initial = ("extra_cost",)
        gp_eval, neural_eval = tiny_evaluator(), tiny_evaluator()
        stream = io.StringIO()
        with redirect_stdout(stream):
            run_gp_baseline(train, val, self.config, 62, evaluator=gp_eval,
                            initial_trees=initial, progress=True)
        gp_edits = json.loads(stream.getvalue().splitlines()[0])["edits"]
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            result = GPRTTrainer(self.config, evaluator=neural_eval, initial_trees=initial).train(
                train, val, seed=62, output_dir=Path(temp), split_manifest={"train": "train", "val": "validation"}
            )
        first = result.logs[0]
        for actual, expected in zip(first["edits"], gp_edits, strict=True):
            for key in ("operator", "parent", "parent_fitness"):
                self.assertEqual(actual[key], expected[key])
        for row in result.logs:
            self.assertEqual(len(row["gp_generation_best"]), 2)
            self.assertEqual(len(row["elite_trees"]), 2)
            self.assertEqual(len(row["screened_elites"]), 4)
            self.assertEqual(row["baseline_for_loss"], 0)
            self.assertAlmostEqual(row["reward_mean"], row["advantage_mean"])
            self.assertEqual(row["train_instance_requests"], 3 * 4 + 2)
        for field in ("train_instance_requests", "validation_instance_requests", "screening_instance_requests"):
            self.assertEqual(getattr(gp_eval.stats, field), getattr(neural_eval.stats, field))

    def test_edit_presets_match_the_original_search_requests(self):
        for name in ("parent", "parent_pilot"):
            config = GPRTConfig.load(name)
            self.assertEqual(math.ceil(config.elite_fraction * config.population_size), 2)
            self.assertEqual(config.elite_screening_candidates, 4)
            self.assertEqual(config.guided_samples, 6)
            self.assertEqual(config.gp_generations, 2)
            self.assertEqual(config.advantage_mode, "parent_delta")
        original = tiny_config()
        old_eval, new_eval = tiny_evaluator(), tiny_evaluator()
        for config, evaluator in ((original, old_eval), (self.config, new_eval)):
            run_gp_baseline([tiny_instance()], [tiny_instance("val", "val")], config, 1,
                            evaluator=evaluator, initial_trees=("slack",))
        self.assertEqual(old_eval.stats.train_instance_requests, new_eval.stats.train_instance_requests)

    def test_resuming_edits_preserves_parents_samples_and_weights(self):
        self.check_edit_resume()

    def test_online_resume_also_preserves_previous_validation_slots(self):
        self.config.online_edit_lr = 0.12
        self.config.reserve_initial_validation = True
        self.config.validation_interval = 1
        self.check_edit_resume()

    def test_site_choices_and_model_resume_exactly(self):
        self.config.learn_edit_sites = True
        self.config.online_edit_lr = 0.12
        self.check_edit_resume()

    def test_gp_best_reward_resumes_exactly(self):
        self.config.learn_edit_sites = True
        self.config.online_edit_lr = 0.12
        self.config.edit_reward = "gp_best"
        self.check_edit_resume()

    def test_gp_margin_reward_resumes_exactly(self):
        self.config.learn_edit_sites = True
        self.config.online_edit_lr = 0.05
        self.config.edit_reward = "gp_margin"
        self.check_edit_resume()

    def test_legacy_checkpoint_can_only_resume_with_parent_reward(self):
        self.config.online_edit_lr = 0.12
        original = GPRTTrainer(self.config, evaluator=tiny_evaluator())
        state = original._state(62, {})
        del state["config"]["edit_reward"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.pt"
            torch.save(state, path)
            self.assertEqual(original.load_checkpoint(path), 62)
            self.config.edit_reward = "gp_best"
            with self.assertRaisesRegex(ValueError, "config differs"):
                GPRTTrainer(self.config, evaluator=tiny_evaluator()).load_checkpoint(path)

    def test_gp_best_uses_all_gp_scores_before_the_first_edit(self):
        self.config.learn_edit_sites = True
        self.config.online_edit_lr = 0.12
        self.config.edit_reward = "gp_best"
        contexts = [("add", "slack"), ("sub", "slack"), ("add", "slack")]
        # The GP best is outside the shortlist. The first child must not replace it as the reference.
        best = self.ref._replace(mean_unserved_fraction=1/3)
        scores = {"slack": self.ref._replace(mean_unserved_fraction=2/3), "extra_cost": best}
        perfect = self.ref._replace(mean_unserved_fraction=0)
        batch = [tiny_instance()]
        for enabled in (False, True):
            self.config.use_reinforce = enabled
            trainer = GPRTTrainer(self.config, evaluator=tiny_evaluator())
            with patch.object(trainer.evaluator, "fitness", side_effect=[perfect, best, perfect]) as evaluate:
                samples, fitness, updates, _ = trainer._online_edits(contexts, scores, batch)
            self.assertEqual(evaluate.call_count, 3)
            rows = edit_log(contexts, [s.tree for s in samples], fitness, scores, batch,
                            [s.site for s in samples], reward_mode=self.config.edit_reward)
            self.assertEqual([r["reward"] for r in rows], [1.0, 0.2, 1.0])
            self.assertEqual([w for w, _ in updates], [r["reward"] * enabled for r in rows])
            self.assertEqual([r["gain"] for r in rows], [math.sqrt(2), 1.0, math.sqrt(2)])

    def test_site_editor_turns_off_only_the_reward_updates(self):
        self.config.learn_edit_sites = True
        self.config.online_edit_lr = 0.12
        parent = ("mul", "slack", "extra_cost")
        contexts = [("add", "service_wait"), ("sub", parent)]
        # Force the same parent and inner node for both signs. The assigned
        # first parent would instead make the first gain negative.
        scores = {"service_wait": self.ref._replace(mean_unserved_fraction=0),
                  tree_to_string(parent): self.ref._replace(mean_unserved_fraction=2/3)}
        outcomes = []
        for enabled in (False, True):
            seed_everything(71)
            self.config.use_reinforce = enabled
            trainer = GPRTTrainer(self.config, evaluator=tiny_evaluator())
            before = trainer.model.output.weight.detach().clone()
            actions = [torch.tensor(i) for i in (1, 1, 0, 1, 1, 0)]
            with patch.object(torch.distributions.Categorical, "sample", side_effect=actions), \
                    patch.object(trainer.evaluator, "fitness", side_effect=[
                        self.ref._replace(mean_unserved_fraction=1/3), scores[tree_to_string(parent)]
                    ]) as evaluate:
                samples, _, updates, _ = trainer._online_edits(contexts, scores, [tiny_instance()])
            outcomes.append([s.tree for s in samples])
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual([w for w, _ in updates], [float(enabled), 0.0])
            op = trainer.grammar.token_to_id["add"]
            self.assertEqual(torch.equal(before[op], trainer.model.output.weight[op]), not enabled)
        self.assertEqual(outcomes[0], outcomes[1])

    def test_uniform_site_editor_uses_the_same_budget(self):
        self.config.learn_edit_sites = True
        self.config.online_edit_lr = 0.12
        evaluator = tiny_evaluator()
        stream = io.StringIO()
        with redirect_stdout(stream):
            run_gp_baseline([tiny_instance()], [tiny_instance("val", "val")], self.config, 62,
                            evaluator=evaluator, initial_trees=("extra_cost",), progress=True)
        self.assertEqual(evaluator.stats.train_instance_requests, self.config.cycles * (3 * 4 + 2))
        for line in stream.getvalue().splitlines():
            edits = json.loads(line)["edits"]
            self.assertEqual([e["operator"] for e in edits], ["add", "sub"])
            self.assertTrue(all(e["parent_rank"] == 1 and isinstance(e["path"], list) for e in edits))

    def check_edit_resume(self):
        def trainer():
            return GPRTTrainer(self.config, evaluator=tiny_evaluator(), initial_trees=("extra_cost",))

        def run(model, path, resume=None):
            return model.train(
                [tiny_instance()], [tiny_instance("val", "val")], seed=71, output_dir=path,
                split_manifest={"tiny": "train", "val": "validation"}, resume=resume,
            )

        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            full, resumed = trainer(), trainer()
            save = full.save_checkpoint

            def retain_first_checkpoint(path, seed, manifest):
                save(path, seed, manifest)
                if full.completed_cycles == 1:
                    save(root / "cycle_1.pt", seed, manifest)

            with patch.object(full, "save_checkpoint", side_effect=retain_first_checkpoint):
                a = run(full, root / "full")
            b = run(resumed, root / "restored", root / "cycle_1.pt")
            self.assertEqual(full.validated, resumed.validated)
            if self.config.reserve_initial_validation:
                first = set(a.logs[0]["validated_now"])
                self.assertIn("extra_cost", first)
                self.assertTrue(first.isdisjoint(b.logs[1]["validated_now"]))
                self.assertEqual(len(resumed.validated), sum(len(r["validated_now"]) for r in a.logs))
            for key in ("edits", "elite_weights", "elite_trees", "loss", "train_instance_requests"):
                self.assertEqual(a.logs[-1][key], b.logs[-1][key])
            for key, tensor in full.model.state_dict().items():
                self.assertTrue(torch.equal(tensor, resumed.model.state_dict()[key]), key)

    def test_single_action_improves_or_declines_and_cannot_learn_with_rl_off(self):
        self.config.online_edit_lr = 0.12
        parent = "extra_cost"
        for enabled, missed, weight in [(True, 0.0, 1.0), (True, 1.0, -0.5),
                                        (True, 1/3, 0.0), (False, 0.0, 0.0)]:
            with self.subTest(enabled=enabled, missed=missed):
                seed_everything(62)
                self.config.use_reinforce = enabled
                ref = self.ref._replace(mean_unserved_fraction=1/3)
                trainer = GPRTTrainer(self.config, evaluator=tiny_evaluator())
                grammar = trainer.grammar
                prefix = tuple(grammar.token_to_id[t] for t in ("add", parent))
                ids = torch.tensor([[grammar.bos_id, *prefix]])
                features = edit_features(grammar, "add", parent)
                allowed = [grammar.token_to_id[name] for name in features]
                teacher = trainer.model
                teacher.eval()
                with torch.no_grad():
                    before = teacher(ids)[0, -1, allowed].log_softmax(0)
                with patch.object(trainer.evaluator, "fitness",
                                  return_value=ref._replace(mean_unserved_fraction=missed)) as score:
                    samples, _, updates, _ = trainer._online_edits(
                        [("add", parent)], {parent: ref}, [tiny_instance()]
                    )
                score.assert_called_once()
                self.assertTrue(teacher.training)
                self.assertEqual(updates[0][0], weight)
                self.assertFalse(samples[0].log_probability.requires_grad)
                teacher.eval()
                with torch.no_grad():
                    after = teacher(ids)[0, -1, allowed].log_softmax(0)
                index = features.index(samples[0].tree[2])
                if weight:
                    self.assertGreater(float((after[index] - before[index]) * weight), 0)
                else:
                    self.assertTrue(torch.equal(before, after))

    def test_fixed_validation_budget_reserves_initial_rules_and_prioritizes_unseen(self):
        archive = {}
        evaluator = tiny_evaluator()
        screen = [tiny_instance()]
        seeds = ("extra_cost", "slack")
        for tree in ("order_age", "extra_duration", "service_wait", "is_drone"):
            record_observation(archive, tree, self.ref, 1, screen)
        first = validation_candidates(archive, evaluator, screen, 3, seeds, set())
        self.assertEqual(first[:2], list(seeds))
        self.assertEqual(len(first), 3)
        second = validation_candidates(archive, evaluator, screen, 3, seeds, set(first))
        self.assertTrue(set(first).isdisjoint(second))
        self.assertEqual(len(second), 2)
        self.assertEqual(evaluator.stats.validation_instance_requests, 0)
        with self.assertRaisesRegex(ValueError, "budget"):
            validation_candidates(archive, evaluator, screen, 1, seeds, set())

    def test_online_presets_differ_only_in_reinforce(self):
        configs = []
        for name in ("online_pilot", "online_no_rl_pilot"):
            cfg = GPRTConfig.load(name)
            self.assertTrue(cfg.reserve_initial_validation)
            self.assertGreater(cfg.online_edit_lr, 0)
            configs.append(cfg.to_dict())
        self.assertTrue(configs[0].pop("use_reinforce"))
        self.assertFalse(configs[1].pop("use_reinforce"))
        self.assertEqual(*configs)

    def test_selector_keeps_the_original_edit_learning_configuration(self):
        original = GPRTConfig.load("parent_pilot").to_dict()
        selector = GPRTConfig.load("selector_pilot").to_dict()
        self.assertEqual(selector, {**original, "reserve_initial_validation": True})

    def test_site_presets_keep_the_prior_budget_and_architecture(self):
        original = GPRTConfig.load("online_pilot").to_dict()
        for suffix, rl in [("", True), ("_no_rl", False)]:
            cfg = GPRTConfig.load(f"location{suffix}_pilot")
            self.assertEqual(cfg.to_dict(), {**original, "learn_edit_sites": True, "use_reinforce": rl})
            net = CausalTransformer(Grammar(cfg.max_tokens, cfg.max_depth), cfg)
            self.assertEqual(sum(p.numel() for p in net.parameters()), 11685)
        self.config.learn_edit_sites = True
        with self.assertRaisesRegex(ValueError, "online"):
            self.config.validate()

    def test_gp_best_presets_only_change_reward_and_reinforce(self):
        for suffix in ("", "_no_rl"):
            old = GPRTConfig.load(f"location{suffix}_pilot").to_dict()
            new = GPRTConfig.load(f"gp_best{suffix}_pilot").to_dict()
            self.assertEqual(new, {**old, "edit_reward": "gp_best"})
        self.config.edit_reward = "gp_best"
        with self.assertRaisesRegex(ValueError, "online"):
            self.config.validate()
        self.config.edit_reward = "unknown"
        with self.assertRaisesRegex(ValueError, "edit_reward"):
            self.config.validate()

    def test_named_preset_accepts_its_former_path_and_custom_json(self):
        folder = Path(__file__).resolve().parents[1] / "configs"
        self.assertEqual(GPRTConfig.load(folder / "dvrpsim_drone_gp_best_no_rl_pilot.json"),
                         GPRTConfig.load("gp_best_no_rl_pilot"))
        with tempfile.TemporaryDirectory() as temp:
            custom = Path(temp) / "custom.json"
            custom.write_text('{"cycles": 5}', encoding="utf-8-sig")
            self.assertEqual(GPRTConfig.load(custom), GPRTConfig(cycles=5))

    def test_online_rate_requires_paired_edits_and_finite_steps(self):
        for value in (-0.1, float("inf"), float("nan")):
            self.config.online_edit_lr = value
            with self.assertRaisesRegex(ValueError, "finite"):
                self.config.validate()
        self.config.online_edit_lr = 0.12
        self.config.advantage_mode = "batch_standardize"
        with self.assertRaisesRegex(ValueError, "parent_delta"):
            self.config.validate()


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
        for reuse in (False, True):
            with self.subTest(reuse_screened_elites=reuse), tempfile.TemporaryDirectory() as temp:
                config = tiny_config(cycles=2)
                config.reuse_screened_elites = reuse
                config.validation_interval = 2 if reuse else 1
                config.archive_seed_count = 1
                trainer = GPRTTrainer(config, evaluator=tiny_evaluator())
                trainer.train(
                    train,
                    validation,
                    seed=17,
                    output_dir=Path(temp),
                    split_manifest={"a": "train", "b": "train", "val": "validation"},
                )
                if reuse:
                    self.assertIsNone(trainer.logs[0]["validation_fitness"])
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
