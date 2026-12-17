from pathlib import Path
from types import SimpleNamespace

from dvrpsim_drone.data import Settings, load_instance
from dvrpsim_drone.evaluator import DynamicEvaluator
from dvrpsim_drone.simulator import DispatchConfig, run_episode
from gprt_vrptw.config import GPRTConfig
from gprt_vrptw.gp import run_gp_baseline
from gprt_vrptw.grammar import DRONE_FEATURES, Grammar, prefix_to_tree, tree_to_prefix
from gprt_vrptw.splits import family, stratified_sample


SETTINGS = Settings(1, 2, 1, 1, 1, 1, 5, 30, 1, 1)


def instance(tmp_path: Path, rows: str, fleet: int = 2):
    path = tmp_path / "small.csv"
    path.write_text(
        "x,y,demand,open,close,servicetime,drone_serve,time\n"
        "0,0,0,0,100,5,1,0\n" + rows, encoding="utf-8"
    )
    return load_instance(path, SETTINGS, fleet)


def test_tentative_assignment_moves_and_departed_trip_is_locked(tmp_path):
    data = instance(tmp_path, "4,0,1,0,40,5,0,0\n5,0,1,5,20,5,0,2\n2,0,1,6,60,5,0,6\n")
    result = run_episode(data, SETTINGS, DispatchConfig(), 0.0, capture_events=True)
    assert (0.0, "assignment", 1, None, 0) in result.events
    assert (2.0, "assignment", 1, 0, 1) in result.events
    assert (5.0, "depart", 0, (0, 2, 0), (0, 0)) in result.events
    assert (6.0, "release", 3) in result.events
    assert not any(event[1] == "assignment" and event[2] == 2 and event[0] >= 5
                   for event in result.events)
    assert (11.0, "deliver", 0, 2, "truck") in result.events
    assert result.delivered == 3


def test_release_at_departure_is_considered_first(tmp_path):
    data = instance(tmp_path, "4,0,1,0,40,5,0,0\n5,0,1,5,20,5,0,5\n")
    result = run_episode(data, SETTINGS, DispatchConfig(), 0.0, capture_events=True)
    assert result.events.index((5.0, "release", 2)) < result.events.index(
        (5.0, "depart", 0, (0, 2, 0), (0, 0))
    )


def test_earlier_gap_recovers_order_when_the_last_gap_is_infeasible(tmp_path):
    data = instance(tmp_path, "20,0,0.5,0,25,1,0,0\n1,0,0.5,0,26,1,0,0\n", fleet=1)
    original = run_episode(data, SETTINGS, DispatchConfig(hold_minutes=0, gaps=1), None)
    revised = run_episode(data, SETTINGS,
                          DispatchConfig(hold_minutes=0, gaps=1, retry_earlier_gaps=True), None)
    assert original.delivered == 1
    assert revised.delivered == 2


def test_trip_refinement_saves_km_and_preserves_depot_availability(tmp_path):
    data = instance(tmp_path, "9,0,0.25,0,80,5,0,0\n1,0,0.25,0,81,5,1,0\n"
                    "8,0,0.25,0,82,5,0,0\n2,0,0.25,22,95,5,0,22\n", fleet=1)
    dispatch = DispatchConfig(hold_minutes=0, gaps=5)
    base = run_episode(data, SETTINGS, dispatch, "is_drone", capture_events=True)
    revised = run_episode(
        data, SETTINGS, dispatch, "is_drone", capture_events=True, refinement_passes=2
    )
    assert revised.refined_trips > 0
    assert revised.refinement_wait_minutes > 0
    assert revised.truck_km + 0.25 * revised.drone_km < base.truck_km + 0.25 * base.drone_km
    assert revised.delivered == base.delivered == 4
    assert {e[3] for e in revised.events if e[1] == "deliver"} == {
        e[3] for e in base.events if e[1] == "deliver"
    }
    assert [e for e in revised.events if e[1] in {"return", "assignment"}] == [
        e for e in base.events if e[1] in {"return", "assignment"}
    ]


def test_drone_timeline_and_reloaded_policy_match_training(tmp_path):
    data = instance(tmp_path, "4,0,1,0,40,5,1,0\n", fleet=1)
    dispatch = DispatchConfig()
    tree = ("sub", 0.0, "is_drone")
    tokens = tree_to_prefix(tree)
    assert Grammar(features=DRONE_FEATURES).validate_expression(tokens)
    evaluator = DynamicEvaluator(SETTINGS, dispatch, 0.0)
    trained = evaluator.solution(tree, data)
    loaded = prefix_to_tree(tokens)
    assert trained == run_episode(data, SETTINGS, dispatch, loaded)
    trace = run_episode(data, SETTINGS, dispatch, loaded, capture_events=True)
    assert (5.0, "launch", 0, 1) in trace.events
    assert (9.0, "deliver", 0, 1, "drone") in trace.events
    assert (12.0, "recover", 0, 1) in trace.events
    assert (12.0, "return", 0) in trace.events


def test_shared_episode_memo_preserves_per_run_budget(tmp_path, monkeypatch):
    data = instance(tmp_path, "4,0,1,0,40,5,1,0\n", fleet=1)
    dispatch = DispatchConfig()
    cold = DynamicEvaluator(SETTINGS, dispatch, 0.0)
    episode = cold.solution("extra_cost", data)
    warm = DynamicEvaluator(SETTINGS, dispatch, 0.0, memo=cold.cache)

    def unexpected_simulation(*args, **kwargs):
        raise AssertionError("The matching episode should be reused")

    monkeypatch.setattr("dvrpsim_drone.evaluator.run_episode", unexpected_simulation)
    assert warm.solution("extra_cost", data, phase="validation") is episode
    assert warm.solution("extra_cost", data) is episode
    assert warm.reused == 1
    assert warm.stats.unique_evaluations == warm.stats.instance_evaluations == 1
    assert warm.stats.validation_instance_requests == warm.stats.validation_instance_evaluations == 1
    assert warm.stats.train_instance_requests == 1
    assert warm.stats.train_instance_evaluations == 0
    assert warm.stats.cache_hits == 1
    assert warm.stats.evaluator_seconds == 0.0


def test_waiting_at_depot_keeps_vehicle_available_for_new_urgent_order(tmp_path):
    data = instance(tmp_path, "4,0,1,40,60,5,0,0\n2,0,1,7,15,5,0,7\n", fleet=1)
    depart_after_hold = run_episode(data, SETTINGS, DispatchConfig(wait_at_depot=False),
                         "trip_duration", capture_events=True)
    revised = run_episode(data, SETTINGS, DispatchConfig(), "trip_duration", capture_events=True)
    assert depart_after_hold.delivered == 1
    assert revised.delivered == 2
    assert (5.0, "depart", 0, (0, 1, 0), (0, 0)) in depart_after_hold.events
    assert (7.0, "depart", 0, (0, 2, 0), (0, 0)) in revised.events
    assert not any(event[1] == "depart" and event[0] < 7 for event in revised.events)


def test_future_unreleased_order_does_not_change_departure_decisions(tmp_path):
    data = instance(tmp_path, "4,0,1,40,60,5,0,0\n2,0,1,7,15,5,0,7\n", fleet=1)
    first = run_episode(data, SETTINGS, DispatchConfig(), "extra_duration", capture_events=True)
    changed = instance(tmp_path, "4,0,1,40,60,5,0,0\n80,0,1,70,95,5,0,7\n", fleet=1)
    second = run_episode(changed, SETTINGS, DispatchConfig(), "extra_duration", capture_events=True)
    assert [e for e in first.events if e[0] < 7] == [e for e in second.events if e[0] < 7]


def test_dynamic_instance_names_preserve_time_window_families():
    assert family("h100r101") == "R1"
    assert family("h100r201") == "R2"
    assert family("h400RC2_4_1") == "RC2"
    assert family("c101") == "C1"
    items = [SimpleNamespace(name=f"h100{kind}{n:02}")
             for kind in ("c2", "r1", "r2") for n in range(1, 5)]
    selected = stratified_sample(items, 6)
    assert {family(item.name) for item in selected} == {"C2", "R1", "R2"}


def test_equal_service_totals_allow_distance_to_break_fitness_tie(monkeypatch):
    evaluator = DynamicEvaluator(SETTINGS, DispatchConfig(), 0.0)
    instances = [SimpleNamespace(customer_count=100, index=index) for index in range(4)]
    delivered = {"slack": (100, 99, 98, 80), "extra_cost": (100, 100, 100, 77)}

    def solution(tree, item, *, phase):
        return SimpleNamespace(delivered=delivered[tree][item.index],
                               truck_km=10 if tree == "slack" else 5, drone_km=0, vehicles=1)

    monkeypatch.setattr(evaluator, "solution", solution)
    first = evaluator.fitness("slack", instances)
    second = evaluator.fitness("extra_cost", instances)
    assert first.mean_unserved_fraction == second.mean_unserved_fraction == 0.0575
    assert second < first


def test_gp_baseline_matches_neural_training_request_budget(tmp_path):
    data = instance(tmp_path, "4,0,1,0,40,5,1,0\n", fleet=1)
    evaluator = DynamicEvaluator(SETTINGS, DispatchConfig(), 0.0)
    config = GPRTConfig(population_size=4, transformer_samples=2, gp_generations=1,
                        cycles=2, max_tokens=7, max_depth=2)

    tree, fitness = run_gp_baseline([data], [data], config, seed=42, evaluator=evaluator)

    assert Grammar(config.max_tokens, config.max_depth).validate_expression(tree_to_prefix(tree))
    assert fitness.mean_unserved_fraction == 0.0
    # GP evaluates an extra random candidate for each neural sample.
    expected = config.cycles * (config.population_size * (config.gp_generations + 2)
                                + config.transformer_samples)
    assert evaluator.stats.train_instance_requests == expected
