from scripts.run_drone_elite2_pilot import FOLDS, SEEDS, finalist_key, pilot_configs, validation_finalists


def test_pilot_matches_gp_and_elite2_training_and_validation_settings():
    gp, elite2 = pilot_configs().values()
    for config in (gp, elite2):
        config.validate()
        assert config.cycles == config.validation_interval == 16
        assert config.screening_train_size == 12
        assert config.validation_candidates == 24
        assert config.reserve_initial_validation
    assert elite2.population_size == 32
    assert elite2.transformer_samples == 6
    assert elite2.elite_screening_candidates == 4
    assert elite2.population_size * elite2.elite_fraction == 2
    assert FOLDS == (1, 2)
    assert SEEDS == (101, 102)


def test_delayed_release_only_breaks_ties_in_original_validation_service():
    def candidate(token, unserved, distance, delayed):
        return {
            "tokens": [token],
            "fitness": {
                "infeasible_instances": 0, "mean_unserved_fraction": unserved,
                "mean_normalized_distance": distance, "mean_vehicles": 10, "complexity": 0.0001,
            },
            "delayed_release_on_time": delayed,
        }

    lower_original = candidate("slack", 0.13, 15, [95, 95])
    lower_delayed = candidate("extra_cost", 0.12, 16, [77, 78])
    longer_distance = candidate("extra_duration", 0.12, 21, [82, 80])
    winner = candidate("extra_truck_km", 0.12, 20, [80, 82])
    finalists = validation_finalists([lower_original, lower_delayed, longer_distance, winner])
    assert lower_original not in finalists
    assert min(finalists, key=finalist_key) == winner
