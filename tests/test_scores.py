import numpy as np

from wn3smn.scores import (
    censor,
    contingency_statistics,
    crps_ensemble,
    ensemble_case_diagnostics,
    randomized_ranks,
    weighted_interval_score,
)


def brute_force_crps(members, observation, fair=False):
    m = len(members)
    first = np.mean(np.abs(members - observation))
    pairs = np.abs(members[:, None] - members[None, :]).sum()
    return first - pairs / (2 * m * (m - 1) if fair else 2 * m * m)


def test_crps_matches_definition():
    rng = np.random.default_rng(1)
    members = rng.gamma(0.5, 4.0, size=(20, 64))
    observation = rng.gamma(0.5, 4.0, size=20)
    expected = [brute_force_crps(m, y) for m, y in zip(members, observation)]
    expected_fair = [brute_force_crps(m, y, True) for m, y in zip(members, observation)]
    assert np.allclose(crps_ensemble(members, observation), expected)
    assert np.allclose(crps_ensemble(members, observation, fair=True), expected_fair)


def test_point_forecast_scores_reduce_to_absolute_error():
    y = np.array([0.0, 3.0, 10.0])
    f = np.array([1.0, 1.0, 12.0])
    assert np.allclose(crps_ensemble(np.repeat(f[:, None], 64, axis=1), y), np.abs(f - y))
    assert np.allclose(weighted_interval_score(y, f, f, f, f, f), np.abs(f - y))


def test_diagnostics_and_coverage():
    members = np.tile(np.arange(64, dtype=float), (3, 1))
    observation = np.array([-1.0, 31.5, 100.0])
    result = ensemble_case_diagnostics(members, observation)
    assert np.allclose(result["ensemble_mean_mm"], 31.5)
    assert list(result["central_80_covered"]) == [0, 1, 0]


def test_contingency_scores():
    stats = contingency_statistics(np.array([0, 2, 2, 0]), np.array([2, 2, 0, 0]), 1.0)
    assert (stats["hits"], stats["misses"], stats["false_alarms"], stats["correct_negatives"]) == (1, 1, 1, 1)
    assert stats["frequency_bias"] == 1.0 and stats["ets"] == 0.0


def test_ranks_and_censoring():
    rng = np.random.default_rng(0)
    members = np.zeros((1000, 64))
    ranks = randomized_ranks(members, np.zeros(1000), rng)
    assert ranks.min() >= 0 and ranks.max() <= 64 and 20 < ranks.mean() < 44
    assert list(censor([0.05, 0.1, 3.0], 0.1)) == [0.0, 0.1, 3.0]
