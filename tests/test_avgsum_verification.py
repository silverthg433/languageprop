import pytest

from languageprop.constants import NoiseType
from languageprop.core.avgsum_verification import (
    DEFAULT_LEVELS,
    DEFAULT_TRIALS,
    compute_avg_sum,
    run_avgsum_verification,
)
from languageprop.core.dolgopolsky import compute_ranking_sum


def _identity(words, noise, level, seed):
    return list(words)


def test_compute_avg_sum_empty_list():
    assert compute_avg_sum("молоко", [], 0) == 0.0


def test_compute_avg_sum_matches_manual_mean():
    candidates = ["молоток", "город", "берег"]
    expected = sum(compute_ranking_sum("молоко", cand, 1)[0] for cand in candidates) / len(candidates)

    assert compute_avg_sum("молоко", candidates, 1) == pytest.approx(expected)


def test_identity_distortion_preserves_avg_sum():
    candidates = ["молоко", "город"]
    result = run_avgsum_verification(
        "молоко",
        candidates,
        0,
        _identity,
        noise_types=[NoiseType.SUBSTITUTE],
        levels=[0, 50],
        trials=2,
    )

    assert result.base_avg_sum > 0
    assert [row["AvgSUM_noisy"] for row in result.summary_rows] == pytest.approx(
        [result.base_avg_sum, result.base_avg_sum]
    )
    assert [row["Delta"] for row in result.summary_rows] == pytest.approx([0.0, 0.0])
    assert [row["RelDrop"] for row in result.summary_rows] == pytest.approx([0.0, 0.0])


def test_result_contains_journal_and_trial_sums():
    candidates = ["молоко", "город"]
    result = run_avgsum_verification(
        "молоко",
        candidates,
        0,
        _identity,
        noise_types=[NoiseType.DELETE, NoiseType.INSERT],
        levels=[0, 10],
        trials=3,
    )

    assert set(result.journal) == {NoiseType.DELETE, NoiseType.INSERT}
    assert set(result.sum_per_trial) == {NoiseType.DELETE, NoiseType.INSERT}

    for noise in (NoiseType.DELETE, NoiseType.INSERT):
        assert len(result.journal[noise]) == 2 * 3 * len(candidates)
        assert len(result.sum_per_trial[noise]) == 2 * 3

    assert result.journal[NoiseType.DELETE][0] == {
        "Level": 0,
        "Trial": 1,
        "Position": 1,
        "DistortedCandidate": "молоко",
    }
    assert result.sum_per_trial[NoiseType.DELETE][-1] == {
        "Level": 10,
        "Trial": 3,
        "AvgSUM_of_list": pytest.approx(result.base_avg_sum),
    }


def test_progress_callback_receives_every_step():
    calls = []

    run_avgsum_verification(
        "молоко",
        ["молоко"],
        0,
        _identity,
        noise_types=[NoiseType.SUBSTITUTE],
        levels=[0, 10],
        trials=2,
        progress_callback=lambda step, total, message: calls.append((step, total, message)),
    )

    assert len(calls) == 2 * 2
    assert calls[0][0] == 1
    assert calls[-1][0] == calls[-1][1] == 4
    assert "substitute" in calls[0][2]


def test_distorter_receives_noise_level_and_trial_seed():
    received = []

    def spy(words, noise, level, seed):
        received.append((list(words), noise, level, seed))
        return list(words)

    run_avgsum_verification(
        "молоко",
        ["город"],
        2,
        spy,
        noise_types=[NoiseType.MIXED],
        levels=[10, 20],
        trials=2,
    )

    assert [item[3] for item in received] == [0, 1, 0, 1]
    assert [item[2] for item in received] == [10, 10, 20, 20]
    assert all(item[0] == ["город"] for item in received)
    assert all(item[1] == NoiseType.MIXED for item in received)


def test_defaults_are_stable():
    assert list(DEFAULT_LEVELS) == [0, 10, 20, 30, 40, 50]
    assert DEFAULT_TRIALS == 5


def test_empty_candidates_do_not_divide_by_zero():
    result = run_avgsum_verification(
        "молоко",
        [],
        0,
        lambda words, noise, level, seed: [],
        noise_types=[NoiseType.SUBSTITUTE],
        levels=[0],
        trials=1,
    )

    assert result.base_avg_sum == 0.0
    assert result.summary_rows[0]["RelDrop"] == 0.0
    assert result.summary_rows[0]["AvgSUM_noisy"] == 0.0
