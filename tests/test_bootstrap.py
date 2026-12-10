import pytest

from castor_eval.bootstrap import paired_comparison, seed_mean_interval
from castor_eval.evaluation import Counts, RunEvaluation


def _run(blocks: dict[tuple[str, int, int], tuple[int, int, int]]) -> RunEvaluation:
    counts = {key: Counts(*values) for key, values in blocks.items()}
    totals = Counts(*(sum(c[i] for c in blocks.values()) for i in range(3)))
    return RunEvaluation(totals, 1.0, counts)


GOOD = _run({("M1", 0, 0): (5, 0, 0), ("M1", 1, 0): (4, 1, 0), ("M2", 0, 0): (5, 0, 1)})
BAD = _run({("M1", 0, 0): (2, 3, 3), ("M1", 1, 0): (1, 4, 3), ("M2", 0, 0): (2, 2, 4)})


def test_seed_mean_interval_brackets_the_point_estimate() -> None:
    interval = seed_mean_interval([GOOD, BAD], n_resamples=500)
    expected = 100 * (GOOD.counts.f1 + BAD.counts.f1) / 2
    assert interval.estimate_pp == pytest.approx(expected)
    assert interval.low_pp <= interval.estimate_pp <= interval.high_pp


def test_seed_mean_interval_is_deterministic() -> None:
    assert seed_mean_interval([GOOD], n_resamples=200) == seed_mean_interval(
        [GOOD], n_resamples=200
    )


def test_identical_configurations_have_zero_difference_and_p_one() -> None:
    result = paired_comparison([GOOD], [GOOD], n_resamples=200)
    assert result.interval.estimate_pp == 0.0
    assert result.p_value == 1.0
    assert result.n_blocks == 3


def test_paired_difference_has_the_right_sign() -> None:
    result = paired_comparison([GOOD], [BAD], n_resamples=500)
    assert result.interval.estimate_pp == pytest.approx(100 * (GOOD.counts.f1 - BAD.counts.f1))
    assert result.interval.low_pp > 0


def test_missing_block_counts_as_zero() -> None:
    sparse = _run({("M1", 0, 0): (5, 0, 0)})
    result = paired_comparison([sparse], [GOOD], n_resamples=100)
    assert result.n_blocks == 3


def test_seed_lists_must_be_non_empty_and_paired() -> None:
    with pytest.raises(ValueError):
        paired_comparison([], [], n_resamples=10)
    with pytest.raises(ValueError):
        paired_comparison([GOOD], [GOOD, BAD], n_resamples=10)
    with pytest.raises(ValueError):
        seed_mean_interval([], n_resamples=10)
