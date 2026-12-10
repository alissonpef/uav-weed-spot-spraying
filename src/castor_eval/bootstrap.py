"""Bootstrap over 20 x 20 m spatial blocks: CI of the seed mean and paired test.

Resampling blocks, not plants, preserves the autocorrelation between neighboring plants. In the
paired test, the same blocks are drawn for both configurations, and seed i of A is paired with
seed i of B. The statistic is the difference between the seed means; the CI is a percentile
interval and the p-value comes from a block permutation (A/B swapped with probability 1/2).

Any evaluation that keeps per-block counts works (`BlockedRun`): the strict F1 (TP, FP, FN), the
merge-tolerant F1 (covered, plants, valid, predictions) and the zone CR@k (plants reached,
plants). Each statistic is computed on the summed counts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from castor_eval.evaluation import BlockKey

FloatArray = npt.NDArray[np.float64]


class BlockedRun(Protocol):
    """One evaluated seed: per-block counts and the statistic on summed counts."""

    def block_rows(self) -> Mapping[BlockKey, Sequence[float]]: ...

    def statistic(self, summed: FloatArray) -> FloatArray:
        """Statistic (fraction from 0 to 1) for summed counts of shape (..., columns)."""
        ...


@dataclass(frozen=True)
class Interval:
    """Point estimate and percentile CI, in percentage points."""

    estimate_pp: float
    low_pp: float
    high_pp: float


@dataclass(frozen=True)
class PairedComparison:
    """Difference A - B of the seed means (pp), its CI and the permutation p-value."""

    interval: Interval
    p_value: float
    n_blocks: int
    n_seeds: int


def _stack(runs: Sequence[BlockedRun], keys: list[BlockKey]) -> FloatArray:
    """Array (blocks, seeds, columns) with the counts; a missing block counts as zero."""
    width = len(next(iter(runs[0].block_rows().values()), ()))
    stacked = np.zeros((len(keys), len(runs), width), dtype=np.float64)
    index = {key: position for position, key in enumerate(keys)}
    for seed_position, run in enumerate(runs):
        for key, row in run.block_rows().items():
            stacked[index[key], seed_position] = row
    return stacked


def _seed_mean(run: BlockedRun, summed: FloatArray) -> FloatArray:
    """Mean over seeds; `summed` has shape (..., seeds, columns)."""
    return np.asarray(run.statistic(summed).mean(axis=-1), dtype=np.float64)


def _block_keys(*groups: Sequence[BlockedRun]) -> list[BlockKey]:
    return sorted({key for runs in groups for run in runs for key in run.block_rows()})


def seed_mean_interval(
    runs: Sequence[BlockedRun], n_resamples: int = 2000, seed: int = 42, level: float = 0.95
) -> Interval:
    """CI of the seed mean, resampling the same blocks for every seed."""
    if not runs:
        raise ValueError("Provide at least one seed.")
    keys = _block_keys(runs)
    stacked = _stack(runs, keys)
    picks = np.random.default_rng(seed).integers(0, len(keys), size=(n_resamples, len(keys)))
    resampled = _seed_mean(runs[0], stacked[picks].sum(axis=1))
    alpha = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(resampled, [alpha, 100.0 - alpha])
    point = float(_seed_mean(runs[0], stacked.sum(axis=0)))
    return Interval(100.0 * point, 100.0 * float(low), 100.0 * float(high))


def _summed_difference(run: BlockedRun, blocks_a: FloatArray, blocks_b: FloatArray) -> FloatArray:
    return _seed_mean(run, blocks_a.sum(axis=1)) - _seed_mean(run, blocks_b.sum(axis=1))


def paired_comparison(
    runs_a: Sequence[BlockedRun],
    runs_b: Sequence[BlockedRun],
    n_resamples: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> PairedComparison:
    """Compare A and B, each with the same (non-zero) number of seeds."""
    if not runs_a or len(runs_a) != len(runs_b):
        raise ValueError("A and B need the same (non-zero) number of seeds.")
    keys = _block_keys(runs_a, runs_b)
    blocks_a, blocks_b = _stack(runs_a, keys), _stack(runs_b, keys)
    run = runs_a[0]
    observed = float(_summed_difference(run, blocks_a[None], blocks_b[None])[0])
    rng = np.random.default_rng(seed)
    shape = (n_resamples, len(keys))
    picks = rng.integers(0, len(keys), shape)
    resampled = _summed_difference(run, blocks_a[picks], blocks_b[picks])
    swap = (rng.random(shape) < 0.5)[:, :, None, None]
    permuted = _summed_difference(
        run, np.where(swap, blocks_b, blocks_a), np.where(swap, blocks_a, blocks_b)
    )
    alpha = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(resampled, [alpha, 100.0 - alpha])
    extreme = int(np.sum(np.abs(permuted) >= abs(observed) - 1e-12))
    interval = Interval(100.0 * observed, 100.0 * float(low), 100.0 * float(high))
    return PairedComparison(interval, (extreme + 1) / (n_resamples + 1), len(keys), len(runs_a))
