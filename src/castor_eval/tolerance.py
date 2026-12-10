"""Merge-tolerant F1: one prediction over two touching crowns is not a spraying error.

Under the strict rule (one to one, IoU >= 0.5), a prediction covering two crowns becomes 1 false
positive and 2 misses. Here a plant counts as covered when the kept predictions (confidence >= τ)
cover at least `cover_min` of its area, and a prediction counts as valid when at least
`cover_min` of its area lies over ground-truth plants. Precision = valid / predictions,
recall = covered / plants. The block of each plant and each prediction is that of its
representative point, as in the strict rule. An invalid prediction lying at least half over a
real castor plant outside the ground truth (`excluded_plants.geojson`) is left out of precision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from castor_eval.evaluation import BlockKey, block_key, over_excluded
from castor_eval.loading import Plant, Prediction

EPS = 1e-9


@dataclass(frozen=True)
class ToleranceCounts:
    """Covered plants, plants, valid predictions and kept predictions."""

    covered: int
    n_plants: int
    valid: int
    n_predictions: int

    @property
    def recall(self) -> float:
        """Covered plants / plants."""
        return self.covered / self.n_plants if self.n_plants else 0.0

    @property
    def precision(self) -> float:
        """Valid predictions / kept predictions."""
        return self.valid / self.n_predictions if self.n_predictions else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of the tolerant precision and recall."""
        total = self.recall + self.precision
        return 2 * self.recall * self.precision / total if total > 0 else 0.0


@dataclass(frozen=True)
class ToleranceEvaluation:
    """Tolerant result for one seed: totals, per-block counts and covered plants."""

    counts: ToleranceCounts
    blocks: dict[BlockKey, ToleranceCounts]
    covered_plants: frozenset[tuple[str, str]]

    def block_rows(self) -> Mapping[BlockKey, Sequence[float]]:
        """Covered, plants, valid and predictions of each block (for the bootstrap)."""
        return {
            key: (c.covered, c.n_plants, c.valid, c.n_predictions) for key, c in self.blocks.items()
        }

    def statistic(self, summed: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Tolerant F1 of the summed counts (covered, plants, valid, predictions)."""
        covered, n_plants, valid, n_predictions = (summed[..., i] for i in range(4))
        recall = np.divide(covered, n_plants, out=np.zeros_like(covered), where=n_plants > 0)
        precision = np.divide(
            valid, n_predictions, out=np.zeros_like(valid), where=n_predictions > 0
        )
        total = recall + precision
        f1 = np.divide(2 * recall * precision, total, out=np.zeros_like(total), where=total > 0)
        return np.asarray(f1, dtype=np.float64)


def _fraction_inside(geometry: BaseGeometry, cover: BaseGeometry | None) -> float:
    if cover is None:
        return 0.0
    return float(geometry.intersection(cover).area) / max(float(geometry.area), EPS)


def evaluate_tolerant(
    predictions: Sequence[Prediction],
    plants: Sequence[Plant],
    map_ids: Sequence[str],
    conf_threshold: float,
    *,
    cover_min: float = 0.5,
    block_size_m: float = 20.0,
    excluded: Mapping[str, Sequence[BaseGeometry]] | None = None,
) -> ToleranceEvaluation:
    """Evaluate one seed with the merge-tolerant rule.

    Args:
        predictions: Stitched predictions from every map, in `local_m`.
        plants: Ground-truth plants.
        map_ids: Evaluated maps.
        conf_threshold: Minimum confidence (τ, from 0 to 1) to keep a prediction.
        cover_min: Minimum area fraction (from 0 to 1) for a plant to count as covered and a
            prediction as valid.
        block_size_m: Side of the bootstrap spatial block, in meters.
        excluded: Real castor plants outside the ground truth, per map; an invalid prediction over
            them is left out of precision.

    Returns:
        Total and per-block counts, and the covered plants as (map, plant_id).
    """
    blocks: dict[BlockKey, list[int]] = {}
    covered_ids: set[tuple[str, str]] = set()
    for map_id in map_ids:
        kept = [
            p.geometry_m
            for p in predictions
            if p.map_id == map_id and p.confidence >= conf_threshold
        ]
        map_plants = [p for p in plants if p.map_id == map_id]
        predicted = unary_union(kept) if kept else None
        annotated = unary_union([p.geometry_m for p in map_plants]) if map_plants else None
        map_excluded = list((excluded or {}).get(map_id, ()))
        outside = unary_union(map_excluded) if map_excluded else None
        for plant in map_plants:
            row = blocks.setdefault(block_key(map_id, plant.geometry_m, block_size_m), [0] * 4)
            row[1] += 1
            if _fraction_inside(plant.geometry_m, predicted) >= cover_min:
                row[0] += 1
                covered_ids.add((map_id, plant.plant_id))
        for geometry in kept:
            valid = _fraction_inside(geometry, annotated) >= cover_min
            if not valid and over_excluded(geometry, outside):
                continue
            row = blocks.setdefault(block_key(map_id, geometry, block_size_m), [0] * 4)
            row[3] += 1
            row[2] += int(valid)
    per_block = {key: ToleranceCounts(*values) for key, values in blocks.items()}
    totals = ToleranceCounts(*(sum(row[i] for row in blocks.values()) for i in range(4)))
    return ToleranceEvaluation(totals, per_block, frozenset(covered_ids))
