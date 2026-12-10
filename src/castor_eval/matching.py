"""Greedy prediction → plant matching by IoU, as in the paper's evaluation."""

from __future__ import annotations

from collections.abc import Sequence

from shapely import STRtree
from shapely.geometry.base import BaseGeometry

EPS = 1e-12


def polygon_iou(geom_a: BaseGeometry, geom_b: BaseGeometry) -> float:
    """IoU between two polygons (0 when the union is degenerate)."""
    union_m2 = float(geom_a.union(geom_b).area)
    if union_m2 <= EPS:
        return 0.0
    return float(geom_a.intersection(geom_b).area) / union_m2


def match_greedy(
    predictions: Sequence[BaseGeometry],
    plants: Sequence[BaseGeometry],
    iou_threshold: float,
) -> dict[int, int]:
    """Match each prediction, in the given order, to the free plant of highest IoU (COCO rule).

    Predictions must come in decreasing order of confidence. A prediction is matched only if
    its best IoU with a still-free plant is at least `iou_threshold`.

    Returns {prediction index: plant index}.
    """
    if not plants:
        return {}
    tree = STRtree(list(plants))
    matched: dict[int, int] = {}
    taken: set[int] = set()
    for pred_idx, prediction in enumerate(predictions):
        best_iou, best_plant = 0.0, -1
        for plant_idx in tree.query(prediction, predicate="intersects").tolist():
            if plant_idx in taken:
                continue
            iou = polygon_iou(prediction, plants[plant_idx])
            if iou > best_iou:
                best_iou, best_plant = iou, plant_idx
        if best_plant >= 0 and best_iou >= iou_threshold:
            matched[pred_idx] = best_plant
            taken.add(best_plant)
    return matched
