"""Reproduce supporting manuscript results from the December 2026 DGX exports."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from shapely.geometry.base import BaseGeometry

from castor_eval.loading import (
    Plant,
    footprints_by_map,
    load_plants,
    load_predictions,
    load_tiles,
)
from castor_eval.zones import (
    ZoneEvaluation,
    build_zone,
    load_zone_layer,
    missed_in_all,
    score_zone,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "dgx_10m_1280"
PREDICTIONS = ROOT / "predictions" / "dgx_10m_1280"
YOLO_MAPS = "H12_Y26N_T10M_D4_S?.geojson.gz"
RADII_M = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


def main() -> None:
    tiles = load_tiles(DATASET / "tiles.csv")
    plants = load_plants(DATASET / "plants.geojson")
    footprints = footprints_by_map(tiles)
    broadcast = score_zone(footprints, plants, footprints)
    print(f"DGX 10 m, 1280 px: {len(tiles)} tiles, {len(plants)} crowns")
    print(f"Broadcast area outside reference: {broadcast.clean_pct_of_footprint:.1f}% of footprint")

    by_size: dict[str, list[float]] = defaultdict(list)
    with (PREDICTIONS / "map_size_classes.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "YOLO26n-seg" and int(row["n_plants"]):
                by_size[row["size_class"]].append(float(row["recall"]))
    for size, recalls in by_size.items():
        print(f"YOLO {size} crown recall: {100 * mean(recalls):.1f}%")

    pairs: dict[tuple[str, str], dict[str, tuple[float, float]]] = defaultdict(dict)
    with (PREDICTIONS / "index.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["strategy"] in ("E2", "E3") and row["model"] in ("YOLO26n-seg", "ResUNet-50"):
                layer = load_zone_layer(PREDICTIONS / f"{row['zone_id']}.geojson.gz")
                result = score_zone(layer.zones, plants, footprints)
                pairs[row["model"], row["seed"]][row["strategy"]] = (
                    float(row["threshold"]),
                    100 * result.coverage_recall(0.9),
                )
    gains: dict[str, list[float]] = defaultdict(list)
    print("Model | Seed | E2 threshold | E3 threshold | E2 TR@90 (%) | E3 TR@90 (%)")
    for (model, seed), routes in sorted(pairs.items()):
        t2, tr2 = routes["E2"]
        t3, tr3 = routes["E3"]
        print(f"{model} | {seed} | {t2:.2f} | {t3:.2f} | {tr2:.1f} | {tr3:.1f}")
        gains[model].append(tr3 - tr2)
    for model, differences in gains.items():
        print(f"{model} mean E3 minus E2 TR@90: {mean(differences):+.1f} percentage points")

    print_route_spread(plants, footprints)
    print_radius_sweep(plants, footprints)


def _mean_sd(values: list[float], digits: int = 1) -> str:
    spread = stdev(values) if len(values) > 1 else 0.0
    return f"{mean(values):.{digits}f} ± {spread:.{digits}f}"


def print_route_spread(plants: list[Plant], footprints: dict[str, BaseGeometry]) -> None:
    """Seed spread of the pre-MRR zone metrics (the zone table prints only the means)."""
    routes: dict[tuple[str, str], list[ZoneEvaluation]] = defaultdict(list)
    with (PREDICTIONS / "index.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            layer = load_zone_layer(PREDICTIONS / f"{row['zone_id']}.geojson.gz")
            routes[row["model"], row["strategy"]].append(
                score_zone(layer.zones, plants, footprints)
            )
    print("Model | Route | TR@90 (%) | Area (%) | Waste (%) | Plants below 90% in every seed")
    for (model, route), evaluations in sorted(routes.items()):
        print(
            f"{model} | {route} | "
            f"{_mean_sd([100 * e.coverage_recall(0.9) for e in evaluations])} | "
            f"{_mean_sd([e.sprayed_pct_of_footprint for e in evaluations], 2)} | "
            f"{_mean_sd([e.clean_pct_of_footprint for e in evaluations], 2)} | "
            f"{missed_in_all(evaluations, 0.9)}"
        )


def print_radius_sweep(plants: list[Plant], footprints: dict[str, BaseGeometry]) -> None:
    """Dilate the YOLO plant maps at their frozen counting thresholds by radii from 0 to 2 m."""
    sets = [load_predictions(path) for path in sorted(PREDICTIONS.glob(YOLO_MAPS))]
    print(f"YOLO26n-seg plant maps at the counting thresholds {[s.conf_threshold for s in sets]}")
    print(
        "r (m) | TR@60 (%) | TR@90 (%) | Area (%) | W (m²/plant) | Plants below 90% in every seed"
    )
    last: list[ZoneEvaluation] = []
    for radius in RADII_M:
        last = [
            score_zone(
                build_zone(s.predictions, s.conf_threshold, footprints, radius), plants, footprints
            )
            for s in sets
        ]
        print(
            f"{radius:.2f} | {_mean_sd([100 * e.coverage_recall(0.6) for e in last])} | "
            f"{_mean_sd([100 * e.coverage_recall(0.9) for e in last])} | "
            f"{_mean_sd([e.sprayed_pct_of_footprint for e in last], 2)} | "
            f"{_mean_sd([e.clean_m2_per_plant for e in last], 2)} | {missed_in_all(last, 0.9)}"
        )
    zones_1m = [build_zone(s.predictions, s.conf_threshold, footprints, 1.0) for s in sets]
    evaluations = [score_zone(z, plants, footprints) for z in zones_1m]
    below = [all(e.coverages[i] < 0.9 for e in evaluations) for i in range(len(plants))]
    by_key = {(p.map_id, p.plant_id): p for p in plants}
    for index in (i for i, flag in enumerate(below) if flag):
        plant = by_key[evaluations[0].plant_keys[index]]
        touched = any(
            q.geometry_m.intersects(plant.geometry_m)
            for s in sets
            for q in s.predictions
            if q.map_id == plant.map_id
        )
        print(
            f"Uncovered at r = 1 m in every seed: {plant.plant_id} ({plant.map_id}), "
            f"{plant.geometry_m.area:.2f} m², touched by any prediction: {touched}"
        )


if __name__ == "__main__":
    main()
