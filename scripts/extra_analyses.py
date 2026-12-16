"""Reproduce supporting manuscript results from the December 2026 DGX exports."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from castor_eval.loading import footprints_by_map, load_plants, load_tiles
from castor_eval.zones import load_zone_layer, score_zone

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "dgx_10m_1280"
PREDICTIONS = ROOT / "predictions" / "dgx_10m_1280"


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


if __name__ == "__main__":
    main()
