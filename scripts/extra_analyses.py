"""Paper numbers that the castor-eval commands do not print directly.

From the repository root:
    uv run python scripts/extra_analyses.py

1. Regular-grid prescription (2.5, 5 and 10 m, with and without the 1.5 m margin; Table S13).
2. CR@50 with r = 0 (equal to the tolerant recall).
3. Merges and fate of the false positives (Table S7).
4. W and clean area per hectare on the 20 to 30 m grids (Table S12).
5. Strict F1 as a function of the minimum IoU (0.3 to 0.7; Table S9).
6. Strict recall by crown size class.
7. Zone as a function of the radius r (0 to 3 m) and of the threshold tau_z (Table S13).
8. Cause of each plant with less than 90% coverage at r = 1.5 m.
9. Strict F1 and CR@90 per field (M1 and M2).
"""

from __future__ import annotations

import csv
import math
import statistics as st
from pathlib import Path

import numpy as np
from shapely.geometry import box
from shapely.ops import unary_union

from castor_eval.evaluation import evaluate_run, over_excluded
from castor_eval.loading import footprints_by_map, load_plants, load_predictions, load_tiles
from castor_eval.matching import match_greedy
from castor_eval.zones import (
    build_zone,
    load_excluded,
    load_footprints,
    load_zone_layer,
    score_zone,
)

ROOT = Path(".")
DS = ROOT / "dataset"
PRED = ROOT / "predictions"
plants = load_plants(DS / "plants.geojson")
footprints = footprints_by_map(load_tiles(DS / "tiles.csv"))
excluded = load_excluded(DS / "excluded_plants.geojson")
N = len(plants)
F_AREA = sum(f.area for f in footprints.values())


def ms(values, d=1):
    """Mean ± sample standard deviation with `d` decimals (only the mean for a single value)."""
    return (
        f"{st.mean(values):.{d}f} ± {st.stdev(values):.{d}f}"
        if len(values) > 1
        else f"{values[0]:.{d}f}"
    )


def runs(prefix, seeds):
    """Load the predictions `<prefix>_s<seed>` from any subfolder of `predictions/`."""
    return [load_predictions(next(PRED.rglob(f"{prefix}_s{s}.geojson.gz"))) for s in seeds]


MAIN = runs("yolo26n_d4_mosaic", range(3))

# 1. Grid prescription: a cell is marked if any kept prediction touches it
print("== Grid prescription (YOLO26n D4+mosaic, 3 seeds, base A)")


def grid_zone(pset, cell, margin=0.0):
    """Regular-grid zone: `cell` m cells touching any kept prediction,
    dilated by `margin` m, clipped to the evaluated area."""
    zones = {}
    for map_id, fp in footprints.items():
        kept = [
            p.geometry_m
            for p in pset.predictions
            if p.map_id == map_id and p.confidence >= pset.conf_threshold
        ]
        cells = set()
        for g in kept:
            if margin:
                g = g.buffer(margin)
            minx, miny, maxx, maxy = g.bounds
            for i in range(math.floor(minx / cell), math.floor(maxx / cell) + 1):
                for j in range(math.floor(miny / cell), math.floor(maxy / cell) + 1):
                    c = box(i * cell, j * cell, (i + 1) * cell, (j + 1) * cell)
                    if c.intersects(g):
                        cells.add((i, j))
        if not cells:
            zones[map_id] = None
            continue
        z = unary_union(
            [box(i * cell, j * cell, (i + 1) * cell, (j + 1) * cell) for i, j in cells]
        ).intersection(fp)
        zones[map_id] = None if z.is_empty else z
    return zones


rows = {}
for label, maker in [
    ("E3 r=1.5 m", lambda s: build_zone(s.predictions, s.conf_threshold, footprints, 1.5)),
    ("E3 r=0.25 m", lambda s: build_zone(s.predictions, s.conf_threshold, footprints, 0.25)),
    ("grid 2.5 m", lambda s: grid_zone(s, 2.5)),
    ("grid 5 m", lambda s: grid_zone(s, 5.0)),
    ("grid 10 m", lambda s: grid_zone(s, 10.0)),
    ("grid 2.5 m + 1.5 m", lambda s: grid_zone(s, 2.5, 1.5)),
    ("grid 5 m + 1.5 m", lambda s: grid_zone(s, 5.0, 1.5)),
    ("whole area (F)", lambda s: dict(footprints)),
]:
    ev = [score_zone(maker(s), plants, footprints, excluded=excluded) for s in MAIN]
    rows[label] = ev
    print(
        f"{label:18s} CR@90 {ms([100 * e.coverage_recall(0.9) for e in ev])}  "
        f"CR@60 {ms([100 * e.coverage_recall(0.6) for e in ev])}  "
        f"zone/plant {ms([e.zone_m2_per_plant for e in ev])} m²  "
        f"W {ms([e.clean_m2_per_plant for e in ev], 2)} m²/plant  "
        f"zone % of F {ms([100 * e.zone_area_m2 / F_AREA for e in ev], 2)}"
    )
print(
    f"whole field: 171.2 ha imaged / {N} plants = {1_712_000 / N:,.0f} m² per plant; "
    f"|F| = {F_AREA:.0f} m²"
)

# 2. Tolerant recall = CR@50 with r = 0
ev0 = [
    score_zone(
        build_zone(s.predictions, s.conf_threshold, footprints, 0.0),
        plants,
        footprints,
        excluded=excluded,
    )
    for s in MAIN
]
print("\n== CR@50 with r=0:", ms([100 * e.coverage_recall(0.5) for e in ev0]))

# 3. Merges and fate of the false positives
print("\n== Merges (kept prediction covering >= 50% of 2+ plants) and FPs")
CONFIGS = [
    ("YOLO26n D4+mosaic", "yolo26n_d4_mosaic", range(3)),
    ("YOLO26n D4", "yolo26n_d4", range(3)),
    ("Mask R-CNN", "maskrcnn_d4", range(3)),
    ("U-Net RGB+VARI (fixed window)", "unet_rgbvari_fixed_window", range(3)),
    ("FPN (fixed window)", "fpn_fixed_window", range(3)),
    ("DeepLabV3+ (fixed window)", "deeplabv3p_fixed_window", range(3)),
    ("U-Net RGB (fixed window)", "unet_rgb_fixed_window", range(3)),
    ("SegFormer (fixed window)", "segformer_fixed_window", range(3)),
    ("U-Net RGB+VARI (calibrated)", "unet_rgbvari_calibrated", range(3)),
    ("FPN (calibrated)", "fpn_calibrated", range(3)),
    ("DeepLabV3+ (calibrated)", "deeplabv3p_calibrated", range(3)),
    ("SegFormer (calibrated)", "segformer_calibrated", range(3)),
    ("U-Net RGB (calibrated)", "unet_rgb_calibrated", range(3)),
]
for name, prefix, seeds in CONFIGS:
    fused, fused_plants, fp_excl, fp_bg, fp_near, npred = [], [], [], [], [], []
    for s in runs(prefix, seeds):
        nf = nfp = ne = nb = nn = nk = 0
        for map_id in footprints:
            kept = sorted(
                (
                    p
                    for p in s.predictions
                    if p.map_id == map_id and p.confidence >= s.conf_threshold
                ),
                key=lambda p: -p.confidence,
            )
            mp = [p.geometry_m for p in plants if p.map_id == map_id]
            ex = unary_union(excluded[map_id]) if excluded.get(map_id) else None
            nk += len(kept)
            for p in kept:
                cov = [g for g in mp if g.intersection(p.geometry_m).area >= 0.5 * g.area]
                if len(cov) >= 2:
                    nf += 1
                    nfp += len(cov)
            matches = match_greedy([p.geometry_m for p in kept], mp, 0.5)
            for i, p in enumerate(kept):
                if i in matches:
                    continue
                g = p.geometry_m
                if over_excluded(g, ex):
                    ne += 1
                elif any(g.intersects(x) for x in mp):
                    nn += 1
                else:
                    nb += 1
        fused.append(nf)
        fused_plants.append(nfp)
        fp_excl.append(ne)
        fp_bg.append(nb)
        fp_near.append(nn)
        npred.append(nk)
    print(
        f"{name:30s} pred {st.mean(npred):.1f}  merges {st.mean(fused):.1f} "
        f"(plants {st.mean(fused_plants):.1f})  FP: over a plant {st.mean(fp_near):.1f}, "
        f"on background {st.mean(fp_bg):.1f}; over castor outside the ground truth (not counted) "
        f"{st.mean(fp_excl):.1f}"
    )

# 4. 20-30 m grids: exact W and clean-area rate per plant-free hectare
print("\n== Grids: W (m²/plant, 2 decimals) and clean area per ha of plant-free area")
index = list(csv.DictReader((PRED / "zones" / "index.csv").open(encoding="utf-8")))
grids = {}
for size in (20, 25, 30):
    gd = DS / "grids" / f"t{size}m"
    grids[size] = (
        load_plants(gd / "plants.geojson"),
        load_footprints(gd / "footprint.geojson"),
        load_excluded(gd / "excluded_plants.geojson"),
    )
agg = {}
for row in index:
    size = int(float(row["tile_size_m"]))
    gp, gf, ge = grids[size]
    layer = load_zone_layer(PRED / "zones" / f"{row['zone_id']}.geojson.gz")
    e = score_zone(layer.zones, gp, gf, excluded=ge)
    prot = 0.0
    for m, f in gf.items():
        geoms = [p.geometry_m for p in gp if p.map_id == m] + list(ge.get(m, []))
        prot += unary_union([g.buffer(1.5) for g in geoms]).intersection(f).area
    free_ha = (e.footprint_area_m2 - prot) / 1e4
    key = (row["model"], row["strategy"], size)
    agg.setdefault(key, []).append(
        (
            e.coverage_recall(0.9),
            e.clean_m2_per_plant,
            e.clean_area_m2 / free_ha,
            e.zone_area_m2,
            free_ha,
        )
    )
for key in sorted(agg):
    v = agg[key]
    cr90, w, clean_ha, zone_m2 = (np.mean([x[i] for x in v]) for i in range(4))
    print(
        f"{key[0]:10s} {key[1]} {key[2]} m: CR@90 {100 * cr90:.1f}  W {w:.2f}  "
        f"clean area {clean_ha:.1f} m²/plant-free ha  total zone {zone_m2:.0f} m²  "
        f"plant-free area {v[0][4]:.2f} ha"
    )
for size in (20, 25, 30):
    e2 = np.mean([x[1] for x in agg[("YOLO26n", "E2", size)]])
    e3 = np.mean([x[1] for x in agg[("YOLO26n", "E3", size)]])
    print(f"W ratio E3/E2 YOLO {size} m: {e3 / e2:.1f}")

# 5. Strict F1 as a function of the minimum IoU (models of Table I; Table S9)
IOU_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
print("\n== Strict F1 by minimum IoU (3 seeds): " + " | ".join(f"{t:.1f}" for t in IOU_THRESHOLDS))
TABLE_1 = [
    ("YOLO26n D4+mosaic", "yolo26n_d4_mosaic"),
    ("YOLO26n D4", "yolo26n_d4"),
    ("Mask R-CNN", "maskrcnn_d4"),
    ("U-Net RGB+VARI", "unet_rgbvari_calibrated"),
    ("FPN", "fpn_calibrated"),
    ("DeepLabV3+", "deeplabv3p_calibrated"),
    ("U-Net RGB", "unet_rgb_calibrated"),
    ("SegFormer", "segformer_calibrated"),
]
for name, prefix in TABLE_1:
    seeds = runs(prefix, range(3))
    cells = []
    for iou in IOU_THRESHOLDS:
        f1 = [
            100
            * evaluate_run(
                s.predictions,
                plants,
                footprints,
                s.conf_threshold,
                iou_threshold=iou,
                excluded=excluded,
            ).counts.f1
            for s in seeds
        ]
        cells.append(ms(f1))
    print(f"{name:18s} " + " | ".join(cells))

# 6. Strict recall by crown size class (YOLO26n D4+mosaic)
print("\n== Strict recall by crown size class (YOLO26n D4+mosaic, 3 seeds)")
by_class: dict[str, list[tuple[int, int]]] = {}
for s in MAIN:
    ev = evaluate_run(s.predictions, plants, footprints, s.conf_threshold, excluded=excluded)
    for size_class, hit_total in ev.detected_by_size_class.items():
        by_class.setdefault(size_class, []).append(hit_total)
for size_class in ("seedling", "young", "medium", "adult"):
    if size_class not in by_class:
        continue
    hits = [h for h, _ in by_class[size_class]]
    total = by_class[size_class][0][1]
    print(
        f"{size_class:8s} {total:3d} plants  hits {st.mean(hits):.1f} per seed  "
        f"recall {100 * sum(hits) / (total * len(hits)):.1f}%"
    )

# 7. Zone sensitivity to the radius r (frozen tau) and to the threshold tau_z (r = 1.5 m)
print("\n== Zone by radius r (frozen tau; 3 seeds)")


def zone_row(label, evaluations):
    """Print CR@60, CR@90, zone and W per plant (mean ± SD over seeds)."""
    print(
        f"{label:12s} CR@60 {ms([100 * e.coverage_recall(0.6) for e in evaluations])}  "
        f"CR@90 {ms([100 * e.coverage_recall(0.9) for e in evaluations])}  "
        f"zone/plant {ms([e.zone_m2_per_plant for e in evaluations])} m²  "
        f"W {ms([e.clean_m2_per_plant for e in evaluations], 2)} m²/plant"
    )


for radius in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
    zone_row(
        f"r = {radius:.2f} m",
        [
            score_zone(
                build_zone(s.predictions, s.conf_threshold, footprints, radius),
                plants,
                footprints,
                excluded=excluded,
            )
            for s in MAIN
        ],
    )
print("\n== Zone by threshold tau_z (r = 1.5 m; 3 seeds)")
for tau_z in (0.05, 0.10, 0.15, 0.20):
    zone_row(
        f"tau_z = {tau_z:.2f}",
        [
            score_zone(
                build_zone(s.predictions, min(tau_z, s.conf_threshold), footprints, 1.5),
                plants,
                footprints,
                excluded=excluded,
            )
            for s in MAIN
        ],
    )

# 8. Cause of each plant below 90% coverage (r = 1.5 m, frozen tau)
print("\n== Plants with C_i < 0.9 at r = 1.5 m, by cause (mean per seed)")
causes: dict[str, list[int]] = {"no prediction": [], "below tau": [], "partial": []}
for s in MAIN:
    e = score_zone(
        build_zone(s.predictions, s.conf_threshold, footprints, 1.5),
        plants,
        footprints,
        excluded=excluded,
    )
    count = dict.fromkeys(causes, 0)
    by_key = {(p.map_id, p.plant_id): p for p in plants}
    for key, coverage in zip(e.plant_keys, e.coverages, strict=True):
        if coverage >= 0.9:
            continue
        # partial: the zone covers part of the crown (usually the zone of a neighboring plant);
        # below tau: only predictions with confidence < tau over the crown; no prediction: none.
        plant = by_key[key].geometry_m
        over = [p for p in s.predictions if p.map_id == key[0] and p.geometry_m.intersects(plant)]
        if coverage > 0:
            count["partial"] += 1
        elif over:
            count["below tau"] += 1
        else:
            count["no prediction"] += 1
    for cause, n in count.items():
        causes[cause].append(n)
total = [sum(v) for v in zip(*causes.values(), strict=True)]
print(
    f"total {st.mean(total):.1f}: "
    + ", ".join(f"{cause} {st.mean(v):.1f}" for cause, v in causes.items())
)

# 9. Strict F1 and CR@90 per field (YOLO26n D4+mosaic)
print("\n== Per field (YOLO26n D4+mosaic, 3 seeds; zone with r = 1.5 m)")
for map_id in sorted(footprints):
    map_plants = [p for p in plants if p.map_id == map_id]
    f1, cr90 = [], []
    for s in MAIN:
        ev = evaluate_run(
            [p for p in s.predictions if p.map_id == map_id],
            map_plants,
            {map_id: footprints[map_id]},
            s.conf_threshold,
            excluded=excluded,
        )
        f1.append(100 * ev.counts.f1)
        zone = score_zone(
            build_zone(s.predictions, s.conf_threshold, footprints, 1.5),
            plants,
            footprints,
            excluded=excluded,
        )
        covered = [
            c for k, c in zip(zone.plant_keys, zone.coverages, strict=True) if k[0] == map_id
        ]
        cr90.append(100 * sum(c >= 0.9 for c in covered) / len(covered))
    print(f"{map_id}: {len(map_plants)} plants  strict F1 {ms(f1)}  CR@90 {ms(cr90)}")
