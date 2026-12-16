"""Exploratory analyses on the earlier tile and whole-map exports.

From the repository root:
    uv run python scripts/legacy_extra_analyses.py

These calculations apply a 1 m reference to historical predictions. The archived
evaluator at commit 63ec3e2 reproduces the original 1.5 m protocol and exclusions.

1. Regular-grid prescription (2.5, 5 and 10 m, with and without the operational buffer).
2. TR@50 with r = 0 (equal to the tolerant recall).
3. Merges and fate of the false positives.
4. Strict F1 as a function of the minimum IoU (0.3 to 0.7).
5. Strict recall by crown size class.
6. Zone as a function of the radius r (0 to 3 m) and of the threshold tau_z.
7. Cause of each plant with less than 90% coverage at r = 1.0 m.
8. Strict F1 and TR@90 per field (M1 and M2).
9. Whole-orthomosaic continuous evaluation (spray-zone comparison separated from MRR).
"""

from __future__ import annotations

import csv
import math
import statistics as st
from pathlib import Path

from shapely.geometry import box
from shapely.ops import unary_union

from castor_eval.evaluation import evaluate_run
from castor_eval.loading import footprints_by_map, load_plants, load_predictions, load_tiles
from castor_eval.matching import match_greedy
from castor_eval.zones import (
    build_zone,
    load_footprints,
    load_zone_layer,
    score_zone,
)

ROOT = Path(".")
DS = ROOT / "dataset"
PRED = ROOT / "predictions"
BUFFER_M = 1.0
plants = load_plants(DS / "plants.geojson")
footprints = footprints_by_map(load_tiles(DS / "tiles.csv"))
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


MAIN = runs("yolo26n_d4", range(3))

# 1. Grid prescription: a cell is marked if any kept prediction touches it
print("Historical exports, 1 m exploratory reference, all unmatched detections counted as FP")
print(f"== Grid prescription (YOLO26n D4, 3 seeds, {len(load_tiles(DS / 'tiles.csv'))} tiles)")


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
    (
        f"E3 r={BUFFER_M:g} m",
        lambda s: build_zone(s.predictions, s.conf_threshold, footprints, BUFFER_M),
    ),
    ("E3 r=0.25 m", lambda s: build_zone(s.predictions, s.conf_threshold, footprints, 0.25)),
    ("grid 2.5 m", lambda s: grid_zone(s, 2.5)),
    ("grid 5 m", lambda s: grid_zone(s, 5.0)),
    ("grid 10 m", lambda s: grid_zone(s, 10.0)),
    (f"grid 2.5 m + {BUFFER_M:g} m", lambda s: grid_zone(s, 2.5, BUFFER_M)),
    (f"grid 5 m + {BUFFER_M:g} m", lambda s: grid_zone(s, 5.0, BUFFER_M)),
    ("whole area (F)", lambda s: dict(footprints)),
]:
    ev = [score_zone(maker(s), plants, footprints, protection_radius_m=BUFFER_M) for s in MAIN]
    rows[label] = ev
    print(
        f"{label:18s} TR@90 {ms([100 * e.coverage_recall(0.9) for e in ev])}  "
        f"TR@60 {ms([100 * e.coverage_recall(0.6) for e in ev])}  "
        f"zone/plant {ms([e.zone_m2_per_plant for e in ev])} m²  "
        f"W {ms([e.clean_m2_per_plant for e in ev], 2)} m²/plant  "
        f"zone % of F {ms([100 * e.zone_area_m2 / F_AREA for e in ev], 2)}"
    )
print(
    f"evaluated area |F| = {F_AREA:.0f} m² ({F_AREA / 10_000:.2f} ha) / "
    f"{N} plants = {F_AREA / N:,.0f} m² per plant"
)

# 2. Tolerant recall = TR@50 with r = 0
ev0 = [
    score_zone(
        build_zone(s.predictions, s.conf_threshold, footprints, 0.0),
        plants,
        footprints,
        protection_radius_m=BUFFER_M,
    )
    for s in MAIN
]
print("\n== TR@50 with r=0:", ms([100 * e.coverage_recall(0.5) for e in ev0]))

# 3. Merges and fate of the false positives
print("\n== Merges (kept prediction covering >= 50% of 2+ plants) and FPs")
CONFIGS = [
    ("YOLO26n-seg D4", "yolo26n_d4", range(3)),
    ("Mask R-CNN D4", "maskrcnn_d4", range(3)),
    ("ResUNet-50 D4", "resunet50_d4", range(3)),
    ("U-Net RGB+VARI D4", "unet_rgbvari_d4", range(3)),
    ("U-Net RGB D4", "unet_rgb_d4", range(3)),
    ("FPN D4", "fpn_d4", range(3)),
    ("DeepLabV3+ D4", "deeplabv3p_d4", range(3)),
    ("SegFormer D4", "segformer_d4", range(3)),
    ("RGB index (ExG/ExGR/NGRDI)", "rgb_index", range(1)),
]
for name, prefix, seeds in CONFIGS:
    fused, fp_bg, fp_near, npred = [], [], [], []
    for s in runs(prefix, seeds):
        nf = nb = nn = nk = 0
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
            nk += len(kept)
            for p in kept:
                cov = [g for g in mp if g.intersection(p.geometry_m).area >= 0.5 * g.area]
                if len(cov) >= 2:
                    nf += 1
            matches = match_greedy([p.geometry_m for p in kept], mp, 0.5)
            for i, p in enumerate(kept):
                if i in matches:
                    continue
                g = p.geometry_m
                if any(g.intersects(x) for x in mp):
                    nn += 1
                else:
                    nb += 1
        fused.append(nf)
        fp_bg.append(nb)
        fp_near.append(nn)
        npred.append(nk)
    print(
        f"{name:30s} pred {st.mean(npred):.1f}  merges {st.mean(fused):.1f}  "
        f"FP: over a plant {st.mean(fp_near):.1f}, on background {st.mean(fp_bg):.1f}"
    )

# 4. Strict F1 as a function of the minimum IoU (models of Table I)
IOU_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
print("\n== Strict F1 by minimum IoU (3 seeds): " + " | ".join(f"{t:.1f}" for t in IOU_THRESHOLDS))
TABLE_1 = [
    ("YOLO26n-seg D4", "yolo26n_d4", range(3)),
    ("Mask R-CNN D4", "maskrcnn_d4", range(3)),
    ("ResUNet-50 D4", "resunet50_d4", range(3)),
    ("U-Net RGB+VARI D4", "unet_rgbvari_d4", range(3)),
    ("U-Net RGB D4", "unet_rgb_d4", range(3)),
    ("FPN D4", "fpn_d4", range(3)),
    ("DeepLabV3+ D4", "deeplabv3p_d4", range(3)),
    ("SegFormer D4", "segformer_d4", range(3)),
    ("RGB index", "rgb_index", range(1)),
]
for name, prefix, seed_range in TABLE_1:
    seeds = runs(prefix, seed_range)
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
            ).counts.f1
            for s in seeds
        ]
        cells.append(ms(f1))
    print(f"{name:18s} " + " | ".join(cells))

# 5. Strict recall by crown size class (YOLO26n-seg D4)
print("\n== Strict recall by crown size class (YOLO26n-seg D4, 3 seeds)")
by_class: dict[str, list[tuple[int, int]]] = {}
for s in MAIN:
    ev = evaluate_run(s.predictions, plants, footprints, s.conf_threshold)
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

# 6. Zone sensitivity to the radius r (frozen tau) and to the threshold tau_z
print("\n== Zone by radius r (frozen tau; 3 seeds)")


def zone_row(label, evaluations):
    """Print TR@60, TR@90, zone and W per plant (mean ± SD over seeds)."""
    print(
        f"{label:12s} TR@60 {ms([100 * e.coverage_recall(0.6) for e in evaluations])}  "
        f"TR@90 {ms([100 * e.coverage_recall(0.9) for e in evaluations])}  "
        f"zone/plant {ms([e.zone_m2_per_plant for e in evaluations])} m²  "
        f"W {ms([e.clean_m2_per_plant for e in evaluations], 2)} m²/plant"
    )


for radius in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
    zone_row(
        f"r = {radius:.2f} m",
        [
            score_zone(
                build_zone(s.predictions, s.conf_threshold, footprints, radius),
                plants,
                footprints,
                protection_radius_m=BUFFER_M,
            )
            for s in MAIN
        ],
    )
print(f"\n== Zone by threshold tau_z (r = {BUFFER_M:g} m; 3 seeds)")
for tau_z in (0.05, 0.10, 0.15, 0.20):
    zone_row(
        f"tau_z = {tau_z:.2f}",
        [
            score_zone(
                build_zone(s.predictions, min(tau_z, s.conf_threshold), footprints, BUFFER_M),
                plants,
                footprints,
                protection_radius_m=BUFFER_M,
            )
            for s in MAIN
        ],
    )

# 7. Cause of each plant below 90% coverage
print(f"\n== Plants with C_i < 0.9 at r = {BUFFER_M:g} m, by cause (mean per seed)")
causes: dict[str, list[int]] = {"no prediction": [], "below tau": [], "partial": []}
for s in MAIN:
    e = score_zone(
        build_zone(s.predictions, s.conf_threshold, footprints, BUFFER_M),
        plants,
        footprints,
        protection_radius_m=BUFFER_M,
    )
    count = dict.fromkeys(causes, 0)
    by_key = {(p.map_id, p.plant_id): p for p in plants}
    for key, coverage in zip(e.plant_keys, e.coverages, strict=True):
        if coverage >= 0.9:
            continue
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

# 8. Strict F1 and TR@90 per field (YOLO26n-seg D4)
print(f"\n== Per field (YOLO26n-seg D4, 3 seeds; zone with r = {BUFFER_M:g} m)")
for map_id in sorted(footprints):
    map_plants = [p for p in plants if p.map_id == map_id]
    f1, cr90 = [], []
    for s in MAIN:
        ev = evaluate_run(
            [p for p in s.predictions if p.map_id == map_id],
            map_plants,
            {map_id: footprints[map_id]},
            s.conf_threshold,
        )
        f1.append(100 * ev.counts.f1)
        zone = score_zone(
            build_zone(s.predictions, s.conf_threshold, footprints, BUFFER_M),
            plants,
            footprints,
            protection_radius_m=BUFFER_M,
        )
        covered = [
            c for k, c in zip(zone.plant_keys, zone.coverages, strict=True) if k[0] == map_id
        ]
        cr90.append(100 * sum(c >= 0.9 for c in covered) / len(covered))
    print(f"{map_id}: {len(map_plants)} plants  strict F1 {ms(f1)}  TR@90 {ms(cr90)}")

# 9. Whole-orthomosaic continuous evaluation (spray-zone comparison separated from MRR)
WM_DS = DS / "whole_map"
WM_PR = PRED / "whole_map"
if WM_DS.exists() and WM_PR.exists():
    import gzip
    import json

    from shapely.affinity import translate

    wm_plants = load_plants(WM_DS / "plants.geojson")
    wm_fp = load_footprints(WM_DS / "footprint.geojson")

    with (WM_PR / "index.csv").open(encoding="utf-8", newline="") as f:
        wm_rows = list(csv.DictReader(f))

    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in wm_rows:
        groups.setdefault((row["model"], row["strategy"]), []).append(row)

    print("\n== Whole-orthomosaic spray-zone comparison (pre-MRR; models & buffer strategies)")
    for (model, strat), items in groups.items():
        tr60s, tr90s, areas, wastes, misseds, dices, ws = [], [], [], [], [], [], []
        for row in items:
            p = WM_PR / f"{row['run_id']}.geojson.gz"
            layer = load_zone_layer(p)
            ev = score_zone(layer.zones, wm_plants, wm_fp, protection_radius_m=BUFFER_M)
            tr60s.append(100 * ev.coverage_recall(0.6))
            tr90s.append(100 * ev.coverage_recall(0.9))
            areas.append(ev.sprayed_pct_of_footprint)
            wastes.append(ev.clean_pct_of_footprint)
            misseds.append(ev.missed_pct_of_plants)
            dices.append(ev.dice_micro)
            ws.append(ev.clean_m2_per_plant)
        s_ha = st.mean(float(r["throughput_s_per_ha"]) for r in items)
        print(
            f"{model} {strat}: TR@60 {ms(tr60s)}%  TR@90 {ms(tr90s)}%  "
            f"Area {ms(areas, 3)}%  Waste {ms(wastes, 3)}%  Missed {ms(misseds)}%  "
            f"Dice {ms(dices, 3)}  W {ms(ws)} m²/pl  {s_ha:.2f} s/ha"
        )

    print(
        "\n== Whole-orthomosaic MRR prescription post-processing "
        "(separate from model comparison)"
    )
    for (model, strat), items in groups.items():
        tr60s, tr90s, areas, wastes, ws, polys = [], [], [], [], [], []
        for row in items:
            p = WM_PR / f"{row['run_id']}_mrr.geojson.gz"
            if not p.exists():
                continue
            doc = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
            polys.append(len(doc["features"]))
            layer = load_zone_layer(p)
            ev = score_zone(layer.zones, wm_plants, wm_fp, protection_radius_m=BUFFER_M)
            tr60s.append(100 * ev.coverage_recall(0.6))
            tr90s.append(100 * ev.coverage_recall(0.9))
            areas.append(ev.sprayed_pct_of_footprint)
            wastes.append(ev.clean_pct_of_footprint)
            ws.append(ev.clean_m2_per_plant)
        if not polys:
            continue
        print(
            f"{model} {strat} -> MRR: TR@60 {ms(tr60s)}%  TR@90 {ms(tr90s)}%  "
            f"Area {ms(areas, 3)}%  Waste {ms(wastes, 3)}%  W {ms(ws)} m²/pl  Polys {ms(polys)}"
        )

    print("\n== Positional error simulation on whole map (seed 0)")
    angles = [i * math.pi / 4.0 for i in range(8)]
    for label, fname in [
        ("YOLO26n-seg D4 E3 spray zone", "yolo26n_d4_e3_t10m_s0.geojson.gz"),
        ("YOLO26n-seg D4 E3 -> MRR", "yolo26n_d4_e3_t10m_s0_mrr.geojson.gz"),
    ]:
        zpath = WM_PR / fname
        if not zpath.exists():
            continue
        z0 = load_zone_layer(zpath).zones
        base60 = score_zone(z0, wm_plants, wm_fp, protection_radius_m=BUFFER_M).coverage_recall(0.6)
        pts = []
        for d in (0.0, 0.5, 1.0, 1.5, 2.0):
            if d == 0.0:
                pts.append("0m:100.0%")
                continue
            vals = [
                score_zone(
                    {
                        m: translate(g, xoff=d * math.cos(a), yoff=d * math.sin(a)) if g else None
                        for m, g in z0.items()
                    },
                    wm_plants,
                    wm_fp,
                    protection_radius_m=BUFFER_M,
                ).coverage_recall(0.6)
                for a in angles
            ]
            pts.append(f"{d:g}m:{100.0 * st.mean(vals) / base60:.1f}%")
        print(f"{label}: " + "  ".join(pts))
