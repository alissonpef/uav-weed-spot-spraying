# Blind test set: castor bean in sugarcane

The per-plant ground truth of the paper's blind test set, with everything `castor-eval` needs to recompute the per-plant metrics (F1, FP/ha) and the spray-zone metrics (CR@k, W) from the predictions published in [`../predictions/`](../predictions/). It also includes 10 sample tiles with their imagery. It does not include training or validation data, nor the imagery of the other tiles.

| | |
|---|---|
| Fields | 2, unseen in training (`M1` and `M2`) |
| Tiles | 182 of ≈ 10 × 10 m (92 in `M1`, 90 in `M2`), RGB 1024 × 1024 px, no overlap |
| Evaluated area | 1.82 ha |
| Plants in the ground truth | 138 (74 in `M1`, 64 in `M2`) |
| Released imagery | 10 sample tiles |

## Files

```text
dataset/
├── plants.geojson            # ground truth: the 138 plants
├── excluded_plants.geojson   # real castor plants outside the ground truth (not counted as errors)
├── tiles.csv                 # position of the 182 tiles (gives the evaluated area)
├── grids/t{20,25,30}m/       # the same ground truth on 20, 25 and 30 m tiles
└── samples/                  # 10 sample tiles
    ├── images/
    └── labels/
```

All coordinates are in meters in the [`local_m`](#reference-frame-local_m) reference frame.

### Ground truth

**`plants.geojson`**: one feature per plant, with the annotated outline clipped to the evaluated area. Predictions are matched against it.

| Property | Content |
|---|---|
| `plant_id` | plant identifier |
| `map` | `M1` or `M2` |
| `full_area_m2` | total canopy area, including the part outside the tiles |
| `size_class` | `seedling` < 0.10 m² ≤ `young` < 0.30 m² ≤ `medium` < 0.80 m² ≤ `adult` |

**`excluded_plants.geojson`**: 18 real castor plants that are not part of the ground truth, split by the `scope` property:

- `outside_crop` (12): plants annotated on bare soil, outside the sugarcane: 11 small ones and the stretch of a large patch that falls inside the tiles.
- `audit_confirmed` (6): unannotated plants that the agronomist confirmed while reviewing the model's background false positives, each with its `audit_id`.

They are not among the 138 plants, the counts or CR@k. A prediction not matched to a plant whose area lies at least 50% on one of them counts neither as a hit nor as a false positive, and their 1.5 m surroundings are not counted as treated clean area (W): spraying over a real castor plant is not waste.

**`tiles.csv`**: one tile per row, with the size in pixels and the four corners (`ul`, `ur`, `lr`, `ll`: upper left, upper right, lower right, lower left). The union of the tiles is the evaluated area, used for FP/ha and to clip the zone.

**`grids/t20m/`, `t25m/`, `t30m/`**: the bases with 20, 25 and 30 m tiles used to compare the buffer strategies (paper Table II and Table S12). They cover the same two fields and the same 138 plants, with more plant-free area. The imagery of these bases is not released; the zones of each run are already available in [`../predictions/zones/`](../predictions/zones/README.md). Each folder has:

| File | Content |
|---|---|
| `footprint.geojson` | evaluated area per field, with `area_m2` (10.93, 15.07 and 18.55 ha in the three grids) |
| `plants.geojson` | the 138 plants clipped to that area, with their own `plant_id` and `base_a_plant_id` (the `plant_id` of the same plant in the 10 m base, when it is also inside that area) |
| `excluded_plants.geojson` | the 18 plants outside the ground truth in that area: 14 `outside_crop` and 4 of the 6 `audit_confirmed` (the other 2 fall outside the grid area) |

### Samples (`samples/`)

Ten tiles to see what castor looks like in the imagery and to run `castor-eval predict` with a model of your own. They are not enough to reproduce the paper's numbers; those come from the published predictions.

- `samples/images/`: `M1_T002`, `M1_T004`, `M1_T015`, `M1_T033`, `M1_T046`, `M2_T008`, `M2_T009`, `M2_T028`, `M2_T033` and `M2_T047`, as PNG with no embedded metadata. They were picked from the interior of the crop, with no road or field edge, and have 1 to 4 plants each; `M2_T028` also has a plant confirmed in the audit.
- `samples/labels/`: the polygons of the same plants in YOLO segmentation format (single class, coordinates normalized per tile).

## Reference frame `local_m`

x grows east and y grows north, in meters. Each field was moved from UTM to near the origin by a translation of an integer multiple of 20 m. Areas, IoU and the 20 × 20 m block grid of the bootstrap are therefore exactly those of the original UTM, but the coordinates do not reveal where the fields are. The GeoJSON files in this package are not in WGS84; the `coordinate_frame` member of each file records this.

## How to evaluate

With [`castor-eval`](../README.md#usage-and-reproducibility), from the repository root:

```bash
uv run castor-eval evaluate predictions/yolo/yolo26n_d4_mosaic_s0.geojson.gz   # F1, FP/ha and CI per plant
uv run castor-eval zone predictions/yolo/yolo26n_d4_mosaic_s0.geojson.gz       # zone CR@k and W
uv run castor-eval zone-table                                              # the 54 grid zones
```

The frozen confidence threshold (τ) of each model and seed is in [`../predictions/index.csv`](../predictions/index.csv).

To implement the evaluation yourself:

1. **Prediction.** Run the model on each tile and move the masks to `local_m` by interpolating the corners in `tiles.csv` (pixel (0, 0) is the `ul` corner).
2. **Stitching.** Two instances from different tiles that touch their own tile's border (within 2 px) and lie within 5 cm of each other are the same plant: merge them into one polygon, keeping the higher of the two confidences. Instances from the same tile are never merged.
3. **Strict matching.** Keep the predictions with confidence ≥ τ and match them one to one to the plants in `plants.geojson` at IoU ≥ 0.5, greedily, from the highest confidence to the lowest. An unmatched prediction is a false positive, unless at least 50% of its area lies on a feature of `excluded_plants.geojson`; then it does not count.
4. **FP/ha and CI.** FP/ha uses the area of the 182 tiles (1.82 ha). The CI comes from a bootstrap over 20 × 20 m blocks: the block of each plant or prediction is `(floor(x / 20), floor(y / 20))` of its representative point.
5. **Merge-tolerant rule.** A plant is covered if the kept predictions cover at least 50% of its area; a prediction is valid if at least 50% of its area lies on plants in `plants.geojson`. Invalid predictions with at least 50% of their area on `excluded_plants.geojson` do not count.
6. **Zone.** Merge the kept predictions of each field, dilate by r = 1.5 m and clip to the union of the tiles. CR@k is the fraction of the 138 plants with at least k of their area inside the zone. W is the zone area more than 1.5 m from any feature of `plants.geojson` or `excluded_plants.geojson`, divided by 138.

## Anonymization and verification

Field, tile and plant identifiers were renamed, the metadata of the source platform (project, field, capture) was removed and the coordinates were translated to `local_m`, without the UTM zone. The package contains no mosaic of any field.

The ground truth was generated from the same source used in the paper, and the grids and the plants outside the ground truth were exported from the same test with the same translation. With the published predictions, `castor-eval` reproduces the TP/FP/FN counts of every seed in `../predictions/index.csv`, and `zone-table` recomputes CR@k and W for the 54 grid runs.

## License

[CC BY-NC 4.0](../LICENSE): non-commercial use, citing the paper.
