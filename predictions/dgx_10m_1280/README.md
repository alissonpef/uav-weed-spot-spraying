# DGX 10 m prediction files

These files derive from the completed December 2026 run of mamona_segmentation/configs/dgx_experiments.yaml. The 25 map reports include eight neural configurations with three seeds each and one deterministic NGRDI baseline. Six additional neural runs learned a buffered target for E1. The map evaluator scored only runs trained on original crown outlines.

| File | Contents |
|---|---|
| [map_runs.csv](map_runs.csv) | Frozen validation thresholds, strict counts, precision, recall, F1, per-seed F1 intervals, AP and area |
| [map_blocks.csv](map_blocks.csv) | TP, FP and FN per seed and 20 × 20 m block |
| [map_size_classes.csv](map_size_classes.csv) | Number of annotated and detected crowns by size |
| [index.csv](index.csv) | 20 pre-MRR vector zones and their source run, route and frozen validation threshold |
| [zone_raster_metrics.csv](zone_raster_metrics.csv) | Original raster metrics on 208 test tiles and 202 annotated fragments |
| H12_Y26N_T10M_D4_S?.geojson.gz | Three locally reproduced YOLO plant maps at the frozen counting thresholds |
| *_E?.geojson.gz | DGX zone layers in the same local metre frames as the [test footprint](../../dataset/dgx_10m_1280/README.md) |

The YOLO maps preserve one feature per stitched detection at or above the frozen threshold. The property **n_sources** records how many distinct tiles contributed to that detection. The three strict TP/FP/FN triplets agree with the DGX reports.

E2 and E3 share a checkpoint and use independently calibrated thresholds listed in **index.csv**. For YOLO seed 1, E2 uses 0.15 and E3 uses 0.10. E3 applies its 1 m margin under its own threshold.

The zone layers were reconstructed in the DGX run from the test tiles and reprojected into local coordinates. The manuscript rescores the vector layers against 138 unique crowns and a common 1 m reference. For the original raster metrics, E2 uses the original crown mask for pixel Dice and Waste, while E1 and E3 use the buffered reference. Raster TR counts each annotated tile fragment. The manuscript's vector TR counts each annotated plant once.

See the [reproduction commands](../../README.md#reproduce-the-tables).
