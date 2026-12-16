# DGX blind test ground truth

The test footprint includes 208 overlapping 10 m tiles at 1,280 × 1,280 px. There are 161 tiles with an annotated castor bean and 47 without a positive label. Their union covers 1.99 ha and includes 138 unique annotated castor bean plants. The training and validation sets used 540 and 102 tiles, respectively.

| Field | Test tiles | Unique plants | Evaluated area (ha) |
|---|---:|---:|---:|
| M1 | 102 | 74 | 0.975 |
| M2 | 106 | 64 | 1.015 |

- [plants.geojson](plants.geojson) contains the original annotated crown geometries used by the DGX map evaluator, with local identifiers and crown-size categories.
- [tiles.csv](tiles.csv) contains the raster dimensions and the four tile corners in order from upper left clockwise.
- [footprint.geojson](footprint.geojson) contains the union of each field's evaluated tiles.

Each field has a local east/north coordinate frame in metres. The export subtracts multiples of 20 m from the projected coordinates to preserve distances, areas and bootstrap block membership. Use these files with the [matching predictions and zones](../../predictions/dgx_10m_1280/README.md).
