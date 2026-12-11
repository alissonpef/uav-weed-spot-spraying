# Spray zones of the buffer strategies

Recorded zones of the 54 runs behind paper Table 2 and Table S14: 2 models (YOLO26n and ResUNet-50) × 3 strategies × 3 grids (20, 25 and 30 m tiles) × 3 seeds.

- **E1**: the model is trained on targets dilated by 1.5 m.
- **E2**: the model is trained on the original outlines, without dilation.
- **E3**: the predictions of the E2 model are dilated by 1.5 m after inference.

## Files

- `index.csv`: one run per row, with `zone_id`, `model`, `strategy`, `tile_size_m` and `seed`.
- `<model>_<strategy>_t<size>m_s<seed>.geojson.gz` (for example `yolo26n_e3_t20m_s0`): one feature per field (`map` = `M1` or `M2`) with the final zone, in the `local_m` frame of [`dataset/`](../../dataset/README.md#reference-frame-local_m). These are the layers recorded by the original evaluation, only translated (coordinates rounded to 0.1 mm).

The imagery and models of the grids are not in the package. To score each zone, use the evaluated area and the ground truth of the matching grid in [`dataset/grids/`](../../dataset/README.md#files):

```bash
uv run castor-eval zone-table
```

The command computes TR@60, TR@90 and W (m² of treated clean area per annotated plant) for each run and prints the mean over seeds per model, strategy and grid. TR@k and W follow the definitions in [`castor_eval/zones.py`](../../src/castor_eval/zones.py).

License: [CC BY-NC 4.0](../../LICENSE).
