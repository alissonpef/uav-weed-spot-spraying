# Predictions

The stitched predictions of every model and seed reported in the paper, on the 182 test tiles of [`../dataset/`](../dataset/README.md). With the ground truth there, `castor-eval` recomputes every number in the paper without the imagery or the trained weights.

| | |
|---|---|
| Runs | 43: 14 models × 3 seeds, plus the deterministic ExGR baseline |
| Seeds | `s0`, `s1`, `s2` for every neural model |
| Spray zones | 54, in [`zones/`](zones/README.md) |

## Layout

```text
predictions/
├── index.csv            # one row per run: model, seed, τ, TP/FP/FN
├── yolo/                # YOLO26n-seg: main model and augmentation ablation
├── maskrcnn/            # Mask R-CNN
├── semantic/            # five semantic networks, plus their post-processing sweep
├── baseline/            # ExGR vegetation index
└── zones/               # spray zones of the buffer-strategy comparison
```

## Prediction files

Each `<run>.geojson.gz` holds one run: one feature per predicted plant, already stitched across tiles, in the [`local_m`](../dataset/README.md#reference-frame-local_m) frame, with its `confidence`. The file also records its `run_id` and its frozen confidence threshold `conf_threshold` (τ), calibrated on validation before the test set was read. The evaluator applies τ itself, so the files also keep the instances below τ (down to a confidence of 0.05), which the sensitivity analysis of the zone threshold τ_z needs.

| Folder | Files | Model | Role in the paper |
|---|---|---|---|
| `yolo/` | `yolo26n_d4_mosaic_s*` | YOLO26n-seg, exact D4 + mosaic | main model (Table I) |
| | `yolo26n_d4_s*` | YOLO26n-seg, exact D4 | Table I, augmentation ablation |
| | `yolo26n_noaug_s*` | YOLO26n-seg, no augmentation | augmentation ablation |
| `maskrcnn/` | `maskrcnn_d4_s*` | Mask R-CNN ResNet-50-FPN, exact D4 | Table I |
| `semantic/` | `<net>_calibrated_s*` | semantic network, post-processing calibrated on validation | Table I |
| | `<net>_fixed_window_s*` | the same network with a fixed 21 px local-maximum window | text (F1 before calibration) |
| `baseline/` | `exgr_fixed` | ExGR index with a fixed threshold, chosen on validation | Table I |

`<net>` is one of `unet_rgb`, `unet_rgbvari` (U-Net with RGB + VARI input), `deeplabv3p` (DeepLabV3+ ResNet-50), `fpn` (FPN ResNet-50) and `segformer` (SegFormer MiT-B2).

The semantic networks output a probability map, not instances. Plants are split by binarizing the map and taking local maxima within a window. With a fixed 21 px window (≈ 10 cm), adult canopies break into several fragments; calibrating the threshold, the window and τ on validation fixes this, and the calibrated runs are the ones in Table I.

## Tables

**`index.csv`**: one neural run per row. `castor-eval table` groups the runs by `model`.

| Column | Content |
|---|---|
| `run_id` | file name without the extension |
| `model` | model label |
| `seed` | training seed |
| `conf_threshold` | frozen τ |
| `tp`, `fp`, `fn` | strict-matching counts, reproduced by `castor-eval evaluate` |

**`semantic/postprocess_val.csv`**: the validation sweep that calibrated the semantic networks. One candidate setting per row: `run_id` (network and seed), binarization threshold `prob_threshold`, local-maximum window `window_px` (in pixels; `none` means the binarized map is not split at local maxima), `conf_threshold` and validation F1 `val_f1`.

## Usage

From the repository root:

```bash
uv run castor-eval table                                                   # Table I, grouped by model
uv run castor-eval evaluate predictions/yolo/yolo26n_d4_mosaic_s{0,1,2}.geojson.gz
uv run castor-eval compare --a predictions/yolo/yolo26n_d4_mosaic_s{0,1,2}.geojson.gz \
                           --b predictions/maskrcnn/maskrcnn_d4_s{0,1,2}.geojson.gz
uv run castor-eval zone predictions/yolo/yolo26n_d4_mosaic_s{0,1,2}.geojson.gz
uv run castor-eval zone-table                                              # Table II, from zones/
```

## License

[CC BY-NC 4.0](../LICENSE): non-commercial use, citing the paper.
