# Castor bean mapping and spot spraying in sugarcane

This repository contains the evaluation code and material for the IGARSS 2027 manuscript. The December 2026 DGX experiment used 10 × 10 m RGB tiles at 1,280 × 1,280 px, 10% overlap, and a 1 m spray margin. Two fields were reserved for blind testing. Of the 208 test tiles, 161 have a castor bean label and 47 have none. Together the tiles cover 1.99 ha after removing overlaps and contain 138 unique annotated castor bean plants.

![Observed example from the DGX test set showing the annotated crown, stitched plant map, E3 spray zone and MRR polygon](figures/fig_dgx_flow.png)

## Results

The 31 completed runs include 30 neural runs and one deterministic index baseline. The strict map table uses the 25 runs evaluated against the original crown outlines. Precision, recall and F1 are percentages. F1 is the mean ± sample standard deviation over three seeds for the neural models. Confidence intervals use 2,000 resamples of 20 × 20 m spatial blocks.

| Model | P ↑ | R ↑ | Strict F1 ↑ | 95% CI for F1 | FP/ha ↓ |
|---|---:|---:|---:|---:|---:|
| SegFormer MiT-B2 | 86.4 | 76.1 | **80.9 ± 0.4** | 74.4–87.0 | 8.4 |
| FPN ResNet-50 | **87.8** | 73.2 | 79.8 ± 2.7 | 72.3–86.4 | **7.0** |
| U-Net RGB | 83.4 | 75.1 | 78.9 ± 3.7 | 71.5–85.7 | 10.4 |
| YOLO26n-seg | 81.2 | 76.1 | 78.5 ± 2.2 | 72.0–85.2 | 12.4 |
| U-Net RGB+VARI | 73.8 | **77.5** | 75.4 ± 4.0 | 69.0–81.9 | 19.9 |
| DeepLabV3+ | 79.8 | 69.6 | 74.3 ± 2.7 | 66.7–81.3 | 12.2 |
| Mask R-CNN | 70.1 | 68.6 | 69.1 ± 4.2 | 61.1–77.6 | 20.9 |
| ResUNet-50 | 67.9 | 65.5 | 66.6 ± 8.6 | 58.8–74.9 | 21.4 |
| Fixed NGRDI | 10.8 | 28.3 | 15.7 | 11.3–20.6 | 161.3 |

SegFormer led on mean F1. The 95% paired interval for its difference from YOLO26n-seg was −1.6 to +6.8 percentage points. FPN had the fewest false positives per hectare.

The spray table scores 20 exported zones before MRR on the same 138 crowns. E1 learns buffered targets. E2 and E3 share weights trained on the original crowns. E2 uses undilated predictions and E3 applies a 1 m margin. The validation threshold is selected separately for each route by pixel Dice against its own target (original crowns for E2, buffered crowns for E1 and E3). Four of the six neural E2/E3 seed pairs use different thresholds. The 24.4 percentage point difference in YOLO TR@90 compares the complete routes. The deterministic NGRDI rule was evaluated with and without dilation. TR@60 and TR@90 measure how many crowns reach the corresponding coverage fraction. Area is the percentage of the evaluated footprint inside the zone. Waste is the footprint percentage inside the zone and outside the union of annotated crowns buffered by 1 m. The same reference is used for Dice and Waste in every row. W expresses waste in m² per annotated plant.

| Model | Route | TR@60 (%) | TR@90 (%) | Area (%) | Waste (%) | Dice | W (m²/plant) |
|---|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-seg | E1 | 97.3 | 96.6 | 9.281 | 1.981 | 0.826 | 2.86 |
| YOLO26n-seg | E2 | 95.4 | 71.0 | 2.470 | 0.221 | 0.414 | 0.32 |
| YOLO26n-seg | E3 | 96.1 | 95.4 | 8.912 | 1.573 | 0.848 | 2.27 |
| ResUNet-50 | E1 | 94.9 | 92.3 | 9.851 | 2.286 | 0.829 | 3.30 |
| ResUNet-50 | E2 | 93.0 | 64.3 | 3.443 | 0.656 | 0.470 | 0.95 |
| ResUNet-50 | E3 | 97.3 | 96.9 | 12.692 | 4.953 | 0.741 | 7.14 |
| Fixed NGRDI | E2 | 70.3 | 46.4 | 17.719 | 14.256 | 0.265 | 20.55 |
| Fixed NGRDI | E3 | 78.3 | 77.5 | 38.483 | 31.837 | 0.284 | 45.90 |

For YOLO26n-seg E3, MRR generated about 104 polygons per seed and increased the area from 8.91% to 13.45% of the test footprint. TR@90 rose to 96.6%. These measurements describe geometric coverage on the sampled tiles.

![All evaluated footprints of the two blind test fields](figures/fig_dgx_footprints.png)

## Reproduce the tables

Install with Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run castor-eval dgx-map-table
uv run castor-eval dgx-map-table --compare SegFormer YOLO26n-seg
uv run castor-eval zone-table
uv run python scripts/extra_analyses.py
```

The map command rebuilds strict metrics and intervals from the DGX block counts. The zone command recomputes the spatial metrics from the GeoJSON layers. The extra analyses report YOLO recall by crown size, paired E2/E3 thresholds and coverage, and the broadcast reference on the same footprint. In PowerShell, you can also check the three YOLO seeds directly against the ground truth.

```powershell
$maps = @(Get-ChildItem predictions/dgx_10m_1280/H12_Y26N_T10M_D4_S?.geojson.gz | ForEach-Object FullName)
uv run castor-eval evaluate --dataset dataset/dgx_10m_1280 @maps
```

To reproduce MRR, place a checkout of [spot_spraying_polygons](https://github.com/alissonpef/spot_spraying_polygons) next to this repository.

```powershell
uv sync --extra polygons
$zones = @(Get-ChildItem predictions/dgx_10m_1280/H12_Y26N_T10M_D4_S?_E3.geojson.gz | ForEach-Object FullName)
uv run castor-eval mrr --spot-dir ../spot_spraying_polygons --zone-layers @zones
```

## Files

| Path | Contents |
|---|---|
| [dataset/dgx_10m_1280](dataset/dgx_10m_1280/README.md) | Crown polygons, tile corners and test footprint in local metric coordinates |
| [predictions/dgx_10m_1280](predictions/dgx_10m_1280/README.md) | Block counts, seed metrics, YOLO plant maps and E1/E2/E3 zones |
| [src/castor_eval](src/castor_eval) | Plant matching, bootstrap, zone scoring and the CLI |
| [dataset](dataset/README.md), [predictions](predictions/README.md) | Earlier exports, with their original test protocol |

The DGX archive and the source imagery are kept in the training workspace. The [archived evaluation and commands](https://github.com/alissonpef/uav-weed-spot-spraying/tree/63ec3e2046169423f967ae414845b8ef73cdefb1) reproduce the older whole-orthomosaic and larger-grid results with their original weights, evaluation areas, exclusion rules and margins. Whole-field coverage and throughput are outside the current experiment.

## Contributing

Academic contributions (fixes to the evaluator, new unit tests or documentation improvements) are welcome:

1. Fork the project
2. Create your branch (`git checkout -b feat/your-improvement`)
3. Run `uv run pytest`, `uv run ruff check .` and `uv run mypy src tests`
4. Commit your changes (`git commit -m 'feat: add improvement'`)
5. Push the branch (`git push origin feat/your-improvement`) and open a **Pull Request**

### Contributors

<a href="https://github.com/alissonpef/uav-weed-spot-spraying/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=alissonpef/uav-weed-spot-spraying" alt="Project contributors" />
</a>

---

<a id="license"></a>

## License

All content in this repository (source code, dataset (`dataset/`), predictions (`predictions/`), scripts and figures) is distributed under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license. See [`LICENSE`](LICENSE) for the full terms.

> **Commercial use restriction:** any commercial use, reproduction, redistribution or deployment of any part of this repository (code, images, annotations, predictions, weights or figures) is **strictly prohibited** without prior written permission from the authors and **Global Drones**.
>
> **Trained weights:** they are not distributed. Anyone who trains or uses Ultralytics YOLO with this code must comply with its **AGPL-3.0** license.

---

## Contact

**Álisson Pereira Ferreira**

- Email: [alissonpef@gmail.com](mailto:alissonpef@gmail.com)
- LinkedIn: [linkedin.com/in/alisson-pereira-ferreira](https://www.linkedin.com/in/alisson-pereira-ferreira/)
- GitHub: [@alissonpef](https://github.com/alissonpef)

Repository: [https://github.com/alissonpef/uav-weed-spot-spraying](https://github.com/alissonpef/uav-weed-spot-spraying)

---

Developed at **VISIA Lab (UFSC)** in partnership with **Global Drones** by **Alisson Pereira** and co-authors.
