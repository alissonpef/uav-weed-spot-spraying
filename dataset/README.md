# Earlier blind-test export

The earlier release contains 182 test tiles (1,024 px, no overlap), the original 138-plant GeoJSON, tile corners and ten RGB examples. Its local coordinate frame and coverage differ from the December 2026 experiment. Use [dgx_10m_1280](dgx_10m_1280/README.md) for the manuscript results.

To reproduce the original scores, run the archived evaluator with its matching geometry and exclusion rules in a separate checkout. From the repository root run

```bash
git worktree add --detach ../castor-eval-legacy 63ec3e2046169423f967ae414845b8ef73cdefb1
cd ../castor-eval-legacy
uv run castor-eval evaluate --dataset dataset predictions/yolo/yolo26n_d4_mosaic_s0.geojson.gz
```
