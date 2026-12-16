# Earlier prediction exports

The YOLO, Mask R-CNN, semantic and RGB folders hold stitched predictions for the earlier 182-tile export. **index.csv** groups those runs for the archived **castor-eval table** command. Use the [historical checkout](../dataset/README.md) to reproduce the original evaluation. Use [dgx_10m_1280](dgx_10m_1280/README.md) for the current experiment.

The **whole_map** layers come from the earlier continuous inference on both orthomosaics. The **zones** layers come from the older 20, 25 and 30 m grids. Those layers use the matching evaluation geometry from their original experiment. The [historical exploration script](../scripts/legacy_extra_analyses.py) uses these earlier exports with a 1 m reference. The [original evaluation](../dataset/README.md) uses the archived 1.5 m protocol.
