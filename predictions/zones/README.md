# Earlier buffer comparison on larger grids

This archive contains 54 zones for YOLO26n and ResUNet-50 on 20, 25 and 30 m grids with a 1.5 m margin. The **index.csv** identifies the model, strategy, grid and seed. Each GeoJSON feature has its field label in **map** and uses local metre coordinates.

The [grid references](../../dataset/grids) contain the original footprints, crowns and exclusions. Run **uv run castor-eval zone-table** in the [historical checkout](../../dataset/README.md) to reproduce the 54-zone analysis using the original 1.5 m protocol. The current [10 m zones](../dgx_10m_1280/README.md) use their own ground truth and are the default for **castor-eval zone-table**.
