"""Run YOLO-seg weights on the dataset tiles and save the predictions stitched on the map.

Requires the `predict` extra (Ultralytics and OpenCV). Reproduces the paper's predictor: minimum
confidence of 0.001, 1280 px input (10 m tiles), masks at tile resolution (`retina_masks`), up to
300 instances per tile, mask binarized at 0.5 and components smaller than 25 px² discarded. An
instance "touches the border" if it lies within 2 px of it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.validation import make_valid

from castor_eval.loading import Tile, load_tiles
from castor_eval.stitching import TileInstance, stitch

MIN_CONFIDENCE = 0.001
IMAGE_SIZE_PX = 1280
MAX_DETECTIONS = 300
MASK_THRESHOLD = 0.5
MIN_COMPONENT_AREA_PX = 25
BORDER_MARGIN_PX = 2


def _polygonal_part(geometry: BaseGeometry) -> BaseGeometry | None:
    """Keep only the polygonal parts (make_valid may return lines or points)."""
    if isinstance(geometry, Polygon | MultiPolygon):
        return geometry
    if isinstance(geometry, GeometryCollection):
        polygons = [g for g in geometry.geoms if isinstance(g, Polygon | MultiPolygon)]
        return unary_union(polygons) if polygons else None
    return None


def mask_to_geometry_px(mask_hw: npt.NDArray[np.bool_]) -> BaseGeometry | None:
    """Instance mask → valid (Multi)Polygon in pixels; separate lobes become parts."""
    import cv2

    mask_u8 = np.ascontiguousarray(mask_hw, dtype=np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts: list[BaseGeometry] = []
    for contour in contours:
        points_xy = contour.reshape(-1, 2).astype(np.float64)
        if points_xy.shape[0] < 3 or cv2.contourArea(contour) < MIN_COMPONENT_AREA_PX:
            continue
        repaired = _polygonal_part(make_valid(Polygon(points_xy)))
        if repaired is not None:
            parts.append(repaired)
    if not parts:
        return None
    geometry = _polygonal_part(make_valid(unary_union(parts)))
    if geometry is None or geometry.is_empty or float(geometry.area) < MIN_COMPONENT_AREA_PX:
        return None
    return geometry


def pixels_to_local(points_px: npt.NDArray[np.float64], tile: Tile) -> npt.NDArray[np.float64]:
    """Pixels (x to the right, y down) → `local_m`, interpolating the four corners."""
    (ul, ur, lr, ll) = (np.asarray(c, dtype=np.float64) for c in tile.corners_m)
    u = (points_px[:, 0] / tile.width_px)[:, None]
    v = (points_px[:, 1] / tile.height_px)[:, None]
    top = ul + u * (ur - ul)
    bottom = ll + u * (lr - ll)
    return np.asarray(top + v * (bottom - top), dtype=np.float64)


def _touches_border(geometry_px: BaseGeometry, tile: Tile) -> bool:
    min_x, min_y, max_x, max_y = (float(v) for v in geometry_px.bounds)
    return (
        min_x <= BORDER_MARGIN_PX
        or min_y <= BORDER_MARGIN_PX
        or max_x >= tile.width_px - BORDER_MARGIN_PX
        or max_y >= tile.height_px - BORDER_MARGIN_PX
    )


def _tile_instances(result: Any, tile: Tile) -> list[TileInstance]:
    if result.masks is None or result.boxes is None:
        return []
    masks_nhw = result.masks.data.detach().cpu().numpy() > MASK_THRESHOLD
    confidences = result.boxes.conf.detach().cpu().numpy()
    instances = []
    for mask_hw, confidence in zip(masks_nhw, confidences, strict=True):
        geometry_px = mask_to_geometry_px(mask_hw)
        if geometry_px is None:
            continue
        geometry_m = shapely.transform(geometry_px, lambda xy: pixels_to_local(xy, tile))
        border = _touches_border(geometry_px, tile)
        instances.append(TileInstance(geometry_m, float(confidence), (tile.name,), border))
    return instances


def _predict_map(
    model: Any,
    tiles: list[Tile],
    images_dir: Path,
    device: str | None,
    imgsz: int = IMAGE_SIZE_PX,
) -> list[TileInstance]:
    instances: list[TileInstance] = []
    for tile in sorted(tiles, key=lambda t: t.name):
        image = images_dir / f"{tile.name}.png"
        if not image.exists():  # the public package ships only a few sample tiles
            continue
        results = model.predict(
            str(image),
            conf=MIN_CONFIDENCE,
            imgsz=imgsz,
            retina_masks=True,
            max_det=MAX_DETECTIONS,
            device=device,
            verbose=False,
        )
        if results:
            instances.extend(_tile_instances(results[0], tile))
    return stitch(instances)


def predict_dataset(
    weights: Path,
    dataset_dir: Path,
    output: Path,
    conf_threshold: float,
    device: str | None,
    imgsz: int = IMAGE_SIZE_PX,
) -> None:
    """Predict every tile, stitch per map and write a GeoJSON in `local_m`.

    Args:
        weights: YOLO-seg weights (`.pt`); the file name without extension becomes the `run_id`.
        dataset_dir: Folder with `tiles.csv` and `samples/images/<tile>.png`.
        output: Output GeoJSON; missing folders are created.
        conf_threshold: Confidence threshold (from 0 to 1) frozen on validation. It is only stored
            in the file (the evaluator applies it); every instance with confidence >= 0.001
            is written.
        device: Ultralytics device (e.g. "cpu", "0"); `None` lets the library choose.
        imgsz: Square inference resolution in pixels (default 1280 for 10 m tiles).
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    tiles = load_tiles(dataset_dir / "tiles.csv")
    features = []
    for map_id in sorted({t.map_id for t in tiles}):
        map_tiles = [t for t in tiles if t.map_id == map_id]
        for inst in _predict_map(
            model, map_tiles, dataset_dir / "samples" / "images", device, imgsz
        ):
            properties = {"map": map_id, "confidence": inst.confidence}
            features.append(
                {"type": "Feature", "properties": properties, "geometry": mapping(inst.geometry_m)}
            )
    document = {
        "type": "FeatureCollection",
        "run_id": weights.stem,
        "conf_threshold": conf_threshold,
        "features": features,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document), encoding="utf-8")
