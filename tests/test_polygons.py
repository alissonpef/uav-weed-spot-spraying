"""The bridge to MRR, with a fake `spot_spraying_polygons` (the real one is not a dependency)."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from shapely.geometry import box

from castor_eval.polygons import MRR_SETTINGS, spray_polygons

FAKE_MODULES = {
    "src/__init__.py": "",
    "src/algorithms/__init__.py": "",
    "src/algorithms/engine.py": (
        "from shapely.ops import unary_union\n"
        "CALLS = []\n"
        "def generate_spray_geometry_for_field(parts, obstacles, field, config):\n"
        "    CALLS.append((len(parts), config.kwargs['coverage_method']))\n"
        "    return unary_union(parts).envelope\n"
    ),
    "src/core/__init__.py": "",
    "src/core/config.py": (
        "class AlgorithmConfig:\n"
        "    def __init__(self, **kwargs):\n"
        "        self.kwargs = kwargs\n"
        "    def validate(self):\n"
        "        assert self.kwargs['coverage_method'] == 'mrr'\n"
    ),
    "src/geo/__init__.py": "",
    "src/geo/geometry.py": (
        "def to_polygon_list(geometry):\n"
        "    if geometry.is_empty:\n"
        "        return []\n"
        "    parts = getattr(geometry, 'geoms', [geometry])\n"
        "    return [g for g in parts if g.geom_type == 'Polygon']\n"
    ),
}


def _drop_src_modules() -> None:
    for name in [n for n in sys.modules if n == "src" or n.startswith("src.")]:
        del sys.modules[name]


@pytest.fixture
def fake_spot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "spot"
    for relative, source in FAKE_MODULES.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    _drop_src_modules()
    yield root
    _drop_src_modules()


def test_each_contiguous_field_goes_through_the_program(fake_spot: Path) -> None:
    # Two separate groups of tiles on the same map: two "fields" for the program.
    footprints = {"M1": box(0, 0, 10, 10).union(box(20, 0, 30, 10)), "M2": box(0, 0, 10, 10)}
    zones = {"M1": box(1, 1, 2, 2).union(box(3, 3, 4, 4)).union(box(21, 1, 22, 2)), "M2": None}
    result = spray_polygons(zones, footprints, fake_spot)
    engine = sys.modules["src.algorithms.engine"]
    assert engine.CALLS == [(2, "mrr"), (1, "mrr")]
    assert result.n_polygons == 2
    assert result.area_m2 == pytest.approx(9.0 + 1.0)  # envelope of (1..4) and the isolated square
    as_zones = result.as_zones()
    assert as_zones["M2"] is None
    assert as_zones["M1"] is not None
    assert as_zones["M1"].area == pytest.approx(10.0)


def test_paper_settings_do_not_dilate_again() -> None:
    assert MRR_SETTINGS["coverage_method"] == "mrr"
    assert MRR_SETTINGS["weed_buffer_m"] == 0.0
    assert MRR_SETTINGS["min_polygon_area_m2"] == 0.0
