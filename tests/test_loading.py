import gzip
from pathlib import Path

import pytest
from conftest import write_predictions

from castor_eval.loading import load_predictions


def test_gzipped_predictions_load_like_plain_ones(tmp_path: Path) -> None:
    plain = write_predictions(tmp_path / "A_S0.geojson", [((0.0, 0.0, 1.0, 1.0), 0.9)], 0.3)
    packed = tmp_path / "B_S0.geojson.gz"
    packed.write_bytes(gzip.compress(plain.read_bytes()))
    loaded = load_predictions(packed)
    assert loaded.conf_threshold == 0.3
    assert [p.confidence for p in loaded.predictions] == [0.9]


def test_feature_collection_without_features_is_rejected(tmp_path: Path) -> None:
    broken = tmp_path / "broken.geojson"
    broken.write_text('{"type": "FeatureCollection", "conf_threshold": 0.5}', encoding="utf-8")
    with pytest.raises(ValueError, match="without a feature list"):
        load_predictions(broken)
