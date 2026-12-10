import gzip
from pathlib import Path

import pytest
from conftest import write_predictions

from castor_eval.cli import main

HIT_P1 = ((2.0, 2.0, 4.0, 4.0), 0.9)
HIT_P2 = ((25.0, 5.0, 27.0, 7.0), 0.9)
HIT_P3 = ((30.0, 12.0, 32.0, 14.0), 0.8)
ALL_HITS = [HIT_P1, HIT_P2, HIT_P3]
FALSE_POSITIVE = ((10.0, 10.0, 11.0, 11.0), 0.7)


def test_evaluate_prints_counts_and_seed_summary(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_predictions(tmp_path / "A_S0.geojson", ALL_HITS, 0.5)
    b = write_predictions(tmp_path / "A_S1.geojson", [HIT_P1, FALSE_POSITIVE], 0.5)
    main(["evaluate", str(a), str(b), "--dataset", str(dataset_dir), "--n-resamples", "50"])
    output = capsys.readouterr().out
    assert "A_S0: TP 3  FP 0  FN 0" in output
    assert "A_S1: TP 1  FP 1  FN 2" in output
    assert "(2 seeds)" in output


def test_compare_reports_positive_difference(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_predictions(tmp_path / "A_S0.geojson", ALL_HITS, 0.5)
    b = write_predictions(tmp_path / "B_S0.geojson", [FALSE_POSITIVE], 0.5)
    main(["compare", "--a", str(a), "--b", str(b), "--dataset", str(dataset_dir)])
    assert "A - B = +100.00 pp" in capsys.readouterr().out


def test_table_groups_runs_by_model(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    write_predictions(predictions_dir / "A_S0.geojson", ALL_HITS, 0.5)
    (predictions_dir / "index.csv").write_text(
        "run_id,model,seed,conf_threshold,tp,fp,fn\nA_S0,Model A,0,0.5,3,0,0\n", encoding="utf-8"
    )
    argv = ["table", "--predictions-dir", str(predictions_dir), "--dataset", str(dataset_dir)]
    main([*argv, "--n-resamples", "50"])
    assert "Model A: F1 100.0 ± 0.0 (1 seed)" in capsys.readouterr().out


def test_table_finds_runs_in_subfolders(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions_dir = tmp_path / "predictions"
    (predictions_dir / "yolo").mkdir(parents=True)
    write_predictions(predictions_dir / "yolo" / "A_S0.geojson", ALL_HITS, 0.5)
    (predictions_dir / "index.csv").write_text(
        "run_id,model,seed,conf_threshold,tp,fp,fn\nA_S0,Model A,0,0.5,3,0,0\n", encoding="utf-8"
    )
    argv = ["table", "--predictions-dir", str(predictions_dir), "--dataset", str(dataset_dir)]
    main([*argv, "--n-resamples", "50"])
    assert "Model A: F1 100.0 ± 0.0 (1 seed)" in capsys.readouterr().out


def test_table_reads_gzipped_predictions(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    predictions_dir = tmp_path / "predictions"
    predictions_dir.mkdir()
    plain = write_predictions(predictions_dir / "A_S0.geojson", ALL_HITS, 0.5)
    (predictions_dir / "A_S0.geojson.gz").write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    (predictions_dir / "index.csv").write_text(
        "run_id,model,seed,conf_threshold,tp,fp,fn\nA_S0,Model A,0,0.5,3,0,0\n", encoding="utf-8"
    )
    argv = ["table", "--predictions-dir", str(predictions_dir), "--dataset", str(dataset_dir)]
    main([*argv, "--n-resamples", "50"])
    assert "Model A: F1 100.0" in capsys.readouterr().out


MERGED_P2_P3 = ((25.0, 5.0, 32.0, 14.0), 0.9)


def test_evaluate_with_the_tolerant_rule(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_predictions(tmp_path / "A_S0.geojson", [HIT_P1, FALSE_POSITIVE], 0.5)
    main(["evaluate", str(a), "--dataset", str(dataset_dir), "--rule", "tolerant"])
    output = capsys.readouterr().out
    assert "A_S0: covered 1/3  valid 1/2" in output


def test_compare_with_the_tolerant_rule(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_predictions(tmp_path / "A_S0.geojson", ALL_HITS, 0.5)
    b = write_predictions(tmp_path / "B_S0.geojson", [HIT_P1], 0.5)
    argv = ["compare", "--a", str(a), "--b", str(b), "--dataset", str(dataset_dir)]
    main([*argv, "--rule", "tolerant", "--n-resamples", "50"])
    assert "A - B = +50.00 pp" in capsys.readouterr().out


def test_zone_reports_recall_and_clean_area(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_predictions(tmp_path / "A_S0.geojson", [HIT_P1, HIT_P2], 0.5)
    b = write_predictions(tmp_path / "A_S1.geojson", ALL_HITS, 0.5)
    # Protection slightly larger than the radius: the 64-segment zone disc stays inside the ring.
    argv = ["zone", str(a), str(b), "--dataset", str(dataset_dir), "--protection", "1.6"]
    main([*argv, "--n-resamples", "50"])
    output = capsys.readouterr().out
    assert "A_S0: CR@60 66.7%  CR@90 66.7%" in output
    assert "A_S1: CR@60 100.0%  CR@90 100.0%" in output
    assert "Zone with r = 1.5 m, frozen τ (2 seeds, 3 plants)" in output
    assert "plants below 90% in every seed: 0" in output
    assert "W 0.00 ± 0.00 m² per plant" in output


def test_zone_table_scores_published_layers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from shapely.geometry import box, mapping

    def collection(features: list[dict[str, object]]) -> str:
        return json.dumps({"type": "FeatureCollection", "features": features})

    def feature(bounds: tuple[float, float, float, float], **props: object) -> dict[str, object]:
        return {
            "type": "Feature",
            "properties": {"map": "M1", **props},
            "geometry": mapping(box(*bounds)),
        }

    grid = tmp_path / "grids" / "t20m"
    grid.mkdir(parents=True)
    (grid / "footprint.geojson").write_text(collection([feature((0, 0, 40, 20))]), "utf-8")
    plants = [feature((2, 2, 4, 4), plant_id="G1", full_area_m2=4.0)]
    plants.append(feature((30, 12, 32, 14), plant_id="G2", full_area_m2=4.0))
    (grid / "plants.geojson").write_text(collection(plants), "utf-8")
    zones = tmp_path / "zones"
    zones.mkdir()
    (zones / "index.csv").write_text(
        "zone_id,model,strategy,tile_size_m,seed,source_run\nZ0,Model,E3,20.0,0,run\n", "utf-8"
    )
    layer = collection([feature((1, 1, 5, 5)), feature((10, 10, 12, 12))])
    (zones / "Z0.geojson.gz").write_bytes(gzip.compress(layer.encode("utf-8")))
    main(["zone-table", "--zones-dir", str(zones), "--grids-dir", str(tmp_path / "grids")])
    assert "Model | E3 | 20 m: 50.0 50.0 2.0" in capsys.readouterr().out


def test_zone_threshold_override_keeps_low_confidence_plants(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    low_p3 = ((30.0, 12.0, 32.0, 14.0), 0.2)
    a = write_predictions(tmp_path / "A_S0.geojson", [HIT_P1, HIT_P2, low_p3], 0.5)
    argv = ["zone", str(a), "--dataset", str(dataset_dir), "--n-resamples", "20"]
    main(argv)
    assert "A_S0: CR@60 66.7%" in capsys.readouterr().out
    main([*argv, "--conf-threshold", "0.1"])
    output = capsys.readouterr().out
    assert "A_S0: CR@60 100.0%" in output
    assert "τ = 0.1" in output
