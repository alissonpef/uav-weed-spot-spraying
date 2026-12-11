"""Command line: evaluate predictions, compare configurations and rebuild the paper's tables."""

from __future__ import annotations

import argparse
import csv
import io
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shapely.geometry.base import BaseGeometry

from castor_eval.bootstrap import BlockedRun, paired_comparison, seed_mean_interval
from castor_eval.evaluation import RunEvaluation, evaluate_run
from castor_eval.loading import (
    Plant,
    footprints_by_map,
    load_plants,
    load_predictions,
    load_tiles,
)
from castor_eval.tolerance import ToleranceEvaluation, evaluate_tolerant
from castor_eval.zones import (
    ZoneEvaluation,
    build_zone,
    load_excluded,
    load_footprints,
    load_zone_layer,
    missed_in_all,
    score_zone,
)

DEFAULT_DATASET = Path("dataset")
DEFAULT_PREDICTIONS = Path("predictions")
DEFAULT_ZONES = DEFAULT_PREDICTIONS / "zones"
STRICT = "strict"
TOLERANT = "tolerant"


def _evaluate_files(
    files: Sequence[Path], dataset_dir: Path, rule: str = STRICT
) -> list[RunEvaluation] | list[ToleranceEvaluation]:
    """Evaluate each prediction file (one seed) with rule `rule`, using the file's threshold."""
    plants = load_plants(dataset_dir / "plants.geojson")
    footprints = footprints_by_map(load_tiles(dataset_dir / "tiles.csv"))
    excluded = load_excluded(dataset_dir / "excluded_plants.geojson")
    sets = [load_predictions(path) for path in files]
    if rule == TOLERANT:
        return [
            evaluate_tolerant(
                s.predictions, plants, list(footprints), s.conf_threshold, excluded=excluded
            )
            for s in sets
        ]
    return [
        evaluate_run(s.predictions, plants, footprints, s.conf_threshold, excluded=excluded)
        for s in sets
    ]


def _format_run(name: str, run: RunEvaluation | ToleranceEvaluation) -> str:
    if isinstance(run, ToleranceEvaluation):
        t = run.counts
        return (
            f"{name}: covered {t.covered}/{t.n_plants}  valid {t.valid}/{t.n_predictions}  "
            f"P {100 * t.precision:.1f}%  R {100 * t.recall:.1f}%  tolerant F1 {100 * t.f1:.2f}%"
        )
    c = run.counts
    return (
        f"{name}: TP {c.tp}  FP {c.fp}  FN {c.fn}  P {100 * c.precision:.1f}%  "
        f"R {100 * c.recall:.1f}%  F1 {100 * c.f1:.2f}%  FP/ha {run.fp_per_ha:.1f}"
    )


def _seeds_label(n_seeds: int) -> str:
    return f"{n_seeds} seed" if n_seeds == 1 else f"{n_seeds} seeds"


def _format_seed_summary(
    runs: Sequence[RunEvaluation] | Sequence[ToleranceEvaluation], n_resamples: int
) -> str:
    f1_pct = [100 * run.counts.f1 for run in runs]
    spread = statistics.stdev(f1_pct) if len(f1_pct) > 1 else 0.0
    interval = seed_mean_interval(runs, n_resamples=n_resamples)
    return (
        f"F1 {statistics.mean(f1_pct):.1f} ± {spread:.1f} ({_seeds_label(len(runs))}); "
        f"95% CI of the mean [{interval.low_pp:.1f}; {interval.high_pp:.1f}]"
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Print the metrics of each seed and, with more than one, the summary with CI."""
    runs = _evaluate_files(args.predictions, args.dataset, args.rule)
    for path, run in zip(args.predictions, list[object](runs), strict=True):
        assert isinstance(run, RunEvaluation | ToleranceEvaluation)
        print(_format_run(path.name.split(".")[0], run))
    if len(runs) > 1:
        print(_format_seed_summary(runs, args.n_resamples))


def cmd_compare(args: argparse.Namespace) -> None:
    """Print the difference A - B between seed means, with paired CI and p-value."""
    runs_a = _evaluate_files(args.a, args.dataset, args.rule)
    runs_b = _evaluate_files(args.b, args.dataset, args.rule)
    result = paired_comparison(runs_a, runs_b, n_resamples=args.n_resamples)
    i = result.interval
    print(
        f"A - B = {i.estimate_pp:+.2f} pp  95% CI [{i.low_pp:+.2f}; {i.high_pp:+.2f}]  "
        f"p = {result.p_value:.4f}  ({result.n_seeds} seeds, {result.n_blocks} blocks)"
    )


def _index_groups(predictions_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    with (predictions_dir / "index.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["model"]].append(_prediction_file(predictions_dir, row["run_id"]))
    return groups


def _prediction_file(predictions_dir: Path, run_id: str) -> Path:
    """Prediction file of a run, compressed (`.geojson.gz`) or not, in any subfolder."""
    for suffix in (".geojson.gz", ".geojson"):
        candidate = predictions_dir / f"{run_id}{suffix}"
        if candidate.exists():
            return candidate
        matches = sorted(predictions_dir.rglob(f"{run_id}{suffix}"))
        if len(matches) > 1:
            raise ValueError(f"More than one file for {run_id} in {predictions_dir}: {matches}")
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Predictions for {run_id} not found in {predictions_dir}")


def cmd_table(args: argparse.Namespace) -> None:
    """Print one summary line per model listed in the predictions' `index.csv`."""
    for model, files in _index_groups(args.predictions_dir).items():
        runs = _evaluate_files(files, args.dataset, args.rule)
        precision = statistics.mean(100 * r.counts.precision for r in runs)
        recall = statistics.mean(100 * r.counts.recall for r in runs)
        print(f"{model}: {_format_seed_summary(runs, args.n_resamples)}")
        if args.rule == TOLERANT:
            print(f"    P {precision:.1f}%  R {recall:.1f}%")
        else:
            fp_ha = statistics.mean(r.fp_per_ha for r in runs if isinstance(r, RunEvaluation))
            print(f"    P {precision:.1f}%  R {recall:.1f}%  FP/ha {fp_ha:.1f}")


def _mean_sd(values: Sequence[float], digits: int = 1) -> str:
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.{digits}f} ± {spread:.{digits}f}"


def _recall_line(evaluations: Sequence[ZoneEvaluation], k: float, n_resamples: int) -> str:
    values = [100 * e.coverage_recall(k) for e in evaluations]
    runs: list[BlockedRun] = [e.recall_blocks(k) for e in evaluations]
    interval = seed_mean_interval(runs, n_resamples=n_resamples)
    return (
        f"TR@{round(100 * k)} {_mean_sd(values)}%  "
        f"95% CI of the mean [{interval.low_pp:.1f}; {interval.high_pp:.1f}]"
    )


def _format_zone(evaluations: Sequence[ZoneEvaluation], n_resamples: int) -> list[str]:
    lines = [_recall_line(evaluations, k, n_resamples) for k in (0.6, 0.9)]
    lines.append(f"plants below 90% in every seed: {missed_in_all(evaluations, 0.9)}")
    lines.append(
        f"zone {_mean_sd([e.zone_m2_per_plant for e in evaluations])} m² per plant; "
        f"W {_mean_sd([e.clean_m2_per_plant for e in evaluations], 2)} m² per plant "
        f"({_mean_sd([e.clean_pct_of_zone for e in evaluations])}% of the zone)"
    )
    lines.append(
        f"Area {_mean_sd([e.sprayed_pct_of_footprint for e in evaluations], 2)}%  "
        f"Waste {_mean_sd([e.clean_pct_of_footprint for e in evaluations], 2)}%  "
        f"Missed {_mean_sd([e.missed_pct_of_plants for e in evaluations], 2)}%  "
        f"Dice {_mean_sd([e.dice_micro for e in evaluations], 3)}"
    )
    return lines


def cmd_zone(args: argparse.Namespace) -> None:
    """Build the zone of each seed and print TR@k, W and, optionally, the MRR polygons."""
    plants = load_plants(args.dataset / "plants.geojson")
    footprints = footprints_by_map(load_tiles(args.dataset / "tiles.csv"))
    excluded = load_excluded(args.dataset / "excluded_plants.geojson")
    sets = [load_predictions(path) for path in args.predictions]
    zones = [
        build_zone(s.predictions, args.conf_threshold or s.conf_threshold, footprints, args.radius)
        for s in sets
    ]
    evaluations = [
        score_zone(z, plants, footprints, excluded=excluded, protection_radius_m=args.protection)
        for z in zones
    ]
    for prediction_set, evaluation in zip(sets, evaluations, strict=True):
        print(
            f"{prediction_set.run_id}: TR@60 {100 * evaluation.coverage_recall(0.6):.1f}%  "
            f"TR@90 {100 * evaluation.coverage_recall(0.9):.1f}%  "
            f"zone {evaluation.zone_area_m2:.0f} m²  "
            f"W {evaluation.clean_m2_per_plant:.2f} m²/plant"
        )
    tau = f"τ = {args.conf_threshold}" if args.conf_threshold else "frozen τ"
    n_plants = evaluations[0].n_plants
    print(f"Zone with r = {args.radius} m, {tau} ({len(sets)} seeds, {n_plants} plants):")
    for line in _format_zone(evaluations, args.n_resamples):
        print(f"    {line}")
    if args.spot_dir is not None:
        _report_polygons(args, zones, plants, footprints, excluded)


def _report_polygons(
    args: argparse.Namespace,
    zones: Sequence[dict[str, Any]],
    plants: Sequence[Plant],
    footprints: dict[str, BaseGeometry],
    excluded: dict[str, list[BaseGeometry]],
) -> None:
    # Deferred import: the MRR lives in the spot_spraying_polygons repository, not this package.
    from castor_eval.polygons import spray_polygons

    results = [spray_polygons(z, footprints, args.spot_dir) for z in zones]
    evaluations = [
        score_zone(
            r.as_zones(), plants, footprints, excluded=excluded, protection_radius_m=args.protection
        )
        for r in results
    ]
    zone_m2 = [sum(float(g.area) for g in z.values() if g is not None) for z in zones]
    print("Spray polygons (MRR):")
    print(
        f"    {_mean_sd([float(r.n_polygons) for r in results])} polygons; "
        f"{_mean_sd([r.area_m2 for r in results], 0)} m² "
        f"({_mean_sd([r.area_m2 / len(plants) for r in results])} m² per plant; "
        f"{_mean_sd([100 * r.area_m2 / z - 100 for r, z in zip(results, zone_m2, strict=True)], 0)}"
        "% over the zone)"
    )
    for line in _format_zone(evaluations, args.n_resamples):
        print(f"    {line}")


def cmd_zone_table(args: argparse.Namespace) -> None:
    """Score the published zones and print TR@60, TR@90 and W per model, strategy and grid."""
    groups: dict[tuple[str, str], dict[int, list[ZoneEvaluation]]] = defaultdict(dict)
    grids: dict[int, tuple[list[Plant], dict[str, BaseGeometry], dict[str, list[BaseGeometry]]]]
    grids = {}
    with (args.zones_dir / "index.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        size = round(float(row["tile_size_m"]))
        if size not in grids:
            grid_dir = args.grids_dir / f"t{size}m"
            grids[size] = (
                load_plants(grid_dir / "plants.geojson"),
                load_footprints(grid_dir / "footprint.geojson"),
                load_excluded(grid_dir / "excluded_plants.geojson"),
            )
        plants, footprints, excluded = grids[size]
        layer = load_zone_layer(args.zones_dir / f"{row['zone_id']}.geojson.gz")
        evaluation = score_zone(layer.zones, plants, footprints, excluded=excluded)
        groups[(row["model"], row["strategy"])].setdefault(size, []).append(evaluation)
    print("model | strategy | grid: TR@60, TR@90 (%) and W (m² per plant), mean over seeds")
    for (model, strategy), by_size in sorted(groups.items()):
        cells = []
        for size, evaluations in sorted(by_size.items()):
            tr60 = statistics.mean(100 * e.coverage_recall(0.6) for e in evaluations)
            tr90 = statistics.mean(100 * e.coverage_recall(0.9) for e in evaluations)
            wasted = statistics.mean(e.clean_m2_per_plant for e in evaluations)
            cells.append(f"{size} m: {tr60:.1f} {tr90:.1f} {wasted:.1f}")
        print(f"{model} | {strategy} | " + " | ".join(cells))


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--n-resamples", type=int, default=2000)


def _add_rule(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rule",
        choices=(STRICT, TOLERANT),
        default=STRICT,
        help="strict: one to one with IoU >= 0.5; tolerant: merge-tolerant (coverage >= 50%%).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the parser with one subcommand per evaluation (each one sets `handler`)."""
    parser = argparse.ArgumentParser(prog="castor-eval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate one or more seeds.")
    evaluate.add_argument("predictions", type=Path, nargs="+")
    evaluate.set_defaults(handler=cmd_evaluate)
    compare = commands.add_parser("compare", help="Paired block bootstrap between A and B.")
    compare.add_argument("--a", type=Path, nargs="+", required=True)
    compare.add_argument("--b", type=Path, nargs="+", required=True)
    compare.set_defaults(handler=cmd_compare)
    table = commands.add_parser("table", help="Rebuild the per-model table from predictions/.")
    table.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS)
    table.set_defaults(handler=cmd_table)
    for sub in (evaluate, compare, table):
        _add_common(sub)
        _add_rule(sub)
    _add_zone_commands(commands)
    _add_predict_command(commands)
    return parser


def _add_zone_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    zone = commands.add_parser(
        "zone", help="Spray zone from the predictions (TR@k, W and, optionally, MRR)."
    )
    zone.add_argument("predictions", type=Path, nargs="+")
    zone.add_argument("--radius", type=float, default=1.5, help="Dilation radius (m).")
    zone.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="Zone threshold; by default, the frozen threshold of each seed.",
    )
    zone.add_argument(
        "--protection", type=float, default=1.5, help="Protection radius around plants (m)."
    )
    zone.add_argument(
        "--spot-dir",
        type=Path,
        default=None,
        help="Folder of the spot_spraying_polygons repository: builds the MRR polygons.",
    )
    _add_common(zone)
    zone.set_defaults(handler=cmd_zone)
    zone_table = commands.add_parser(
        "zone-table", help="Rebuild the buffer-strategy table from the published zones."
    )
    zone_table.add_argument("--zones-dir", type=Path, default=DEFAULT_ZONES)
    zone_table.add_argument("--grids-dir", type=Path, default=DEFAULT_DATASET / "grids")
    zone_table.set_defaults(handler=cmd_zone_table)


def _add_predict_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    predict = commands.add_parser(
        "predict", help="Run YOLO weights on the tiles and save predictions ('predict' extra)."
    )
    predict.add_argument("weights", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--conf-threshold", type=float, required=True)
    predict.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    predict.add_argument("--device", default=None)
    predict.set_defaults(handler=_cmd_predict)


def _cmd_predict(args: argparse.Namespace) -> None:
    # Deferred import: Ultralytics is only required by this command.
    from castor_eval.predict import predict_dataset

    predict_dataset(args.weights, args.dataset, args.output, args.conf_threshold, args.device)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point of `castor-eval`; `argv` defaults to `sys.argv[1:]`."""
    # The Windows console defaults to cp1252, which would garble "±", "τ" and "²".
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    args.handler(args)
