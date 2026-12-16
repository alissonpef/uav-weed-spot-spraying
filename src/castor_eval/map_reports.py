"""Rebuild strict plant metrics from the spatial counts saved by the DGX evaluator."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from castor_eval.evaluation import BlockKey, Counts, RunEvaluation


@dataclass(frozen=True)
class _ReportedSeed:
    model: str
    seed: int
    area_ha: float


def load_reported_runs(path: Path) -> dict[str, dict[int, RunEvaluation]]:
    """Read one row per run and spatial block, grouping by model and seed."""
    metadata: dict[str, _ReportedSeed] = {}
    blocks: dict[str, dict[BlockKey, Counts]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            run = row["run_id"]
            seed = _ReportedSeed(row["model"], int(row["seed"]), float(row["area_ha"]))
            key = (row["map"], int(row["block_x"]), int(row["block_y"]))
            tp, fp, fn = int(row["tp"]), int(row["fp"]), int(row["fn"])
            if not math.isfinite(seed.area_ha) or seed.area_ha <= 0 or min(tp, fp, fn) < 0:
                raise ValueError(f"{path}: invalid area or counts for {run}")
            if metadata.setdefault(run, seed) != seed or key in blocks[run]:
                raise ValueError(
                    f"{path}: inconsistent run metadata or repeated block: {run} {key}"
                )
            blocks[run][key] = Counts(tp, fp, fn)
    if not metadata:
        raise ValueError(f"{path}: no map results")
    grouped: dict[str, dict[int, RunEvaluation]] = defaultdict(dict)
    for run, seed in sorted(metadata.items()):
        run_blocks = blocks[run]
        totals = Counts(
            sum(c.tp for c in run_blocks.values()),
            sum(c.fp for c in run_blocks.values()),
            sum(c.fn for c in run_blocks.values()),
        )
        if seed.seed in grouped[seed.model]:
            raise ValueError(f"{path}: repeated seed {seed.seed} for {seed.model}")
        grouped[seed.model][seed.seed] = RunEvaluation(totals, seed.area_ha, run_blocks)
    return dict(grouped)
