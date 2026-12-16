from pathlib import Path

import pytest

from castor_eval.cli import main


def test_dgx_map_table_uses_saved_blocks_for_means_and_pairing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    counts = tmp_path / "blocks.csv"
    counts.write_text(
        "run_id,model,seed,area_ha,map,block_x,block_y,tp,fp,fn\n"
        "a0,A,0,2,M1,0,0,2,0,0\n"
        "a0,A,0,2,M2,0,0,0,2,0\n"
        "a2,A,2,2,M1,0,0,2,0,0\n"
        "b0,B,0,2,M1,0,0,1,0,1\n"
        "b2,B,2,2,M1,0,0,1,0,1\n",
        encoding="utf-8",
    )
    argv = ["dgx-map-table", "--counts", str(counts), "--n-resamples", "50"]
    main(argv)
    output = capsys.readouterr().out
    assert "A: F1 83.3 ± 23.6 (2 seeds)" in output
    assert "P 75.0%  R 100.0%  FP/ha 0.5" in output
    main([*argv, "--compare", "A", "B"])
    assert "A - B = +16.67 pp" in capsys.readouterr().out
