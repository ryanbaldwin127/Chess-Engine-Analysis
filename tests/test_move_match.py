"""Tests for evaluation/move_match.py. Run: python -m pytest tests/test_move_match.py -v"""

import json

import chess
import pyarrow as pa
import pyarrow.parquet as pq

from evaluation.move_match import main, read_positions, summarize


def write_val(tmp_path):
    board = chess.Board()
    rows = {"fen": [], "uci": [], "repetition_count": [], "white_elo": [], "black_elo": []}
    for uci in ["e2e4", "e7e5", "g1f3", "b8c6"]:
        rows["fen"].append(board.fen())
        rows["uci"].append(uci)
        rows["repetition_count"].append(0)
        rows["white_elo"].append(1500)
        rows["black_elo"].append(2300)
        board.push_uci(uci)
    val = tmp_path / "val"
    val.mkdir()
    pq.write_table(pa.table(rows), val / "part-00000.parquet")
    return val


def test_read_positions_takes_movers_rating(tmp_path):
    rows = read_positions(write_val(tmp_path), 4)
    assert [r["elo"] for r in rows] == [1500, 2300, 1500, 2300]


def test_summarize_bands():
    s = summarize([1, 0, 1, 1], [1500, 1500, 2300, 2300])
    assert s["top1"] == 0.75
    assert s["by_rating"]["1400-1800"]["top1"] == 0.5 and s["by_rating"]["2200-4000"]["top1"] == 1.0


def test_random_and_material_end_to_end(tmp_path):
    out = tmp_path / "mm.json"
    main(["--players", "random", "material", "--positions", "4", "--workers", "1", "--chunk", "2",
          "--simulations", "8", "--val-dir", str(write_val(tmp_path)), "--out", str(out)])
    res = json.loads(out.read_text())
    rows = read_positions(tmp_path / "val", 4)
    expected = sum(1 / chess.Board(r["fen"]).legal_moves.count() for r in rows) / 4
    assert abs(res["Random"]["top1"] - expected) < 1e-9
    assert 0 <= res["Material-MCTS"]["top1"] <= 1 and res["Material-MCTS"]["positions"] == 4
