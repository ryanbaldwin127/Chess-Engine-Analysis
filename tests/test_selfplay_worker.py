"""Tests for training/selfplay_worker.py: tiny network on the CPU, short games."""

import json

import chess
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from chesszero.config import load_config
from chesszero.dataset import encode_row
from chesszero.encoding import board_to_planes
from chesszero.model import ChessNet
from chesszero.storage import is_temp, save_weights
from training.selfplay_worker import run_worker, to_table

SIMS, PARALLEL, PER_FILE, CAP = 8, 4, 3, 16
NETWORK = {"residual_blocks": 1, "filters": 8, "tower": "stand_in"}


def config(simulations=SIMS) -> dict:
    cfg = load_config()
    cfg["condition"] = 0
    cfg["mcts"]["simulations"] = simulations
    cfg["selfplay"].update(parallel_games=PARALLEL, games_per_file=PER_FILE, max_plies=CAP,
                           weights_poll_seconds=0.05)
    return cfg


def publish(run_dir, version, seed=0):
    torch.manual_seed(seed)
    model = ChessNet(NETWORK["residual_blocks"], NETWORK["filters"], tower="stand_in")
    save_weights(model, NETWORK, version, 0, run_dir / "weights" / "latest.pt")


def work(run_dir, **kw):
    kw.setdefault("seed", 0)
    return run_worker(config(kw.pop("simulations", SIMS)), run_dir, device="cpu", quiet=True, **kw)


def files(run_dir):
    return sorted((run_dir / "inbox").glob("*.parquet"))


def read(path):
    table = pq.read_table(path)
    return table, json.loads(table.schema.metadata[b"selfplay"])


@pytest.fixture
def run_dir(tmp_path):
    publish(tmp_path, 1)
    return tmp_path


def test_writes_complete_files(run_dir):
    summary = work(run_dir, max_files=2)
    assert summary["files"] == 2 and summary["stopped"] == "file limit"
    paths = files(run_dir)
    assert len(paths) == 2 and len({p.name for p in paths}) == 2
    assert not [p for p in run_dir.rglob("*") if is_temp(p)]
    for path in paths:
        table, info = read(path)
        rows = table.to_pylist()
        assert info["games"] == PER_FILE and info["plies"] == len(rows)
        assert sum(g["plies"] for g in info["games_info"]) == len(rows)
        assert info["evals"] == sum(g["evals"] for g in info["games_info"])
        assert len(rows) <= info["evals"] <= len(rows) * (SIMS + 1)    # terminal positions are free
        assert all(sum(r["policy_visits"]) == SIMS for r in rows)
        assert all(len(r["policy_index"]) == len(r["policy_visits"]) for r in rows)
        assert {r["weights_version"] for r in rows} == {1}


def test_games_follow_the_rules_and_rows_decode_like_the_live_board(run_dir):
    work(run_dir, max_files=1)
    table, info = read(files(run_dir)[0])
    rows = table.to_pylist()
    for g, game in enumerate(info["games_info"]):
        board = chess.Board()
        mine = [r for r in rows if r["game"] == g]
        assert [r["ply"] for r in mine] == list(range(game["plies"]))
        for row, uci in zip(mine, game["moves"].split()):
            assert row["fen"] == board.fen()
            planes, move_index, mask, z = encode_row(row["fen"], uci, row["z"], row["repetition_count"])
            assert np.array_equal(planes.numpy(), board_to_planes(board))     # what the search saw
            assert mask.numpy()[row["policy_index"]].all() and mask.sum() == len(row["policy_index"])
            board.push(chess.Move.from_uci(uci))
        over = board.outcome(claim_draw=True)
        if over is None:
            assert game["termination"] == "move_cap" and board.ply() == CAP and game["result"] == "1/2-1/2"
        else:
            assert game["result"] == over.result()


def test_z_is_from_the_side_to_move():
    game = {"result": "0-1", "positions": [
        (ply, chess.STARTING_FEN, 0, np.array([1]), np.array([1]), 0.0, 1) for ply in range(3)]}
    assert to_table([game]).column("z").to_pylist() == [-1, 1, -1]


def test_reloads_newer_weights_between_files(run_dir):
    def bump(path, info):
        if info["file_sequence"] == 0:
            publish(run_dir, 2, seed=1)

    work(run_dir, max_files=4, on_file=bump)
    infos = [read(p)[1] for p in files(run_dir)]
    assert infos[0]["weights_version_max"] == 1
    assert infos[-1]["weights_version_max"] == 2
    mins = [i["weights_version_min"] for i in infos]
    assert mins == sorted(mins)                     # versions never go backwards


def test_done_marker_stops_the_worker(run_dir):
    (run_dir / "DONE").touch()
    summary = work(run_dir)
    assert summary["stopped"] == "run done" and summary["files"] == 1


def test_waits_for_weights_then_gives_up(tmp_path):
    with pytest.raises(TimeoutError):
        work(tmp_path, weights_timeout=0.2)


def test_simulations_must_be_set(run_dir):
    cfg = config()
    cfg["mcts"]["simulations"] = None
    with pytest.raises(ValueError, match="simulations"):
        run_worker(cfg, run_dir, device="cpu", quiet=True)


def test_different_seeds_play_different_games(run_dir, tmp_path):
    work(run_dir, max_files=1, seed=1)
    other = tmp_path / "other"
    publish(other, 1)
    work(other, max_files=1, seed=2)
    moves = lambda d: [g["moves"] for g in read(files(d)[0])[1]["games_info"]]
    assert moves(run_dir) != moves(other)
