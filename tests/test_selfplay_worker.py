"""Tests for training/selfplay_worker.py: tiny network on the CPU, short games."""

import json
import threading
import time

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
    assert summary["stopped"] == "run done" and summary["files"] <= 1   # no full file after DONE
    assert all(read(p)[1]["flush"] == "run done" for p in files(run_dir))


def later(seconds, action):
    timer = threading.Timer(seconds, action)
    timer.start()
    return timer


def test_done_mid_file_stops_within_seconds_and_keeps_finished_games(run_dir):
    cfg = config()
    cfg["selfplay"]["games_per_file"] = 10_000            # a file would never fill
    later(2.0, lambda: (run_dir / "DONE").touch())
    t0 = time.time()
    summary = run_worker(cfg, run_dir, device="cpu", seed=0, quiet=True)
    assert summary["stopped"] == "run done" and time.time() - t0 < 30
    [path] = files(run_dir)
    table, info = read(path)
    assert info["flush"] == "run done" and 0 < info["games"] < 10_000
    assert info["plies"] == table.num_rows == sum(g["plies"] for g in info["games_info"])
    assert set(table.column("game").to_pylist()) == set(range(info["games"]))   # only complete games


def test_signal_writes_finished_games_as_a_short_file(run_dir):
    cfg = config()
    cfg["selfplay"]["games_per_file"] = 10_000
    stop = threading.Event()
    later(2.0, stop.set)
    summary = run_worker(cfg, run_dir, device="cpu", seed=0, quiet=True, stop=stop)
    assert summary["stopped"] == "signal"
    infos = [read(p)[1] for p in files(run_dir)]
    assert [i["flush"] for i in infos] == ["signal"] and infos[0]["games"] == summary["games"] > 0


def test_full_files_are_not_flagged(run_dir):
    work(run_dir, max_files=1)
    assert read(files(run_dir)[0])[1]["flush"] is None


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


def test_waiting_worker_plays_for_the_fallback_then_switches(tmp_path):
    own, fallback = tmp_path / "c25", tmp_path / "c0"
    publish(fallback, 7)                       # condition 0 is running; condition 25 has no weights yet
    cfg = config()
    cfg["condition"] = 25

    def own_weights_appear(path, info):
        if info["file_sequence"] == 0:
            publish(own, 1)

    summary = run_worker(cfg, own, device="cpu", seed=0, max_files=3, quiet=True, on_file=own_weights_appear,
                         fallback_run_dir=fallback, fallback_condition=0)
    assert summary["fallback_files"] == 1 and summary["files"] == 3
    fb = [read(p)[1] for p in files(fallback)]
    mine = [read(p)[1] for p in files(own)]
    assert [i["condition"] for i in fb] == [0] and fb[0]["weights_version_max"] == 7
    assert len(mine) == 2 and all(i["condition"] == 25 and i["weights_version_min"] == 1 for i in mine)


def test_fallback_ignored_when_own_weights_exist_or_fallback_is_done(tmp_path):
    own, fallback = tmp_path / "c25", tmp_path / "c0"
    publish(own, 1)
    publish(fallback, 7)
    cfg = config()
    cfg["condition"] = 25
    run_worker(cfg, own, device="cpu", seed=0, max_files=1, quiet=True, fallback_run_dir=fallback)
    assert len(files(own)) == 1 and not files(fallback)

    other = tmp_path / "c50"
    (fallback / "DONE").touch()
    cfg["condition"] = 50
    with pytest.raises(TimeoutError):          # nothing to play for: waits for its own weights
        run_worker(cfg, other, device="cpu", seed=0, max_files=1, quiet=True, weights_timeout=0.2,
                   fallback_run_dir=fallback)


def test_fallback_done_mid_file_switches_without_finishing_the_file(tmp_path):
    own, fallback = tmp_path / "c75", tmp_path / "c0"
    publish(fallback, 7)
    cfg = config()
    cfg["condition"] = 75
    cfg["selfplay"]["games_per_file"] = 10_000
    stop = threading.Event()
    later(2.0, lambda: ((fallback / "DONE").touch(), publish(own, 1)))
    later(5.0, stop.set)
    summary = run_worker(cfg, own, device="cpu", seed=0, quiet=True, stop=stop,
                         fallback_run_dir=fallback, fallback_condition=0)
    fb = [read(p)[1] for p in files(fallback)]
    mine = [read(p)[1] for p in files(own)]
    assert [(i["condition"], i["flush"]) for i in fb] == [(0, "fallback done")]
    assert summary["fallback_files"] == 1
    assert all(i["condition"] == 75 and i["flush"] == "signal" and i["weights_version_min"] == 1 for i in mine)
