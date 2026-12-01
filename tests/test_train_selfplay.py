"""Tests for training/train_selfplay.py: synthetic game files and a tiny network on the CPU.

Each synthetic file holds 4 random games of 20 plies (80 positions) and reports 10
evaluations per position (800). With 1 sample per position and batches of 32, a file
allows 2 batches (192 evaluations), so a file adds about 1,000 to n_eval; B = 7,680.
"""

import json
import random
import shutil

import chess
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from chesszero.budget import DONE, SELFPLAY
from chesszero.config import load_config
from chesszero.encoding import board_to_planes, legal_moves_and_indices
from chesszero.storage import atomic_write_parquet, load_weights, read_jsonl
from test_dataset import game_to_rows, random_game, write_shards
from training.learner_common import target_name
from training.selfplay_worker import FORMAT_VERSION, repetition_count, run_worker, to_table
from training.train_selfplay import ReplayWindow, read_game_file, train
from training.train_supervised import train as train_supervised

B, EVERY, BATCH, PLIES, GAMES, EVALS_PER_POSITION = 7680, 960, 32, 20, 4, 10


@pytest.fixture(scope="module")
def rows_dir(tmp_path_factory):
    rng = random.Random(0)
    rows = []
    for g in range(30):
        rows += game_to_rows(f"g{g}", random_game(rng), rng.choice(["1-0", "0-1", "1/2-1/2"]))
    root = tmp_path_factory.mktemp("rows")
    write_shards(root / "train", rows[: len(rows) * 2 // 3], 3)
    write_shards(root / "val", rows[len(rows) * 2 // 3:], 2)
    return root


def config(condition: int, ratio=1.0, window=100_000) -> dict:
    cfg = load_config()
    cfg["condition"] = condition
    cfg["network"].update(residual_blocks=2, filters=8)
    cfg["budget"].update(network_evaluations=B, checkpoint_every=EVERY, train_samples_per_position=ratio)
    cfg["training"].update(batch_size=BATCH, loader_workers=0, shuffle_buffer=200, val_positions=64,
                           log_every=5, lr_update_every=3, bf16=False)
    cfg["selfplay"].update(window_positions=window, publish_every_steps=4, inbox_poll_seconds=0.01,
                           drain_seconds=0, weights_poll_seconds=0.01)
    cfg["mcts"]["simulations"] = 4
    return cfg


def make_file(run_dir, seq: int, condition: int, seed: int | None = None, version: int = 1) -> dict:
    """A game file in the worker's format: random legal moves, random visit counts."""
    rng = random.Random(seq if seed is None else seed)
    games = []
    for _ in range(GAMES):
        board, positions, moves = chess.Board(), [], []
        while len(positions) < PLIES and not board.is_game_over():
            _, idx = legal_moves_and_indices(board)
            visits = np.array([rng.randint(0, 5) for _ in idx]) + np.eye(len(idx), dtype=int)[0]
            positions.append((board.ply(), board.fen(), repetition_count(board), np.asarray(idx), visits, 0.0, version))
            move = rng.choice(list(board.legal_moves))
            moves.append(move.uci())
            board.push(move)
        games.append({"result": rng.choice(["1-0", "0-1", "1/2-1/2"]), "positions": positions,
                      "plies": len(positions), "evals": EVALS_PER_POSITION * len(positions)})
    plies = sum(g["plies"] for g in games)
    info = {"format_version": FORMAT_VERSION, "condition": condition, "host": "test", "pid": 1, "seed": seq,
            "file_sequence": seq, "evals": EVALS_PER_POSITION * plies, "games": GAMES, "plies": plies,
            "weights_version_min": version, "weights_version_max": version, "start_time": 0.0, "end_time": 0.0,
            "games_info": []}
    table = to_table(games).replace_schema_metadata({b"selfplay": json.dumps(info).encode()})
    atomic_write_parquet(table, run_dir / "inbox" / f"test-1-x-{seq:05d}.parquet")
    return info


def run(cfg, run_dir, rows_dir, **kw):
    kw.setdefault("idle_timeout", 0.3)
    return train(cfg, run_dir, rows_dir, device="cpu", tower="stand_in", quiet=True, **kw)


def ingest_log(run_dir):
    return read_jsonl(run_dir / "logs" / "ingest.jsonl")


def targets(run_dir):
    return [r["checkpoint_target"] for r in read_jsonl(run_dir / "logs" / "checkpoints.jsonl")
            if r["kind"] in ("start", "branch", "checkpoint")]


# --- a whole run --------------------------------------------------------------------------

def test_condition_zero_runs_to_B_then_writes_done(rows_dir, tmp_path):
    files = [make_file(tmp_path, k, 0) for k in range(12)]
    summary = run(config(0), tmp_path, rows_dir)
    assert summary["phase"] == DONE and (tmp_path / "DONE").exists()
    assert targets(tmp_path) == list(range(0, B + 1, EVERY))
    log = ingest_log(tmp_path)
    counted = [l for l in log if l["counted"]]
    assert summary["mcts_evals"] == sum(l["evals"] for l in counted)
    assert summary["discarded_games"] == GAMES * (len(files) - len(counted)) > 0   # files left after B
    assert summary["selfplay_samples"] <= summary["plies"] * 1.0
    final = torch.load(tmp_path / "checkpoints" / "latest.pt", weights_only=False)
    assert final["ingested"] == [l["file"] for l in counted]
    assert final["budget"]["discarded_games"] == summary["discarded_games"]


def test_ratio_caps_training_and_learner_waits_for_data(rows_dir, tmp_path):
    for k in range(3):
        make_file(tmp_path, k, 0)
    summary = run(config(0, ratio=0.5), tmp_path, rows_dir)
    assert summary["stopped"] == "idle" and summary["phase"] == SELFPLAY
    allowed = 0.5 * summary["plies"]
    assert allowed - BATCH < summary["selfplay_samples"] <= allowed


def test_weights_published_while_training(rows_dir, tmp_path):
    for k in range(3):
        make_file(tmp_path, k, 0)
    run(config(0), tmp_path, rows_dir)
    _, meta = load_weights(tmp_path / "weights" / "latest.pt")
    assert meta["version"] > 2          # the start checkpoint, then publishes every 4 steps


def test_file_for_another_condition_is_discarded(rows_dir, tmp_path):
    make_file(tmp_path, 0, 0)
    make_file(tmp_path, 1, 50)
    summary = run(config(0), tmp_path, rows_dir)
    assert [l["counted"] for l in ingest_log(tmp_path)] == [True, False]
    assert summary["games"] == GAMES and summary["discarded_games"] == GAMES


# --- starting points ------------------------------------------------------------------------

def test_branch_from_the_trunk(rows_dir, tmp_path):
    trunk = tmp_path / "trunk"
    train_supervised(config(100), trunk, rows_dir, device="cpu", tower="stand_in", quiet=True, max_steps=30)
    branch = tmp_path / "c25"
    make_file(branch, 0, 25)
    summary = run(config(25), branch, rows_dir, branch_from=trunk)
    first = read_jsonl(branch / "logs" / "checkpoints.jsonl")[0]
    assert first["kind"] == "branch" and first["checkpoint_target"] == B // 4
    assert first["branched_at"] >= B // 4 and first["supervised_samples"] * 3 == first["branched_at"]
    start, _ = load_weights(branch / "weights" / target_name(B // 4))
    trunk_w, _ = load_weights(trunk / "weights" / target_name(B // 4))
    assert all(torch.equal(v, trunk_w.state_dict()[k]) for k, v in start.state_dict().items())
    assert summary["games"] == GAMES


def test_branch_waits_for_the_trunk(rows_dir, tmp_path):
    import threading
    cfg = config(25)
    cfg["selfplay"]["branch_poll_seconds"] = 0.05
    trunk, branch = tmp_path / "trunk", tmp_path / "c25"
    make_file(branch, 0, 25)
    result = {}
    t = threading.Thread(target=lambda: result.update(run(cfg, branch, rows_dir, branch_from=trunk)))
    t.start()
    train_supervised(config(100), trunk, rows_dir, device="cpu", tower="stand_in", quiet=True, max_steps=30)
    t.join(timeout=120)
    assert result["games"] == GAMES and result["n_eval"] > B // 4


def test_resume_after_the_supervised_phase(rows_dir, tmp_path):
    train_supervised(config(25), tmp_path, rows_dir, device="cpu", tower="stand_in", quiet=True)
    make_file(tmp_path, 0, 25)
    summary = run(config(25), tmp_path, rows_dir)
    assert summary["games"] == GAMES and summary["n_eval"] > B // 4


def test_refuses_to_start_during_the_supervised_phase(rows_dir, tmp_path):
    train_supervised(config(50), tmp_path, rows_dir, device="cpu", tower="stand_in", quiet=True, max_steps=2)
    with pytest.raises(ValueError, match="supervised phase"):
        run(config(50), tmp_path, rows_dir)


def test_needs_a_starting_point(rows_dir, tmp_path):
    with pytest.raises(ValueError, match="no checkpoint"):
        run(config(25), tmp_path, rows_dir)


def test_ratio_must_be_set(rows_dir, tmp_path):
    with pytest.raises(ValueError, match="train_samples_per_position"):
        run(config(0, ratio=None), tmp_path, rows_dir)


# --- exactly-once ingest ---------------------------------------------------------------------

def test_crash_and_resume_count_each_file_once(rows_dir, tmp_path):
    for k in range(2):
        make_file(tmp_path, k, 0)
    run(config(0), tmp_path, rows_dir)
    saved = tmp_path / "saved.pt"
    shutil.copy(tmp_path / "checkpoints" / "latest.pt", saved)
    for k in range(2, 4):
        make_file(tmp_path, k, 0)
    run(config(0), tmp_path, rows_dir)
    shutil.copy(saved, tmp_path / "checkpoints" / "latest.pt")     # crash: back to the older state
    for k in range(4, 5):
        make_file(tmp_path, k, 0)
    summary = run(config(0), tmp_path, rows_dir)
    final = torch.load(tmp_path / "checkpoints" / "latest.pt", weights_only=False)
    assert len(final["ingested"]) == len(set(final["ingested"])) == 5
    assert summary["mcts_evals"] == 5 * GAMES * PLIES * EVALS_PER_POSITION


# --- replay window ----------------------------------------------------------------------------

def test_window_decodes_positions_exactly(tmp_path):
    make_file(tmp_path, 0, 0)
    table, _ = read_game_file(next((tmp_path / "inbox").glob("*.parquet")))
    window = ReplayWindow(10_000)
    window.add(table)
    rows = table.to_pylist()
    chunk = window.chunks[0]
    rng = np.random.default_rng(0)
    planes, target, mask, z = window.sample(200, rng)
    # map each sampled row back by re-drawing the same indices
    picks = np.random.default_rng(0).integers(0, window.size, 200)
    for r, i in enumerate(picks):
        row = rows[i]
        board = chess.Board(row["fen"])
        assert np.array_equal(planes[r], board_to_planes(board, repetition_count=row["repetition_count"]))
        assert set(np.flatnonzero(mask[r])) == set(row["policy_index"])
        visits = np.array(row["policy_visits"], dtype=np.float32)
        assert np.allclose(target[r, row["policy_index"]], visits / visits.sum())
        assert target[r].sum() == pytest.approx(1.0) and z[r] == row["z"]
    assert chunk["n"] == len(rows)


def test_window_drops_the_oldest_files(tmp_path):
    window = ReplayWindow(150)
    for k in range(4):
        make_file(tmp_path, k, 0)
    for path in sorted((tmp_path / "inbox").glob("*.parquet")):
        window.add(read_game_file(path)[0])
    assert 150 <= window.size < 150 + GAMES * PLIES and len(window.chunks) == 2


# --- with the real worker -----------------------------------------------------------------------

def test_learner_trains_on_real_worker_files(rows_dir, tmp_path):
    cfg = config(0)
    cfg["selfplay"].update(parallel_games=4, games_per_file=4, max_plies=12)
    run(cfg, tmp_path, rows_dir, idle_timeout=0.05)            # writes the starting weights
    worker = run_worker(cfg, tmp_path, device="cpu", seed=0, max_files=2, quiet=True)
    summary = run(cfg, tmp_path, rows_dir)
    assert summary["files_ingested"] == 2 and summary["mcts_evals"] == worker["evals"]
    assert summary["selfplay_samples"] > 0
