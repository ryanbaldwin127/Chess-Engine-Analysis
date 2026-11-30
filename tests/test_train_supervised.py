"""Tests for training/train_supervised.py, chesszero/schedule.py and chesszero/storage.py.

Tiny network on the CPU, fake shards of random games (from test_dataset.py). One step
trains 32 samples = 96 evaluations; checkpoints every 960 (10 steps); B = 7,680.
"""

import random

import pytest
import torch

from chesszero.budget import DONE, SELFPLAY, Budget
from chesszero.config import load_config
from chesszero.schedule import learning_rate
from chesszero.storage import atomic_torch_save, is_temp, load_weights, read_jsonl
from test_dataset import game_to_rows, random_game, write_shards
from training.train_supervised import target_name, train

B, EVERY, PER_STEP = 7680, 960, 96


@pytest.fixture(scope="module")
def rows_dir(tmp_path_factory):
    rng = random.Random(0)
    rows = []
    for g in range(70):
        rows += game_to_rows(f"g{g}", random_game(rng), rng.choice(["1-0", "0-1", "1/2-1/2"]))
    root = tmp_path_factory.mktemp("rows")
    write_shards(root / "train", rows[:6000], 6)
    write_shards(root / "val", rows[6000:], 2)
    return root


def config(condition: int, total: int = B) -> dict:
    cfg = load_config()
    cfg["condition"] = condition
    cfg["network"].update(residual_blocks=2, filters=8)
    cfg["budget"].update(network_evaluations=total, checkpoint_every=EVERY)
    cfg["training"].update(batch_size=32, loader_workers=0, shuffle_buffer=500, val_positions=256,
                           log_every=5, lr_update_every=3, bf16=False)
    return cfg


def run(cfg, run_dir, rows_dir, **kw):
    return train(cfg, run_dir, rows_dir, device="cpu", tower="stand_in", quiet=True, **kw)


@pytest.fixture(scope="module")
def trunk(tmp_path_factory, rows_dir):
    run_dir = tmp_path_factory.mktemp("trunk")
    summary = run(config(100), run_dir, rows_dir)
    return run_dir, summary


def targets(run_dir):
    return [r["checkpoint_target"] for r in read_jsonl(run_dir / "logs" / "checkpoints.jsonl")
            if r["kind"] in ("start", "checkpoint")]


# --- the trunk (condition 100) -----------------------------------------------------

def test_trunk_spends_the_whole_budget(trunk):
    run_dir, summary = trunk
    assert summary["phase"] == DONE
    assert B <= summary["n_eval"] < B + PER_STEP
    assert summary["supervised_samples"] * 3 == summary["n_eval"]


def test_checkpoints_at_the_same_n_eval_values(trunk):
    run_dir, _ = trunk
    assert targets(run_dir) == list(range(0, B + 1, EVERY))
    for t in targets(run_dir):
        assert (run_dir / "weights" / target_name(t)).exists()
    records = read_jsonl(run_dir / "logs" / "checkpoints.jsonl")
    for r in records:
        assert r["checkpoint_target"] <= r["n_eval"] < r["checkpoint_target"] + PER_STEP
        assert 0 < r["val_policy_loss"] < 20 and 0 <= r["val_top1"] <= 1
    assert [r["version"] for r in records] == list(range(1, len(records) + 1))


def test_full_state_only_at_switch_points(trunk):
    run_dir, _ = trunk
    full = sorted(p.name for p in (run_dir / "checkpoints").glob("n_eval_*.pt"))
    assert full == [target_name(t) for t in (0, B // 4, B // 2, 3 * B // 4, B)]
    assert (run_dir / "checkpoints" / "latest.pt").exists()
    assert not [p for p in run_dir.rglob("*") if is_temp(p)]


def test_learning_rate_follows_the_budget(trunk):
    run_dir, _ = trunk
    cfg = config(100)["training"]
    for line in read_jsonl(run_dir / "logs" / "train.jsonl"):
        # set at most lr_update_every steps (= 3 * 96 evaluations) before this line
        lo = learning_rate(line["fraction"], cfg["lr"], cfg["warmup_fraction"], cfg["final_lr_fraction"])
        hi = learning_rate(line["fraction"] - 3 * PER_STEP / B, cfg["lr"], cfg["warmup_fraction"],
                           cfg["final_lr_fraction"])
        assert min(lo, hi) - 1e-12 <= line["lr"] <= max(lo, hi) + 1e-12


def test_weights_file_rebuilds_the_network(trunk):
    run_dir, _ = trunk
    model, meta = load_weights(run_dir / "weights" / target_name(B))
    full = torch.load(run_dir / "checkpoints" / target_name(B), weights_only=False)
    assert meta["network"] == full["network"] and meta["version"] == full["version"]
    for k, v in model.state_dict().items():
        assert torch.equal(v, full["model"][k])
    assert "optimizer" not in torch.load(run_dir / "weights" / "latest.pt", weights_only=True)


# --- other conditions ----------------------------------------------------------------

def test_condition_stops_at_its_switch_point_and_matches_the_trunk(trunk, rows_dir, tmp_path):
    """#24: a 25% run is the trunk up to 0.25 B (same seed, data order and schedule)."""
    summary = run(config(25), tmp_path, rows_dir)
    assert summary["phase"] == SELFPLAY
    assert B // 4 <= summary["n_eval"] < B // 4 + PER_STEP
    assert targets(tmp_path) == list(range(0, B // 4 + 1, EVERY))
    mine, _ = load_weights(tmp_path / "weights" / target_name(B // 4))
    theirs, _ = load_weights(trunk[0] / "weights" / target_name(B // 4))
    for k, v in mine.state_dict().items():
        assert torch.equal(v, theirs.state_dict()[k]), k


def test_trunk_checkpoint_branches(trunk):
    state = torch.load(trunk[0] / "checkpoints" / target_name(B // 2), weights_only=False)["budget"]
    branch = Budget.branch(state, 0.5, 50)
    assert branch.phase() == SELFPLAY and branch.branched_at == state["supervised_samples"] * 3


def test_condition_zero_only_writes_the_starting_weights(rows_dir, tmp_path):
    summary = run(config(0), tmp_path, rows_dir)
    assert summary["steps"] == 0 and summary["n_eval"] == 0
    assert targets(tmp_path) == [0]
    assert (tmp_path / "checkpoints" / target_name(0)).exists()   # condition 0's self-play starts here


def test_starting_weights_are_the_same_in_every_condition(trunk, rows_dir, tmp_path):
    run(config(0), tmp_path, rows_dir)
    a, _ = load_weights(tmp_path / "weights" / target_name(0))
    b, _ = load_weights(trunk[0] / "weights" / target_name(0))
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())


# --- stopping and resuming --------------------------------------------------------------

def test_stop_and_resume(rows_dir, tmp_path):
    cfg = config(50)
    first = run(cfg, tmp_path, rows_dir, max_steps=15)
    assert first["stopped"] == "step limit" and first["steps"] == 15
    second = run(cfg, tmp_path, rows_dir)
    assert second["phase"] == SELFPLAY and B // 2 <= second["n_eval"] < B // 2 + PER_STEP
    assert second["epoch"] > first["epoch"]                       # a new pass after resuming (#23)
    assert targets(tmp_path) == list(range(0, B // 2 + 1, EVERY))  # none missed, none repeated
    kinds = [r["kind"] for r in read_jsonl(tmp_path / "logs" / "checkpoints.jsonl")]
    assert kinds.count("stop") == 1


def test_resume_refuses_a_different_run(rows_dir, tmp_path):
    run(config(50), tmp_path, rows_dir, max_steps=3)
    with pytest.raises(ValueError, match="different run"):
        run(config(50, total=2 * B), tmp_path, rows_dir)


def test_finished_run_does_nothing_when_rerun(trunk, rows_dir, tmp_path):
    import shutil
    shutil.copytree(trunk[0], tmp_path / "copy")
    again = run(config(100), tmp_path / "copy", rows_dir)
    assert again["n_eval"] == trunk[1]["n_eval"] and again["phase"] == DONE


# --- schedule and storage ------------------------------------------------------------------

def test_learning_rate_schedule():
    assert learning_rate(0, 1.0, 0.1, 0.05) == 0
    assert learning_rate(0.05, 1.0, 0.1, 0.05) == pytest.approx(0.5)
    assert learning_rate(0.1, 1.0, 0.1, 0.05) == pytest.approx(1.0)
    assert learning_rate(1.0, 1.0, 0.1, 0.05) == pytest.approx(0.05)
    assert learning_rate(2.0, 1.0, 0.1, 0.05) == pytest.approx(0.05)
    lrs = [learning_rate(f / 100, 1.0, 0.1, 0.05) for f in range(10, 101)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))           # decays monotonically after warm-up


def test_atomic_save_replaces_in_one_step(tmp_path):
    path = tmp_path / "x.pt"
    atomic_torch_save({"a": 1}, path)
    atomic_torch_save({"a": 2}, path)
    assert torch.load(path)["a"] == 2
    assert [p.name for p in tmp_path.iterdir()] == ["x.pt"]


def test_weights_load_retries_a_stale_nfs_handle(tmp_path, monkeypatch):
    import errno
    from pathlib import Path

    from chesszero.model import ChessNet
    from chesszero.storage import save_weights
    net = {"residual_blocks": 1, "filters": 8, "tower": "stand_in"}
    save_weights(ChessNet(1, 8, tower="stand_in"), net, 3, 0, tmp_path / "w.pt")
    real, calls = Path.read_bytes, {"n": 0}

    def flaky(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError(errno.ESTALE, "Stale file handle")
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    _, meta = load_weights(tmp_path / "w.pt")
    assert meta["version"] == 3 and calls["n"] == 2

    def always(self):
        raise OSError(errno.ESTALE, "Stale file handle")

    monkeypatch.setattr(Path, "read_bytes", always)
    monkeypatch.setattr("chesszero.storage.time.sleep", lambda s: None)
    with pytest.raises(OSError):
        load_weights(tmp_path / "w.pt")

