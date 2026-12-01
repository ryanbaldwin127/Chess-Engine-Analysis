"""Self-play learner: ingest game files, train on them, publish weights, until n_eval >= B.

Run from the repo root on a fish machine, inside tmux, one per condition, with
self-play workers (training/selfplay_worker.py) writing to the same run directory:

    python -m training.train_selfplay configs/condition_25.yaml --branch-from <runs>/condition_100

How a run gets its starting point (docs/decisions.md #31):
- **Resume:** if <run>/checkpoints/latest.pt exists (from this learner, or from
  train_supervised.py having reached the switch point p * B), continue from it.
- **Branch** (#24): with --branch-from TRUNK, start from the trunk's full checkpoint
  at this condition's switch point p * B (Budget.branch keeps the trunk's counts).
  If the trunk hasn't got there yet, wait for it, so a whole run can be launched at
  once (training/launch.py).
- **Condition 0:** start from the shared random initial weights (training.seed), as
  train_supervised.py would.

The loop (docs/distributed-system.md, section 3):
1. **Ingest on demand:** when the samples allowed by the ratio are used up, take
   the oldest unread file in inbox/: count its network evaluations, games and plies
   in the budget (#25), decode its positions once into the replay window, and log a
   line to logs/ingest.jsonl (staleness, lag, backlog). Unread files wait in the
   inbox, which acts as a bounded queue (docs/distributed-system.md, section 5), so
   n_eval never counts data the learner won't train on. The names of ingested files
   go in the checkpoint, so after a crash each file counts exactly once relative to
   the restored budget.
2. **Train** batches sampled uniformly from the window, while
   Budget.selfplay_samples_allowed() permits: at most
   budget.train_samples_per_position samples per position ingested, so the ratio
   doesn't depend on how many workers are running (#25). Policy target: the root's
   visit distribution; value target: z (CLAUDE.md, Experiment rules).
3. **Publish** weights/latest.pt every selfplay.publish_every_steps steps, and save
   checkpoints where n_eval crosses multiples of checkpoint_every, as the supervised
   learner does (#28).
4. **Wait** for data when the ratio is reached and the inbox is empty.
When n_eval reaches B: the final checkpoint, then the DONE file (workers stop), then
files that arrive within selfplay.drain_seconds are recorded as discarded.

Replay window: the most recent selfplay.window_positions positions, kept as whole
files (the oldest file is dropped once the rest still fill the window). Input
planes 0-19 are binary, so each position is stored as 160 packed bytes plus its
50-move counter; the legal-move mask is the stored policy indices (the worker
stored every legal move). Batches therefore need no chess work. After a restart the
window is rebuilt from the newest ingested files still in the inbox, without
counting them again; files must stay in the inbox until they have aged out of the
window (docs/distributed-system.md, retention).
"""

import argparse
import json
import signal
import threading
import time
from collections import deque
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq
import torch

from chesszero.budget import DONE, SELFPLAY, SUPERVISED, Budget
from chesszero.config import load_config
from chesszero.encoding import INPUT_PLANES, POLICY_SIZE, board_to_planes
from chesszero.model import policy_value_loss
from chesszero.storage import append_jsonl, atomic_write_text, is_temp
from training.learner_common import Learner, target_name

BINARY_PLANES = 20   # planes 0-19 are 0/1; plane 20 is the 50-move counter / 100 (chesszero/encoding.py)
FORMAT_VERSION = 1


def read_game_file(path: Path):
    table = pq.read_table(path)
    meta = table.schema.metadata or {}
    if b"selfplay" not in meta:
        raise ValueError(f"{path} has no self-play metadata")
    info = json.loads(meta[b"selfplay"])
    if info.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: game file format {info.get('format_version')}, expected {FORMAT_VERSION}")
    return table, info


class ReplayWindow:
    """The most recent self-play positions, decoded once into compact arrays."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.chunks = deque()   # one per file, oldest first
        self.size = 0

    @staticmethod
    def encode(table) -> dict:
        fens = table.column("fen").to_pylist()
        reps = table.column("repetition_count").to_numpy()
        m = len(fens)
        bits = np.empty((m, BINARY_PLANES * 8), dtype=np.uint8)
        halfmove = np.empty(m, dtype=np.uint8)
        for k, (fen, rep) in enumerate(zip(fens, reps)):
            board = chess.Board(fen)
            planes = board_to_planes(board, repetition_count=int(rep))
            bits[k] = np.packbits(planes[:BINARY_PLANES].astype(bool).reshape(-1))
            halfmove[k] = min(board.halfmove_clock, 255)
        index = table.column("policy_index")
        visits = table.column("policy_visits")
        offsets = index.combine_chunks().offsets.to_numpy().astype(np.int64)
        flat_index = index.combine_chunks().flatten().to_numpy().astype(np.int64)
        flat_visits = visits.combine_chunks().flatten().to_numpy().astype(np.float32)
        sums = np.add.reduceat(flat_visits, offsets[:-1])
        if np.any(sums <= 0):
            raise ValueError("a position has no visits")
        probs = flat_visits / np.repeat(sums, np.diff(offsets))
        return {"n": m, "bits": bits, "halfmove": halfmove, "z": table.column("z").to_numpy().astype(np.float32),
                "offsets": offsets, "index": flat_index, "probs": probs}

    def add(self, table) -> None:
        chunk = self.encode(table)
        self.chunks.append(chunk)
        self.size += chunk["n"]
        while len(self.chunks) > 1 and self.size - self.chunks[0]["n"] >= self.capacity:
            self.size -= self.chunks.popleft()["n"]

    def sample(self, n: int, rng: np.random.Generator):
        """A batch drawn uniformly (with replacement): planes, policy target, legal mask, z."""
        sizes = np.array([c["n"] for c in self.chunks])
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        picks = rng.integers(0, self.size, n)
        which = np.searchsorted(starts, picks, side="right") - 1
        planes = np.zeros((n, INPUT_PLANES, 8, 8), dtype=np.float32)
        target = np.zeros((n, POLICY_SIZE), dtype=np.float32)
        mask = np.zeros((n, POLICY_SIZE), dtype=bool)
        z = np.empty(n, dtype=np.float32)
        for r, (c, g) in enumerate(zip(which, picks)):
            chunk, i = self.chunks[c], g - starts[c]
            s, e = chunk["offsets"][i], chunk["offsets"][i + 1]
            target[r, chunk["index"][s:e]] = chunk["probs"][s:e]
            mask[r, chunk["index"][s:e]] = True
            planes[r, :BINARY_PLANES] = np.unpackbits(chunk["bits"][i]).reshape(BINARY_PLANES, 8, 8)
            planes[r, BINARY_PLANES] = chunk["halfmove"][i] / 100.0
            z[r] = chunk["z"][i]
        return planes, target, mask, z


def train(cfg: dict, run_dir, rows_dir=None, device="cuda", tower: str = "residual", branch_from=None,
          max_minutes: float | None = None, max_steps: int | None = None, idle_timeout: float | None = None,
          stop: threading.Event | None = None, quiet: bool = False, seed: int = 0) -> dict:
    """Run (or resume) the self-play phase. Returns a summary dict (also printed unless quiet)."""
    t_start = time.time()
    tr, sp = cfg["training"], cfg["selfplay"]
    stop = stop or threading.Event()
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    L = Learner(cfg, run_dir, device, tower, rows_dir)
    run = L.run
    run.inbox.mkdir(parents=True, exist_ok=True)
    ratio = cfg["budget"].get("train_samples_per_position")
    if ratio is None:
        raise ValueError("budget.train_samples_per_position is null; set it (the pilot chooses it, #25)")
    window = ReplayWindow(sp["window_positions"])
    rng = np.random.default_rng(seed)

    ckpt = L.resume()
    ingested: list[str] = []
    if ckpt is not None:
        ingested = list(ckpt.get("ingested", []))
        say(f"resumed from {run.latest} at n_eval {L.budget.n_eval:,}, {len(ingested)} files ingested")
        start_kind = None
    elif branch_from is not None:
        switch = cfg["condition"] * cfg["budget"]["network_evaluations"] // 100
        trunk_path = Path(branch_from) / "checkpoints" / target_name(switch)
        if not trunk_path.exists():   # launched together with the trunk: wait until it reaches p * B
            say(f"waiting for the trunk's checkpoint {trunk_path}")
            while not trunk_path.exists():
                if stop.wait(sp["branch_poll_seconds"]):
                    return {"run_dir": str(run.root), "stopped": "signal before branching"}
        trunk = torch.load(trunk_path, map_location=L.device, weights_only=False)
        if trunk["budget"]["total"] != cfg["budget"]["network_evaluations"]:
            raise ValueError(f"{trunk_path} has B = {trunk['budget']['total']}, this run "
                             f"{cfg['budget']['network_evaluations']}")
        L.load_state(trunk)
        L.budget = Budget.branch(trunk["budget"], cfg["condition"] / 100, cfg["condition"])
        say(f"branched from {trunk_path} at n_eval {L.budget.n_eval:,}")
        start_kind, start_target = "branch", switch
    elif cfg["condition"] == 0:
        L.budget = Budget.from_config(cfg)
        say(f"condition 0: starting from the initial weights (training.seed {tr['seed']})")
        start_kind, start_target = "start", 0
    else:
        raise ValueError(f"no checkpoint in {run.root}: run train_supervised.py first, or pass --branch-from")
    budget = L.budget

    if budget.train_samples_per_position is None:
        budget.train_samples_per_position = ratio
    elif budget.train_samples_per_position != ratio:
        raise ValueError(f"this run trains {budget.train_samples_per_position} samples per position; config says {ratio}")
    if budget.phase() == SUPERVISED:
        raise ValueError(f"run is still in the supervised phase (n_eval {budget.n_eval:,} < "
                         f"{budget.supervised_target:,.0f}); finish train_supervised.py first")
    if start_kind is not None:
        L.save(start_kind, start_target, L.validate(), state={"ingested": ingested})

    # Rebuild the window from the newest ingested files still on disk (not counted again).
    have = 0
    for name in reversed(ingested):
        if have >= window.capacity:
            break
        path = run.inbox / name
        if not path.exists():
            say(f"warning: ingested file {name} is gone; the window starts smaller")
            continue
        table, _ = read_game_file(path)
        window.chunks.appendleft(ReplayWindow.encode(table))
        window.size += table.num_rows
        have += table.num_rows
    seen = set(ingested)

    def pending_files() -> list[str]:
        """Files in the inbox not yet ingested or discarded, oldest name first."""
        return sorted(p.name for p in run.inbox.glob("*.parquet") if not is_temp(p) and p.name not in seen)

    def ingest(name: str, discard: bool = False) -> None:
        """Count one file in the budget and add it to the window, or record it as discarded."""
        path = run.inbox / name
        t_ingest = time.time()
        table, info = read_game_file(path)
        counted = not discard and budget.phase() == SELFPLAY and info.get("condition") == budget.condition
        if counted:
            budget.add_selfplay_games(info["evals"], info["games"], info["plies"])
            window.add(table)
            ingested.append(name)
        else:
            budget.add_discarded(info["evals"], info["games"])
        seen.add(name)
        append_jsonl(run.logs / "ingest.jsonl", {
            "file": name, "counted": counted, "host": info["host"], "pid": info["pid"],
            "evals": info["evals"], "games": info["games"], "plies": info["plies"],
            "weights_version_min": info["weights_version_min"],
            "weights_version_max": info["weights_version_max"], "learner_version": L.version,
            "staleness_max": L.version - info["weights_version_min"],
            "staleness_min": L.version - info["weights_version_max"],
            "file_end_time": info["end_time"], "ingest_time": t_ingest,
            "lag_s": t_ingest - info["end_time"], "n_eval": budget.n_eval, "window": window.size,
            "backlog": backlog, "file_condition": info.get("condition"),
        })
        if not counted and not discard:
            say(f"discarded {name} (condition {info.get('condition')}, phase {budget.phase()})")

    model, optimizer = L.model, L.optimizer
    model.train()
    stopped, steps_this_session, last_progress = None, 0, time.time()
    log = {"t": time.time(), "samples": 0, "wait": 0.0, "policy": 0.0, "value": 0.0, "steps": 0}
    next_log_step = L.step + tr["log_every"]
    last_saved_n_eval = budget.n_eval

    def maybe_checkpoint():
        """Checkpoint if n_eval crossed a target, by training or by ingesting a file's evaluations."""
        nonlocal last_saved_n_eval
        if budget.checkpoint_due():
            val = L.validate()
            L.save("checkpoint", budget.last_checkpoint_target, val, state={"ingested": ingested},
                   record={"window": window.size})
            last_saved_n_eval = budget.n_eval
            say(f"checkpoint at n_eval {budget.n_eval:,}: val policy {val['val_policy_loss']:.3f}, "
                f"value {val['val_value_mse']:.3f}, top-1 {val['val_top1']:.1%}, games {budget.games:,}")

    backlog = 0
    while budget.phase() == SELFPLAY and stopped is None:
        # Ingest only when the ratio has used up the data so far (a bounded queue, distributed-system.md
        # section 5): every file's samples are trained before the next file is counted, and unread files
        # wait in the inbox instead of inflating n_eval with data that would never be trained on.
        pending = pending_files()
        new_files = 0
        while pending and budget.phase() == SELFPLAY and budget.selfplay_samples_allowed() < tr["batch_size"]:
            backlog = len(pending) - 1
            ingest(pending.pop(0))
            new_files += 1
            maybe_checkpoint()
        backlog = len(pending)
        trained = 0
        while (budget.phase() == SELFPLAY and window.size > 0 and trained < sp["publish_every_steps"]
               and budget.selfplay_samples_allowed() >= tr["batch_size"]):
            L.update_learning_rate()
            planes, target, mask, z = (torch.from_numpy(a).to(L.device) for a in window.sample(tr["batch_size"], rng))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=L.bf16):
                logits, value = model(planes)
            loss, lp, lv = policy_value_loss(logits, value, target, z, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            L.step += 1
            trained += 1
            steps_this_session += 1
            budget.add_training_samples(tr["batch_size"])
            log["samples"] += tr["batch_size"]
            log["policy"] += lp.detach()
            log["value"] += lv.detach()
            log["steps"] += 1
            if L.step >= next_log_step:
                next_log_step = L.step + tr["log_every"]
                elapsed = time.time() - log["t"]
                line = {"step": L.step, "n_eval": budget.n_eval, "fraction": budget.fraction(), "lr": L.lr,
                        "policy_loss": float(log["policy"]) / log["steps"],
                        "value_loss": float(log["value"]) / log["steps"],
                        "samples_per_s": log["samples"] / elapsed, "wait_fraction": log["wait"] / elapsed,
                        "window": window.size, "mcts_evals": budget.mcts_evals, "games": budget.games,
                        "train_to_data_ratio": budget.train_to_data_ratio(), "backlog": backlog, "time": time.time()}
                append_jsonl(run.logs / "train.jsonl", line)
                say(f"step {L.step:>8,}  n_eval {budget.n_eval:>15,} ({budget.fraction():6.2%})  "
                    f"policy {line['policy_loss']:.3f}  value {line['value_loss']:.3f}  games {budget.games:,}  "
                    f"window {window.size:,}  waiting {line['wait_fraction']:.0%}")
                log = {"t": time.time(), "samples": 0, "wait": 0.0, "policy": 0.0, "value": 0.0, "steps": 0}
            maybe_checkpoint()
            if max_steps is not None and steps_this_session >= max_steps:
                break
        if trained and budget.phase() == SELFPLAY:
            L.publish()
        if trained or new_files:
            last_progress = time.time()
        else:
            if idle_timeout is not None and time.time() - last_progress > idle_timeout:
                stopped = "idle"
                break
            t0 = time.time()
            stop.wait(sp["inbox_poll_seconds"])
            log["wait"] += time.time() - t0
        if stop.is_set():
            stopped = "signal"
        elif max_minutes is not None and time.time() - t_start > max_minutes * 60:
            stopped = "time limit"
        elif max_steps is not None and steps_this_session >= max_steps:
            stopped = "step limit"

    if budget.phase() == DONE:
        if not run.done.exists():
            atomic_write_text(run.done, json.dumps(budget.record()) + "\n")
            say(f"budget spent at n_eval {budget.n_eval:,}: wrote {run.done}; waiting "
                f"{sp['drain_seconds']} s for late files")
            stop.wait(sp["drain_seconds"])
        for name in pending_files():
            ingest(name, discard=True)
    if last_saved_n_eval != budget.n_eval or budget.discarded_games:
        L.save("stop" if stopped else "end", None, state={"ingested": ingested})
    summary = {"run_dir": str(run.root), "condition": budget.condition, "phase": budget.phase(),
               "n_eval": budget.n_eval, "mcts_evals": budget.mcts_evals, "selfplay_samples": budget.selfplay_samples,
               "games": budget.games, "plies": budget.plies, "discarded_games": budget.discarded_games,
               "files_ingested": len(ingested), "steps": L.step, "version": L.version, "stopped": stopped,
               "minutes": (time.time() - t_start) / 60}
    say(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", help="condition config, e.g. configs/condition_25.yaml")
    p.add_argument("--run-dir")
    p.add_argument("--branch-from", help="trunk run directory (condition 100) to branch from at p * B (#24)")
    p.add_argument("--rows", help="rows directory with val/ for validation (default: paths.rows)")
    p.add_argument("--budget", type=float, help="override budget.network_evaluations")
    p.add_argument("--checkpoint-every", type=float, help="override budget.checkpoint_every")
    p.add_argument("--ratio", type=float, help="override budget.train_samples_per_position")
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--idle-timeout", type=float, help="stop after this many seconds without new data")
    p.add_argument("--tower", default="residual", choices=["residual", "stand_in"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    for key, value in (("network_evaluations", args.budget), ("checkpoint_every", args.checkpoint_every)):
        if value is not None:
            cfg["budget"][key] = int(value)
    if args.ratio is not None:
        cfg["budget"]["train_samples_per_position"] = args.ratio
    run_dir = args.run_dir or Path(cfg["paths"]["runs"]) / f"condition_{cfg['condition']}"

    torch.set_num_threads(2)  # the GPU does the work; don't spread CPU threads over a shared machine
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    train(cfg, run_dir, args.rows, args.device, args.tower, args.branch_from, args.max_minutes, args.max_steps,
          args.idle_timeout, stop)


if __name__ == "__main__":
    main()
