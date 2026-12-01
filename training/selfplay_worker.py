"""Self-play worker: play games with the latest weights and write them to the run's inbox.

Run from the repo root on a fish machine, inside tmux, several per GPU (the search
is limited by the CPU, docs/decisions.md #26):

    CUDA_VISIBLE_DEVICES=0 python -m training.selfplay_worker configs/condition_25.yaml

Options: --run-dir (default <paths.runs>/condition_<p>), --simulations (while
mcts.simulations is null), --max-files / --max-minutes (stop early), --seed.

Workers are stateless (docs/distributed-system.md). A worker:
- waits for <run>/weights/latest.pt, then loads it; loading errors are raised, never
  swallowed (CLAUDE.md, File hand-off rules);
- plays `selfplay.parallel_games` games from the standard opening position (#4) in
  lockstep with BatchedMCTS: Dirichlet noise at the root, moves sampled from the
  visit counts for the first `mcts.temperature_plies` plies, then the most visited;
- starts a new game in a slot as soon as its game ends, so the network batch stays
  full; games end as in chesszero/game.py (checkmate, stalemate, claimable draws,
  insufficient material), and the move cap `selfplay.max_plies` scores as a draw;
- writes a file every `selfplay.games_per_file` finished games, under a temporary
  name then renamed into <run>/inbox/, and reloads the weights if a newer version
  has been published (#30);
- stops when <run>/DONE exists (written by the learner when the budget is spent; checked
  every `selfplay.weights_poll_seconds`, not only between files), on SIGINT/SIGTERM, or
  at --max-files / --max-minutes. Games already finished are written as a last, short
  file (metadata "flush" says why; the learner records it as discarded if it comes
  after DONE, and it stays on disk for evaluation); games in flight are dropped, they
  were never counted (#25).

Game file: Parquet, one row per position (what the learner trains on):

    column           type         meaning
    game             int32        game number within the file
    ply              int16        0 for the starting position
    fen              string       the position before the move
    repetition_count int8         earlier occurrences, as board_to_planes computes it for a live board
    z                int8         game result from the side to move's view (+1 win, 0 draw, -1 loss)
    policy_index     list<int16>  legal moves' policy indices (chesszero/encoding.py)
    policy_visits    list<uint16> root visit counts, same order; the policy target is visits / sum
    root_value       float32      search value for the side to move (analysis only, never a target)
    weights_version  int32        weights version that searched this position

The file's metadata (schema metadata key b"selfplay", JSON) carries what #25 asks for:
host, pid, seed, the weights versions used, network evaluations used by the file's
games, games, plies (positions), start and end times, the search settings, and per
game: result, termination, plies, evaluations and moves (UCI, for PGN export), and
"flush": null for a full file, else why it was written short ("run done", "signal",
"time limit", "fallback done").

Evaluations are attributed to each game exactly (BatchedMCTS.last_evals), so a
file's count covers its own games and nothing in flight.
"""

import argparse
import json
import os
import signal
import socket
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import chess
import numpy as np
import pyarrow as pa
import torch

from chesszero.config import load_config
from chesszero.mcts import BatchedMCTS, NetworkEvaluator, SearchSettings
from chesszero.storage import atomic_write_parquet, load_weights

FORMAT_VERSION = 1
SCHEMA = pa.schema([
    ("game", pa.int32()), ("ply", pa.int16()), ("fen", pa.string()), ("repetition_count", pa.int8()),
    ("z", pa.int8()), ("policy_index", pa.list_(pa.int16())), ("policy_visits", pa.list_(pa.uint16())),
    ("root_value", pa.float32()), ("weights_version", pa.int32()),
])
Z_FOR_WHITE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def repetition_count(board: chess.Board) -> int:
    """As chesszero.encoding.board_to_planes computes it for a live board."""
    return 2 if board.is_repetition(3) else 1 if board.is_repetition(2) else 0


def game_outcome(board: chess.Board, max_plies: int) -> tuple[str, str] | None:
    """(result, termination) if the game is over, as in chesszero/game.py, else None."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        return outcome.result(), outcome.termination.name.lower()
    if board.ply() >= max_plies:
        return "1/2-1/2", "move_cap"
    return None


class Slot:
    """One game in progress."""

    def __init__(self):
        self.board = chess.Board()
        self.positions = []   # (ply, fen, repetition_count, indices, visits, root_value, version)
        self.moves = []
        self.evals = 0


def wait_for_weights(path: Path, poll: float, stop: threading.Event, timeout: float | None, say):
    """Block until the weights file exists, then load it (errors propagate)."""
    t0, told = time.time(), False
    while not path.exists():
        if stop.is_set():
            return None
        if timeout is not None and time.time() - t0 > timeout:
            raise TimeoutError(f"no weights at {path} after {timeout:.0f} s")
        if not told:
            say(f"waiting for {path}")
            told = True
        time.sleep(poll)
    return load_weights(path, "cpu")


def to_table(games: list[dict]) -> pa.Table:
    cols = {name: [] for name in SCHEMA.names}
    for g, game in enumerate(games):
        z_white = Z_FOR_WHITE[game["result"]]
        for ply, fen, rep, idx, visits, value, version in game["positions"]:
            cols["game"].append(g)
            cols["ply"].append(ply)
            cols["fen"].append(fen)
            cols["repetition_count"].append(rep)
            cols["z"].append(z_white if ply % 2 == 0 else -z_white)  # standard start: White moves at even plies
            cols["policy_index"].append(idx.astype(np.int16))
            cols["policy_visits"].append(visits.astype(np.uint16))
            cols["root_value"].append(value)
            cols["weights_version"].append(version)
    return pa.Table.from_pydict(cols, schema=SCHEMA)


def run_worker(cfg: dict, run_dir, device: str = "cuda", seed: int | None = None, max_files: int | None = None,
               max_minutes: float | None = None, weights_timeout: float | None = None,
               stop: threading.Event | None = None, quiet: bool = False, on_file=None,
               fallback_run_dir=None, fallback_condition: int | None = None) -> dict:
    """Play and write game files until told to stop. Returns a summary.

    on_file(path, info), if given, is called after each file is written (for tests and tools).

    Fallback (docs/decisions.md #32): while this worker's own run has no weights yet (a
    branched condition waiting for the trunk), it plays for fallback_run_dir instead
    (condition 0's run), writing files there labelled fallback_condition, and switches
    to its own run, dropping games in flight, once its own weights appear.
    """
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    stop = stop or threading.Event()
    sp, run = cfg["selfplay"], Path(run_dir)
    settings = SearchSettings.from_config(cfg)
    if cfg["mcts"].get("simulations") is None:
        raise ValueError("mcts.simulations is null; set it in the config or pass --simulations")
    own = (run, cfg.get("condition"))
    fallback = (Path(fallback_run_dir), fallback_condition) if fallback_run_dir is not None else None
    run.joinpath("inbox").mkdir(parents=True, exist_ok=True)
    host, pid = socket.gethostname(), os.getpid()
    seed = int(np.random.SeedSequence().entropy % 2**63) if seed is None else seed  # workers must differ
    rng = np.random.default_rng(seed)
    started = time.time()
    tag = f"{host}-{pid}-{datetime.fromtimestamp(started).strftime('%Y%m%dT%H%M%S')}"
    bf16 = bool(cfg.get("training", {}).get("bf16", False))

    def fallback_usable() -> bool:
        return (fallback is not None and (fallback[0] / "weights" / "latest.pt").exists()
                and not (fallback[0] / "DONE").exists())

    if not (run / "weights" / "latest.pt").exists() and fallback is not None:
        t0, told = time.time(), False
        while not (run / "weights" / "latest.pt").exists() and not fallback_usable():
            if stop.is_set():
                return {"files": 0, "stopped": "signal"}
            if weights_timeout is not None and time.time() - t0 > weights_timeout:
                raise TimeoutError(f"no weights for {run} or the fallback {fallback[0]}")
            if not told:
                say(f"waiting for weights for {run} or the fallback {fallback[0]}")
                told = True
            time.sleep(sp["weights_poll_seconds"])
    target_run, target_condition = own if (run / "weights" / "latest.pt").exists() or fallback is None else fallback
    if target_run != run:
        say(f"no weights for {run} yet: playing for the fallback {target_run} meanwhile")
        target_run.joinpath("inbox").mkdir(parents=True, exist_ok=True)
    weights_path = target_run / "weights" / "latest.pt"
    loaded = wait_for_weights(weights_path, sp["weights_poll_seconds"], stop, weights_timeout, say)
    if loaded is None:
        return {"files": 0, "stopped": "signal"}
    model, meta = loaded
    version = meta["version"]
    fallback_files = 0
    search = BatchedMCTS(NetworkEvaluator(model, device, bf16), settings, seed=seed)
    say(f"{tag}: weights version {version}, {sp['parallel_games']} games in lockstep, "
        f"{settings.simulations} simulations, seed {seed}")

    slots = [Slot() for _ in range(sp["parallel_games"])]
    finished, files, stopped = [], 0, None
    file_start, evals_at_file_start = time.time(), search.evals
    total = {"games": 0, "plies": 0, "evals": 0}
    last_done_check = time.time()

    def write(games: list, flush: str | None = None) -> None:
        """One inbox file. flush: why a short file was written early (else None, a full file)."""
        nonlocal files, fallback_files, file_start, evals_at_file_start
        end = time.time()
        positions = sum(g["plies"] for g in games)
        evals = sum(g["evals"] for g in games)
        versions = [p[6] for g in games for p in g["positions"]]
        info = {
            "format_version": FORMAT_VERSION, "condition": target_condition, "host": host, "pid": pid,
            "seed": seed, "file_sequence": files, "evals": evals, "games": len(games), "plies": positions,
            "weights_version_min": min(versions), "weights_version_max": max(versions),
            "start_time": file_start, "end_time": end, "flush": flush,
            "start_utc": datetime.fromtimestamp(file_start, timezone.utc).isoformat(timespec="seconds"),
            "search_evals_since_last_file": search.evals - evals_at_file_start,
            "settings": {**settings.__dict__, "max_plies": sp["max_plies"],
                         "parallel_games": sp["parallel_games"]},
            "games_info": [{k: v for k, v in g.items() if k != "positions"} for g in games],
        }
        table = to_table(games).replace_schema_metadata({b"selfplay": json.dumps(info).encode()})
        name = f"{tag}-{files:05d}.parquet"
        atomic_write_parquet(table, target_run / "inbox" / name)
        files += 1
        fallback_files += target_run != run
        if on_file is not None:
            on_file(target_run / "inbox" / name, info)
        for k, v in (("games", len(games)), ("plies", positions), ("evals", evals)):
            total[k] += v
        results = Counter(g["result"] for g in games)
        say(f"{name}: {len(games)} games, {positions / len(games):.0f} plies/game, "
            f"{info['search_evals_since_last_file'] / max(end - file_start, 1e-9):,.0f} evals/s, "
            f"results {dict(results)}, weights v{info['weights_version_min']}-{info['weights_version_max']}"
            + (f" (short file: {flush})" if flush else ""))
        file_start, evals_at_file_start = time.time(), search.evals

    def switch_to_own() -> bool:
        """Leave the fallback for this worker's own run, dropping games in flight. False on a signal."""
        nonlocal target_run, target_condition, weights_path, version, slots, finished
        nonlocal file_start, evals_at_file_start
        loaded = wait_for_weights(run / "weights" / "latest.pt", sp["weights_poll_seconds"], stop, None, say)
        if loaded is None:
            return False
        new_model, new_meta = loaded
        target_run, target_condition, weights_path = run, own[1], run / "weights" / "latest.pt"
        search.evaluator = NetworkEvaluator(new_model, device, bf16)
        version = new_meta["version"]
        slots = [Slot() for _ in range(sp["parallel_games"])]
        finished = []
        file_start, evals_at_file_start = time.time(), search.evals
        say(f"switched to own run {run} at weights version {version}")
        return True

    while stopped is None:
        boards = [s.board for s in slots]
        roots = search.run(boards, add_noise=True)
        for g, (slot, root) in enumerate(zip(slots, roots)):
            board = slot.board
            ply = board.ply()
            slot.positions.append((ply, board.fen(), repetition_count(board), root.indices, root.N.copy(),
                                   root.root_value(), version))
            slot.evals += int(search.last_evals[g])
            move = root.choose_move(1.0 if ply < settings.temperature_plies else 0.0, rng)
            slot.moves.append(move.uci())
            board.push(move)
            over = game_outcome(board, sp["max_plies"])
            if over:
                versions = [p[6] for p in slot.positions]
                finished.append({"result": over[0], "termination": over[1], "plies": len(slot.positions),
                                 "evals": slot.evals, "moves": " ".join(slot.moves), "positions": slot.positions,
                                 "weights_version_first": min(versions), "weights_version_last": max(versions)})
                slots[g] = Slot()

        while len(finished) >= sp["games_per_file"]:
            games, finished = finished[:sp["games_per_file"]], finished[sp["games_per_file"]:]
            write(games)
            if target_run != run and ((run / "weights" / "latest.pt").exists() or not fallback_usable()):
                # Own run is ready (or the fallback ended): switch at a file boundary.
                if not switch_to_own():
                    stopped = "signal"
                break
            if max_files is not None and files >= max_files:
                stopped = "file limit"
            elif max_minutes is not None and time.time() - started > max_minutes * 60:
                stopped = "time limit"
            if stopped:
                break
            if weights_path.exists():
                new_model, new_meta = load_weights(weights_path, "cpu")
                if new_meta["version"] != version:
                    search.evaluator = NetworkEvaluator(new_model, device, bf16)
                    version = new_meta["version"]
                    say(f"loaded weights version {version}")

        # DONE is checked every few seconds, not only at file boundaries: a full file takes
        # minutes, and every game finished after DONE is discarded by the learner (#32, pilot).
        if stopped is None and time.time() - last_done_check >= sp["weights_poll_seconds"]:
            last_done_check = time.time()
            if (run / "DONE").exists():
                stopped = "run done"
            elif target_run != run and (target_run / "DONE").exists():
                if finished:
                    write(finished, flush="fallback done")
                    finished = []
                if not switch_to_own():
                    stopped = "signal"
        if stop.is_set() and stopped is None:
            stopped = "signal"

    # Keep games that finished but didn't fill a file (in flight ones are dropped, never counted).
    if finished and stopped in ("run done", "signal", "time limit"):
        write(finished, flush=stopped)

    elapsed = time.time() - started
    summary = {"files": files, "fallback_files": fallback_files, **total, "stopped": stopped,
               "minutes": elapsed / 60, "seed": seed,
               "evals_per_s": search.evals / elapsed}
    say(json.dumps(summary))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config")
    p.add_argument("--run-dir")
    p.add_argument("--simulations", type=int)
    p.add_argument("--parallel-games", type=int)
    p.add_argument("--games-per-file", type=int)
    p.add_argument("--max-files", type=int)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fallback-run-dir", help="play for this run (condition 0's) until this run has weights")
    p.add_argument("--fallback-condition", type=int, default=0)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.simulations is not None:
        cfg["mcts"]["simulations"] = args.simulations
    for key in ("parallel_games", "games_per_file"):
        if getattr(args, key) is not None:
            cfg["selfplay"][key] = getattr(args, key)
    run_dir = args.run_dir or Path(cfg["paths"]["runs"]) / f"condition_{cfg['condition']}"
    torch.set_num_threads(1)  # one core per worker; several workers share a machine (#26)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    run_worker(cfg, run_dir, args.device, args.seed, args.max_files, args.max_minutes, stop=stop,
               fallback_run_dir=args.fallback_run_dir, fallback_condition=args.fallback_condition)


if __name__ == "__main__":
    main()
