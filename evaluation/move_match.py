"""Move-matching of reference players on the human validation positions.

The learners log `val_top1`: how often the network's highest-prior move is the move
the human played, on the first rows of the human val split (training/learner_common.py,
`validate`). This scores other players on the same kind of positions, as reference
points for that number: how often does Stockfish, the material-count search or a
random mover pick the human's move?

    python -m evaluation.move_match --players random sf:1 sf:100 sf:1000 sf:10000 material \\
        --positions 10000 --workers 16 --out results/move_match_baselines.json
    python -m evaluation.move_match --players policy:RUN/weights/n_eval_X.pt ckpt:RUN/weights/n_eval_X.pt \\
        --positions 10000 --workers 8 --device cuda --out results/move_match_nets.json

Player specs are match_runner.py's (random, sf:N, sf:N:P, material, ckpt:FILE for
MCTS with a network), plus policy:FILE, the network's raw policy with no search,
which is exactly what `val_top1` measures, and Maia-2 from evaluation/extra_matches.py:
maia2:R (both ratings set to R) or maia2:game (each position's real ratings, the way
Maia-2 is meant to be used). `random` is scored by its expected value,
the mean of 1 / (legal moves), rather than by sampling.

Positions are the first --positions rows of the first val shard, in file order.
Spark shuffled the rows globally before writing (pipeline/make_rows.py), so they are
a random sample of the split, like the learners' validation rows. Searching players
see the position from its FEN, so they don't know the game's earlier moves; only
repetition draws are affected. The output also splits the match rate by the
mover's rating.
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq

from chesszero.config import load_config
from chesszero.dataset import list_shards
from evaluation import match_runner

RATING_BANDS = [(1000, 1400), (1400, 1800), (1800, 2200), (2200, 4000)]


def read_positions(val_dir, n):
    table = pq.ParquetFile(list_shards(val_dir)[0]).read(columns=["fen", "uci", "repetition_count",
                                                                 "white_elo", "black_elo"])
    rows = table.slice(0, n).to_pylist()
    if len(rows) < n:
        raise ValueError(f"the first val shard has only {len(rows)} rows")
    for r in rows:
        r["elo"] = r["white_elo"] if r["fen"].split()[1] == "w" else r["black_elo"]
    return rows


_POLICY = {}


def _init(settings):
    match_runner._init_worker(settings)


def _policy_move(path, board, repetition_count):
    import torch
    from chesszero.encoding import board_to_planes, index_to_move, legal_move_mask
    from chesszero.storage import load_weights

    device = match_runner._SETTINGS.get("device", "cpu")
    if path not in _POLICY:
        _POLICY[path] = load_weights(path, device=device)[0]
    model = _POLICY[path]
    planes = torch.from_numpy(board_to_planes(board, repetition_count=repetition_count))[None].to(device)
    mask = torch.from_numpy(legal_move_mask(board))[None].to(device)
    with torch.no_grad():
        logits, _ = model(planes)
    logits = logits.float().masked_fill(~mask, float("-inf"))
    return index_to_move(int(logits.argmax(1)), board)


def _score_chunk(task):
    spec, rows = task
    if spec.startswith("policy:"):
        choose = lambda board, r: _policy_move(spec[7:], board, int(r["repetition_count"]))
    elif spec == "maia2:game":
        from maia2 import inference
        from evaluation.extra_matches import build
        maia = build("maia2:1500", seed=0)              # loads the model; ratings are set per position

        def choose(board, r):
            me, opp = (r["white_elo"], r["black_elo"]) if board.turn == chess.WHITE else (r["black_elo"], r["white_elo"])
            probs, _ = inference.inference_each(maia.model, maia.prepared, board.fen(), me, opp)
            return chess.Move.from_uci(next(iter(probs)))
    elif spec.startswith("maia2:"):
        from evaluation.extra_matches import build
        player = build(spec, seed=0)
        choose = lambda board, r: player.choose_move(board)
    else:
        player = match_runner.build_player(spec, seed=0)
        choose = lambda board, r: player.choose_move(board)
    hits = []
    for r in rows:
        board = chess.Board(r["fen"])
        hits.append(choose(board, r).uci() == r["uci"])
    return hits


def summarize(hits, elos):
    hits, elos = np.asarray(hits, float), np.asarray(elos)
    n = len(hits)
    out = {"positions": n, "top1": hits.mean(), "stderr": hits.std(ddof=1) / np.sqrt(n), "by_rating": {}}
    for lo, hi in RATING_BANDS:
        sel = (elos >= lo) & (elos < hi)
        if sel.any():
            out["by_rating"][f"{lo}-{hi}"] = {"positions": int(sel.sum()), "top1": hits[sel].mean()}
    return out


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--positions", type=int, default=10_000)
    ap.add_argument("--val-dir", default=str(Path(cfg["paths"]["rows"]) / "val"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=250, help="positions per task")
    ap.add_argument("--simulations", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="JSON file; existing entries for other players are kept")
    args = ap.parse_args(argv)

    rows = read_positions(args.val_dir, args.positions)
    elos = [r["elo"] for r in rows]
    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    settings = {"simulations": args.simulations, "c_puct": cfg["mcts"]["c_puct"], "device": args.device,
                "bf16": False, "stockfish": cfg["paths"]["stockfish"]}
    chunks = [rows[i:i + args.chunk] for i in range(0, len(rows), args.chunk)]
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(settings,)) as pool:
        for spec in args.players:
            if spec.startswith("maia2:"):
                name = f"Maia2-rapid-{spec.split(':')[1]}"
            else:
                name = spec if spec.startswith("policy:") else match_runner.player_info(spec)[0]
            if spec.startswith(("policy:", "ckpt:")):
                name = f"{spec.split(':')[0]}:{match_runner.player_info('ckpt:' + spec.split(':', 1)[1])[0]}"
            start = time.time()
            if spec == "random":
                hits = [1 / chess.Board(r["fen"]).legal_moves.count() for r in rows]
            else:
                hits = [h for chunk in pool.map(_score_chunk, [(spec, c) for c in chunks]) for h in chunk]
            results[name] = {"spec": spec, **summarize(hits, elos), "seconds": round(time.time() - start, 1)}
            r = results[name]
            print(f"{name:>40}  top-1 {r['top1']:.1%} ± {1.96 * r['stderr']:.1%}  ({r['seconds']:.0f} s)", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
