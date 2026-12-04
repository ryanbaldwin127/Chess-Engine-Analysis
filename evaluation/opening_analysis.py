"""What the final models play from the starting position, compared with human games.

Every evaluation match starts from a set of varied openings (CLAUDE.md, Evaluation), so the Elo results never
show what a model plays on its own. This script measures it three ways:

1. First moves: each player's policy at the starting position (exact probabilities over White's 20 legal
   moves), next to how often humans play each move in our validation games (ply 0 of
   the first 40 of the 400 shuffled shards in <paths.shared_disk>/data/rows_2026-10/val, October 2026 Lichess
   games).
2. Move types over the first PLIES plies: SAMPLES openings sampled from each policy at a temperature (priors
   ** (1 / T), renormalised; T = 1 is the policy as trained, larger T flattens it to show the variety behind the
   top move). Each move is sorted into centre pawn (d or e file), flank pawn (c or f), wing pawn (a, b, g or
   h), knight, or other piece, as is every human move at the same plies.
3. The line each model actually plays: its 100-simulation search from the starting position, most-visited move,
   no noise (as in every match and the play GUI), for PLIES plies.

    python -m evaluation.opening_analysis --players cond:0 cond:25 cond:50 cond:75 cond:100 maia2:1500 \\
        [--temperatures 1 2] [--samples 2000] [--plies 10] [--device cuda]

Writes results/openings/first_moves.csv (player, move, probability), move_types.csv (player, temperature,
ply, type, share), lines.csv (player, line in SAN) and distinct.csv (player, temperature, plies, distinct
openings among the samples). Human rows have player "Human" and temperature NaN.
"""
import argparse
from pathlib import Path

import chess
import numpy as np
import pandas as pd

from evaluation.mate_puzzles import _paths, build

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "openings"
TYPES = ["centre pawn", "flank pawn", "wing pawn", "knight", "other"]


def move_type(board, move):
    piece = board.piece_type_at(move.from_square)
    if piece == chess.PAWN:
        f = chess.square_file(move.from_square)
        return "centre pawn" if f in (3, 4) else "flank pawn" if f in (2, 5) else "wing pawn"
    return "knight" if piece == chess.KNIGHT else "other"


def human(plies, shards):
    import pyarrow.dataset as ds
    shared, _ = _paths()
    files = sorted((shared / "data" / "rows_2026-10" / "val").glob("*.parquet"))[:shards]  # globally shuffled
    t = ds.dataset(files, format="parquet").to_table(
        columns=["ply", "fen", "uci"], filter=ds.field("ply") < plies).to_pandas()
    first = t[t.ply == 0].uci.value_counts(normalize=True)
    types = [move_type(chess.Board(f), chess.Move.from_uci(u)) for f, u in zip(t.fen, t.uci)]
    shares = (t.assign(type=types).groupby("ply").type.value_counts(normalize=True)
              .rename("share").reset_index())
    print(f"human: {len(t):,} positions at plies 0-{plies - 1}, {(t.ply == 0).sum():,} games")
    return first, shares


def sample(evaluator, n, plies, temperature, rng):
    boards = [chess.Board() for _ in range(n)]
    types, keys = [], [[] for _ in range(n)]
    for ply in range(plies):
        live = [i for i, b in enumerate(boards) if not b.is_game_over()]
        expansions, _ = evaluator([boards[i] for i in live])
        for i, (moves, _, p) in zip(live, expansions):
            w = p.astype(np.float64) ** (1.0 / temperature)
            m = moves[int(rng.choice(len(moves), p=w / w.sum()))]
            types.append({"ply": ply, "type": move_type(boards[i], m)})
            keys[i].append(m.uci())
            boards[i].push(m)
    return pd.DataFrame(types), keys


def search_line(evaluator, plies):
    from chesszero.mcts import BatchedMCTS, SearchSettings
    board, san = chess.Board(), []
    search = BatchedMCTS(evaluator, SearchSettings(simulations=100, c_puct=1.25))
    for _ in range(plies):
        if board.is_game_over():
            break
        m = search.run([board])[0].choose_move()
        san.append(board.san(m))
        board.push(m)
    return " ".join(san)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--temperatures", nargs="+", type=float, default=[1.0, 2.0])
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--plies", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--human-shards", type=int, default=40, help="of the 400 validation shards")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    first, shares = human(a.plies, a.human_shards)
    firsts = [pd.DataFrame({"player": "Human", "move": first.index, "probability": first.values})]
    types = [shares.assign(player="Human", temperature=np.nan)]
    lines, distinct = [], []
    for spec in a.players:
        name, evaluator, _ = build(spec, a.device)
        (moves, _, p), = evaluator([chess.Board()])[0]
        firsts.append(pd.DataFrame({"player": name, "move": [m.uci() for m in moves], "probability": p}))
        for t in a.temperatures:
            df, keys = sample(evaluator, a.samples, a.plies, t, np.random.default_rng(0))
            types.append(df.groupby("ply").type.value_counts(normalize=True).rename("share").reset_index()
                         .assign(player=name, temperature=t))
            for k in (2, 4, a.plies):
                distinct.append({"player": name, "temperature": t, "plies": k,
                                 "distinct": len({tuple(x[:k]) for x in keys}), "samples": a.samples})
        line = search_line(evaluator, a.plies)
        lines.append({"player": name, "line": line})
        top = moves[int(p.argmax())]
        print(f"{name:>12}: top first move {chess.Board().san(top)} ({p.max():.0%}); search plays {line}", flush=True)

    pd.concat(firsts).to_csv(OUT / "first_moves.csv", index=False)
    pd.concat(types)[["player", "temperature", "ply", "type", "share"]].to_csv(OUT / "move_types.csv", index=False)
    pd.DataFrame(lines).to_csv(OUT / "lines.csv", index=False)
    pd.DataFrame(distinct).to_csv(OUT / "distinct.csv", index=False)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
