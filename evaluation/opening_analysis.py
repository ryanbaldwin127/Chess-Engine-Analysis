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
4. Named openings: every sampled opening (temperature 1), the search line and every human game start is named by
   the deepest position it reaches in the Lichess opening list (humans: 20,000 random validation games) (lichess-org/chess-openings, CC0, ~3,900 named lines,
   in <paths.shared_disk>/data/openings/{a..e}.tsv). Matching is by position, as Lichess does, so transpositions
   count. Nearly every first move has a name (1.a3 is Anderssen's Opening), so the measure that matters is the
   book depth: the ply of the deepest named position, at most PLIES.

    python -m evaluation.opening_analysis --players cond:0 cond:25 cond:50 cond:75 cond:100 maia2:1500 \\
        [--temperatures 1 2] [--samples 2000] [--plies 10] [--device cuda]

Writes results/openings/first_moves.csv (player, move, probability), move_types.csv (player, temperature,
ply, type, share), lines.csv (player, line in SAN, its ECO code, name, book depth and
the textbook moves of that named position), distinct.csv (player,
temperature, plies, distinct openings among the samples), named.csv (player, opening family, i.e. the name before
any colon, share of openings, mean book depth within it) and book_depth.csv (player, book depth, share). Human rows have player "Human" and temperature NaN.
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
        columns=["game_id", "ply", "fen", "uci"], filter=ds.field("ply") < plies).to_pandas()
    first = t[t.ply == 0].uci.value_counts(normalize=True)
    types = [move_type(chess.Board(f), chess.Move.from_uci(u)) for f, u in zip(t.fen, t.uci)]
    shares = (t.assign(type=types).groupby("ply").type.value_counts(normalize=True)
              .rename("share").reset_index())
    # Named openings need whole game starts, but the shards are shuffled by position, so read ply < plies from
    # all of them (game_id, ply, uci only) and keep 20,000 random games whose first plies are all there.
    allrows = ds.dataset(files[0].parent, format="parquet").to_table(
        columns=["game_id", "ply", "uci"], filter=ds.field("ply") < plies).to_pandas()
    ids = allrows.game_id.drop_duplicates().sample(20_000, random_state=0)
    wide = allrows[allrows.game_id.isin(ids)].pivot(index="game_id", columns="ply", values="uci")
    seqs = [[u for u in row if isinstance(u, str)] for row in
            (r[:int(pd.notna(r).cumprod().sum())] for r in wide.values)]
    print(f"human: {len(t):,} positions at plies 0-{plies - 1}, {(t.ply == 0).sum():,} games")
    return first, shares, seqs


def opening_book():
    """Position (EPD) -> (ECO, name, plies, textbook moves), from the Lichess opening list; the shortest line wins a
    tie."""
    shared, _ = _paths()
    book = {}
    for f in sorted((shared / "data" / "openings").glob("?.tsv")):
        for r in pd.read_csv(f, sep="\t").itertuples():
            board = chess.Board()
            for tok in r.pgn.split():
                if not tok.endswith("."):
                    board.push_san(tok)
            key = board.epd()
            if key not in book or len(board.move_stack) < book[key][2]:
                book[key] = (r.eco, r.name, len(board.move_stack), r.pgn)
    return book


def name_opening(book, ucis):
    """(ECO, name, book depth, textbook moves) of the deepest named position reached; ("", "", 0, "") if none."""
    board, best = chess.Board(), ("", "", 0, "")
    for i, u in enumerate(ucis):
        board.push_uci(u)
        if (hit := book.get(board.epd())) is not None:
            best = (hit[0], hit[1], i + 1, hit[3])
    return best


def named_tables(name, book, seqs):
    rows = pd.DataFrame([name_opening(book, s)[:3] for s in seqs], columns=["eco", "name", "depth"])
    rows["family"] = rows.name.str.split(":").str[0].replace("", "(none)")
    fam = (rows.groupby("family").agg(share=("depth", "size"), mean_depth=("depth", "mean"))
           .assign(share=lambda d: d.share / len(rows)).sort_values("share", ascending=False).reset_index())
    depth = rows.depth.value_counts(normalize=True).sort_index().rename("share").reset_index()
    return fam.assign(player=name), depth.assign(player=name)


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


def _san_to_moves(line):
    board, moves = chess.Board(), []
    for san in line.split():
        moves.append(board.push_san(san))
    return moves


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

    book = opening_book()
    first, shares, seqs = human(a.plies, a.human_shards)
    fam, dep = named_tables("Human", book, seqs)
    named, depths = [fam], [dep]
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
            if t == 1.0:
                fam, dep = named_tables(name, book, keys)
                named.append(fam)
                depths.append(dep)
            for k in (2, 4, a.plies):
                distinct.append({"player": name, "temperature": t, "plies": k,
                                 "distinct": len({tuple(x[:k]) for x in keys}), "samples": a.samples})
        line = search_line(evaluator, a.plies)
        eco, oname, depth, pgn = name_opening(book, [m.uci() for m in _san_to_moves(line)])
        lines.append({"player": name, "line": line, "eco": eco, "name": oname, "book_depth": depth, "book_line": pgn})
        top = moves[int(p.argmax())]
        print(f"{name:>12}: top first move {chess.Board().san(top)} ({p.max():.0%}); search plays {line} "
              f"[{eco} {oname}, book to ply {depth}]", flush=True)

    pd.concat(firsts).to_csv(OUT / "first_moves.csv", index=False)
    pd.concat(types)[["player", "temperature", "ply", "type", "share"]].to_csv(OUT / "move_types.csv", index=False)
    pd.DataFrame(lines).to_csv(OUT / "lines.csv", index=False)
    pd.DataFrame(distinct).to_csv(OUT / "distinct.csv", index=False)
    cols = ["player", "family", "share", "mean_depth"]
    pd.concat(named)[cols].round(4).to_csv(OUT / "named.csv", index=False)
    pd.concat(depths)[["player", "depth", "share"]].round(4).to_csv(OUT / "book_depth.csv", index=False)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
