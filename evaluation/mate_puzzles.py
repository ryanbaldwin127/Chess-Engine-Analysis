"""Sacrifice probe (docs/decisions.md #27): how many simulations a player needs to find a mate that starts with a
sacrifice.

A value function scores a sacrifice as losing material, so a search guided only by values needs many
simulations to see the mate behind it (the horizon effect, #26). A policy that has learned to look at forcing
moves gives the sacrifice a high prior and finds it with few. Every player searches every puzzle at each
simulation count with our MCTS (c_puct 1.25, no noise, a fresh tree, the most-visited move); 0 simulations means
the policy's most likely legal move with no search.

Puzzles come from the Lichess puzzle database ([Lichess] in docs/references.md, CC0):
<paths.shared_disk>/data/puzzles/lichess_db_puzzle.csv.zst. `select` keeps puzzles tagged `sacrifice` and
`mateIn2` or `mateIn3` with Popularity >= 80 and NbPlays >= 1,000, and samples the same number from each 200-point
rating band, for each mate length. The puzzle's FEN is the position before the opponent's move; its first move
is that move, so the probe position is the FEN after it, and the answer is the second move. Lichess puzzles
have a single winning first move, so a puzzle counts as solved when the chosen move is the answer.

    python -m evaluation.mate_puzzles select [--per-band 19]          # -> results/puzzles/puzzle_set.csv
    python -m evaluation.mate_puzzles run --players cond:0 cond:100 uniform material maia2:2000 [--device cuda]

Player specs:
    cond:P       condition P's final network (<paths.runs>/final/condition_P, n_eval = B)
    ckpt:FILE    any weights file
    uniform      uniform priors, value 0: plain search, guided only by finished positions
    material     uniform priors, material-count value (the Elo pool's search baseline)
    maia2:R      Maia-2 rapid at rating R, its move head as priors and value head as the value

`run` writes results/puzzles/<player>.csv, one row per puzzle and simulation count:
    puzzle_id, rating, mate_in, simulations, move, solved, answer_share (the answer's share of the root visits;
    at 0 simulations its prior), evals (network evaluations used), seconds (for the whole batch).
Players with no policy (uniform, material) skip 0 simulations. Reruns skip players whose file exists.
"""
import argparse
import io
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "puzzles"
SIMULATIONS = [0, 25, 50, 100, 200, 400, 800, 1600, 3200]
BANDS = range(1000, 2800, 200)  # rating bands [lo, lo + 200)


def _paths():
    from chesszero.config import load_config
    cfg = load_config()
    return Path(cfg["paths"]["shared_disk"]), Path(cfg["paths"]["runs"])


def select(per_band, seed=0):
    import zstandard
    shared, _ = _paths()
    src = shared / "data" / "puzzles" / "lichess_db_puzzle.csv.zst"
    keep = []
    with open(src, "rb") as f:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        for chunk in pd.read_csv(reader, chunksize=500_000):
            themes = chunk.Themes.fillna("").str.split()
            sac = themes.map(lambda t: "sacrifice" in t)
            mate = themes.map(lambda t: 2 if "mateIn2" in t else 3 if "mateIn3" in t else 0)
            ok = sac & (mate > 0) & (chunk.Popularity >= 80) & (chunk.NbPlays >= 1000)
            keep.append(chunk[ok].assign(mate_in=mate[ok]))
    pool = pd.concat(keep)
    print(f"{len(pool)} sacrifice mates in 2 or 3 pass the filters "
          f"({(pool.mate_in == 2).sum()} in 2, {(pool.mate_in == 3).sum()} in 3)")
    rng = np.random.default_rng(seed)
    picked = []
    for n in (2, 3):
        for lo in BANDS:
            band = pool[(pool.mate_in == n) & (pool.Rating >= lo) & (pool.Rating < lo + 200)]
            take = min(per_band, len(band))
            picked.append(band.iloc[rng.choice(len(band), take, replace=False)])
            if take < per_band:
                print(f"  mate in {n}, rating {lo}-{lo + 199}: only {take}")
    rows = []
    for p in pd.concat(picked).itertuples():
        moves = p.Moves.split()
        board = chess.Board(p.FEN)
        board.push_uci(moves[0])
        rows.append({"puzzle_id": p.PuzzleId, "rating": p.Rating, "mate_in": p.mate_in, "fen": board.fen(),
                     "answer": moves[1], "popularity": p.Popularity, "plays": p.NbPlays, "themes": p.Themes})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "puzzle_set.csv", index=False)
    print(f"{len(rows)} puzzles -> {OUT / 'puzzle_set.csv'}")


def build(spec, device):
    """(name, evaluator, has_policy)."""
    from chesszero.mcts import MaterialEvaluator, NetworkEvaluator, UniformEvaluator
    from chesszero.storage import load_weights
    if spec == "uniform":
        return "Uniform", UniformEvaluator(), False
    if spec == "material":
        return "Material", MaterialEvaluator(), False
    if spec.startswith("maia2:"):
        from evaluation import extra_matches, match_runner
        match_runner._SETTINGS["device"] = device
        rating = int(spec.split(":")[1])
        return f"Maia2-{rating}", extra_matches.Maia2Evaluator(*extra_matches._maia_model(), rating), True
    if spec.startswith("cond:"):
        p = spec.split(":")[1]
        _, runs = _paths()
        path, name = runs / "final" / f"condition_{p}" / "weights" / "n_eval_000008100000000.pt", f"ours-{p}"
    elif spec.startswith("ckpt:"):
        path = Path(spec.split(":", 1)[1])
        name = path.parent.parent.name + "-" + path.stem
    else:
        raise ValueError(f"unknown player {spec}")
    return name, NetworkEvaluator(load_weights(path, device=device)[0], device, bf16=False), True


def run_player(spec, puzzles, device):
    from chesszero.mcts import BatchedMCTS, SearchSettings
    name, evaluator, has_policy = build(spec, device)
    out = OUT / f"{name}.csv"
    if out.exists():
        print(f"{name}: {out} exists, skipping")
        return
    boards = [chess.Board(f) for f in puzzles.fen]
    rows = []
    for sims in SIMULATIONS:
        if sims == 0 and not has_policy:
            continue
        t = time.time()
        if sims == 0:
            expansions, _ = evaluator(boards)
            moves = [m[int(p.argmax())] for m, _, p in expansions]
            shares = [float(p[[x.uci() for x in m].index(a)]) for (m, _, p), a in zip(expansions, puzzles.answer)]
            evals = np.ones(len(boards), dtype=int)
        else:
            search = BatchedMCTS(evaluator, SearchSettings(simulations=sims, c_puct=1.25))
            roots = search.run(boards)
            moves = [r.choose_move() for r in roots]
            shares = [float(r.N[[x.uci() for x in r.moves].index(a)] / r.N.sum()) for r, a in zip(roots, puzzles.answer)]
            evals = search.last_evals
        secs = time.time() - t
        for (_, p), m, s, e in zip(puzzles.iterrows(), moves, shares, evals):
            rows.append({"puzzle_id": p.puzzle_id, "rating": p.rating, "mate_in": p.mate_in, "simulations": sims,
                         "move": m.uci(), "solved": m.uci() == p.answer, "answer_share": round(s, 4),
                         "evals": int(e), "seconds": round(secs, 1)})
        solved = np.mean([m.uci() == a for m, a in zip(moves, puzzles.answer)])
        print(f"{name:>12} {sims:>5} sims: {solved:6.1%} solved ({secs:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--per-band", type=int, default=19)
    r = sub.add_parser("run")
    r.add_argument("--players", nargs="+", required=True)
    r.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        select(a.per_band)
    else:
        puzzles = pd.read_csv(OUT / "puzzle_set.csv")
        for spec in a.players:
            run_player(spec, puzzles, a.device)


if __name__ == "__main__":
    main()
