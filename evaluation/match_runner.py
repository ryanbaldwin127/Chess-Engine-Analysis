"""Matches between players, and Elo ratings estimated from the results.

Two commands, run from the repo root:

    python -m evaluation.match_runner play  --out DIR --players SPEC [SPEC ...] [options]
    python -m evaluation.match_runner rate  DIR [DIR ...] [--anchor Random]

`play` plays every pair of players (a round robin). Each pair plays every opening
twice, once with each colour (CLAUDE.md, Evaluation). Results are appended to
DIR/games_<shard>.jsonl, one line per game, and the games to DIR/games_<shard>.pgn.
Rerunning the same command skips games that are already in DIR, so a stopped run
can be continued.

`rate` reads every games_*.jsonl in the given folders and fits one Elo rating per
player by maximum likelihood, with bootstrap confidence intervals. It writes
DIR/ratings.csv (in the first folder) and prints a table.

Player specs:

    random            uniformly random legal moves
    sf:N              Stockfish limited to N nodes per move (e.g. sf:1, sf:1000)
    sf:N:P            the same, but a uniformly random legal move P% of the time (e.g. sf:1:50)
    material          MCTS with the material-count evaluator (the search baseline)
    ckpt:FILE         MCTS with a network loaded from a weights file (weights/n_eval_*.pt)
    ckpts:RUN_DIR     every weights/n_eval_*.pt in a run directory; --every K keeps every Kth

Examples:

    # Sanity check: the ratings must come out in this order.
    python -m evaluation.match_runner play --out results/elo_sanity --workers 8 \\
        --players random sf:1:75 sf:1:50 sf:1:25 sf:1 sf:1000 --openings 12
    python -m evaluation.match_runner rate results/elo_sanity

    # Checkpoints against a fixed set of reference players (a gauntlet): each
    # checkpoint plays every anchor but not the other checkpoints. Run the anchors'
    # own round robin into the same folder so that they are rated against each other.
    python -m evaluation.match_runner play --out results/elo_main \\
        --players random material sf:1:75 sf:1:50 sf:1:25 sf:1 sf:1000
    python -m evaluation.match_runner play --out results/elo_main --device cuda \\
        --players ckpts:/s/bach/.../checkpoints/condition_25 \\
        --anchors random material sf:1:75 sf:1:50 sf:1:25 sf:1 sf:1000

    # Split the same schedule over several machines: run with --shard 0/3, 1/3 and
    # 2/3 on three machines (same --out on the shared folder), then rate once.

Rating model (the Elo / Bradley-Terry model): the expected score of player i
against player j is

    E_ij = 1 / (1 + 10 ** (-(R_i - R_j) / 400)),

with a win = 1, draw = 0.5, loss = 0. The ratings maximize the log-likelihood of the
observed scores. A small prior of --prior-draws virtual draws per pair keeps the
ratings finite when a player wins or loses every game (as BayesElo does). One
player, --anchor (default Random), is fixed at 0, because only rating differences
are identified. Confidence intervals come from refitting on games resampled with
replacement (bootstrap).
"""

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import re
import sys
import time
import zlib
from pathlib import Path

import chess
import numpy as np

from chesszero.game import DEFAULT_MAX_PLIES, play_game

REPO_ROOT = Path(__file__).resolve().parent.parent

# A fixed set of varied openings, used until the opening book exists
# (pipeline/opening_book.py). Each line is a common human opening, 6-8 plies deep,
# so the games start from 24 different, roughly balanced positions. Greedy MCTS is
# deterministic, so without varied openings repeated games would be identical.
OPENINGS = [
    "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6",       # Italian
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6",       # Ruy Lopez
    "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6",     # Scotch
    "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4",     # Petrov
    "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4",      # Vienna
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6",      # Sicilian, open
    "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6",      # Sicilian, accelerated dragon
    "e4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7",        # Sicilian, closed
    "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7",        # French
    "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5",      # Caro-Kann
    "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6",     # Scandinavian
    "e4 d6 d4 Nf6 Nc3 g6 Nf3 Bg7",        # Pirc
    "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7",        # Queen's Gambit Declined
    "d4 d5 c4 dxc4 Nf3 Nf6 e3 e6",        # Queen's Gambit Accepted
    "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4",       # Slav
    "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",         # King's Indian
    "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O",        # Nimzo-Indian
    "d4 Nf6 c4 e6 Nf3 b6 g3 Bb7",         # Queen's Indian
    "d4 Nf6 c4 c5 d5 e6 Nc3 exd5",        # Benoni
    "d4 f5 g3 Nf6 Bg2 e6 Nf3 Be7",        # Dutch
    "d4 d5 Nf3 Nf6 Bf4 e6 e3 c5",         # London
    "c4 e5 Nc3 Nf6 Nf3 Nc6 g3 d5",        # English
    "c4 c5 Nc3 Nc6 g3 g6 Bg2 Bg7",        # English, symmetrical
    "Nf3 d5 g3 Nf6 Bg2 c6 O-O Bg4",       # Reti
]


def opening_fens(count=None, path=None):
    """Return the starting positions (FEN strings) for the matches.

    `path` is an optional text file with one FEN per line (for example from the
    opening book later); otherwise the built-in OPENINGS are used. `count` keeps the
    first `count` positions.
    """
    if path:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        fens = [chess.Board(line.strip()).fen() for line in lines if line.strip()]
    else:
        fens = []
        for line in OPENINGS:
            board = chess.Board()
            for san in line.split():
                board.push_san(san)
            fens.append(board.fen())
    return fens[:count] if count else fens


# ---------------------------------------------------------------- player specs

def expand_specs(specs, every=1):
    """Turn the command-line specs into a list of single-player specs.

    `ckpts:RUN_DIR` becomes one `ckpt:FILE` per weights/n_eval_*.pt in that run
    directory, keeping every `every`th file (the first and last are always kept).
    """
    out = []
    for spec in specs:
        if spec.startswith("ckpts:"):
            run_dir = Path(spec[len("ckpts:"):])
            weights_dir = run_dir / "weights" if (run_dir / "weights").is_dir() else run_dir
            files = sorted(weights_dir.glob("n_eval_*.pt"))
            if not files:
                raise FileNotFoundError(f"no n_eval_*.pt files in {weights_dir}")
            keep = files[::every]
            if files[-1] not in keep:
                keep.append(files[-1])
            out += [f"ckpt:{f}" for f in keep]
        else:
            out.append(spec)
    return out


def player_info(spec):
    """Return (name, info) for one spec without building the player.

    `info` is saved to players.json so that `rate` can attach the condition and
    n_eval of each checkpoint to its rating (for the Elo-vs-compute plot).
    """
    if spec == "random":
        return "Random", {"spec": spec, "kind": "random"}
    if spec == "material":
        return "Material-MCTS", {"spec": spec, "kind": "material"}
    if spec.startswith("sf:"):
        parts = spec.split(":")
        nodes = int(parts[1])
        rand = int(parts[2]) if len(parts) > 2 else 0
        name = f"Stockfish-nodes{nodes}" + (f"-rand{rand}" if rand else "")
        return name, {"spec": spec, "kind": "stockfish", "nodes": nodes, "random_percent": rand}
    if spec.startswith("ckpt:"):
        path = Path(spec[5:])
        # Weights live in <run_dir>/weights/n_eval_<target>.pt (training/train_supervised.py).
        run = path.parent.parent.name if path.parent.name == "weights" else path.parent.name
        match = re.search(r"n_eval_(\d+)", path.stem)
        n_eval = int(match.group(1)) if match else None
        cond = re.search(r"condition_(\d+)", str(path))
        return f"{run}/{path.stem}", {"spec": spec, "kind": "checkpoint", "path": str(path), "run": run,
                                      "condition": int(cond.group(1)) if cond else None, "n_eval": n_eval}
    raise ValueError(f"unknown player spec: {spec!r} (see the module docstring)")


class MixedPlayer:
    """Plays a uniformly random legal move with probability `p_random`, otherwise the engine's move.

    Stockfish can't be made weaker by its node limit alone: it always finishes a
    minimal search of about 30 nodes, so 1, 10 and 100 nodes play at about the same
    strength. Mixing in random moves fills the gap between Random and Stockfish at
    1 node, where weak checkpoints land.
    """

    def __init__(self, engine, p_random, seed=0, name="Mixed"):
        import random
        self.engine, self.p_random, self.rng, self.name = engine, p_random, random.Random(seed), name

    def choose_move(self, board):
        if self.rng.random() < self.p_random:
            return self.rng.choice(list(board.legal_moves))
        return self.engine.choose_move(board)

    def close(self):
        pass  # the engine is shared and closed with the worker

    def __repr__(self):
        return self.name


# Players built in this worker process, by spec. Stockfish engines and networks are
# built once per process and reused for every game; random players are rebuilt per
# game with the game's own seed, so results don't depend on which worker plays them.
_PLAYERS = {}
_SETTINGS = {}


def _init_worker(settings):
    _SETTINGS.update(settings)
    try:
        import torch
        torch.set_num_threads(1)  # one CPU thread per worker; parallelism comes from the workers
    except ImportError:
        pass


def build_player(spec, seed=0):
    from chesszero.players import RandomPlayer, StockfishPlayer, MCTSPlayer

    name, _ = player_info(spec)
    if spec == "random":
        return RandomPlayer(seed=seed, name=name)
    if spec in _PLAYERS:
        return _PLAYERS[spec]
    sims, c_puct = _SETTINGS.get("simulations", 100), _SETTINGS.get("c_puct", 1.25)
    if spec.startswith("sf:"):
        parts = spec.split(":")
        engine_spec = f"sf:{parts[1]}"
        if engine_spec not in _PLAYERS:
            _PLAYERS[engine_spec] = StockfishPlayer(path=_SETTINGS.get("stockfish"), nodes=int(parts[1]),
                                                    threads=1, name=player_info(engine_spec)[0])
        engine = _PLAYERS[engine_spec]
        if len(parts) == 2 or int(parts[2]) == 0:
            return engine
        # Rebuilt per game, like RandomPlayer, so the random moves depend only on the game's seed.
        return MixedPlayer(engine, int(parts[2]) / 100, seed=seed, name=name)
    elif spec == "material":
        from chesszero.mcts import MaterialEvaluator
        player = MCTSPlayer(MaterialEvaluator(), simulations=sims, c_puct=c_puct, name=name)
    else:  # ckpt:FILE
        from chesszero.mcts import NetworkEvaluator
        from chesszero.storage import load_weights
        device = _SETTINGS.get("device", "cpu")
        model, _ = load_weights(spec[5:], device=device)
        player = MCTSPlayer(NetworkEvaluator(model, device, bf16=_SETTINGS.get("bf16", False)),
                            simulations=sims, c_puct=c_puct, name=name)
    _PLAYERS[spec] = player
    return player


# -------------------------------------------------------------------- schedule

def game_key(white, black, opening):
    """A name for one game that doesn't depend on the order the pair was listed in."""
    a, b = sorted([white, black])
    return f"{a}|{b}|o{opening:02d}|w={white}"


def make_schedule(specs, anchors, n_openings):
    """List every game to play as (key, white spec, black spec, opening index).

    Without anchors: every pair of players (round robin). With anchors: each player
    plays each anchor, and players don't play each other. Every pair plays every
    opening twice, with the colours swapped.
    """
    if anchors:
        pairs = [(p, a) for p in specs for a in anchors if p != a]
    else:
        pairs = list(itertools.combinations(specs, 2))
    games = []
    for a, b in pairs:
        for opening in range(n_openings):
            for white, black in ((a, b), (b, a)):
                key = game_key(player_info(white)[0], player_info(black)[0], opening)
                games.append((key, white, black, opening))
    return games


def _play_one(task):
    key, white_spec, black_spec, opening, fen = task
    seed = zlib.crc32(key.encode())
    white = build_player(white_spec, seed=seed)
    black = build_player(black_spec, seed=seed + 1)
    start = time.time()
    result = play_game(white, black, start_fen=fen, max_plies=_SETTINGS.get("max_plies", DEFAULT_MAX_PLIES),
                       event="CS435 Elo match", round_label=f"o{opening:02d}")
    result.pgn.headers["FEN"] = fen
    result.pgn.headers["SetUp"] = "1"
    record = {"key": key, "white": white.name, "black": black.name, "opening": opening,
              "result": result.result, "termination": result.termination, "plies": result.plies,
              "seconds": round(time.time() - start, 2)}
    return record, str(result.pgn)


def done_keys(out_dir):
    keys = set()
    for path in Path(out_dir).glob("games_*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                keys.add(json.loads(line)["key"])
    return keys


def play(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs, anchors = expand_specs(args.players, args.every), expand_specs(args.anchors or [])
    fens = opening_fens(args.openings, args.openings_file)

    # Record every player's details for `rate`, merged with earlier runs into this folder.
    players_file = out / "players.json"
    known = json.loads(players_file.read_text()) if players_file.exists() else {}
    for spec in specs + anchors:
        name, info = player_info(spec)
        known[name] = info
    players_file.write_text(json.dumps(known, indent=2))

    shard, n_shards = (int(x) for x in args.shard.split("/"))
    schedule = make_schedule(specs, anchors, len(fens))
    mine = [g for i, g in enumerate(schedule) if i % n_shards == shard]
    finished = done_keys(out)
    todo = [(key, w, b, o, fens[o]) for key, w, b, o in mine if key not in finished]
    print(f"{len(specs) + len(anchors)} players, {len(fens)} openings: {len(schedule)} games in the schedule, "
          f"{len(mine)} in shard {shard}/{n_shards}, {len(mine) - len(todo)} already played, {len(todo)} to play.",
          flush=True)
    if not todo:
        return

    settings = {"simulations": args.simulations, "c_puct": args.c_puct, "device": args.device,
                "bf16": args.bf16, "max_plies": args.max_plies, "stockfish": args.stockfish}
    tag = f"shard{shard}of{n_shards}"
    start = time.time()
    # "spawn" starts clean processes, which CUDA needs (a forked process can't use the GPU).
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker, initargs=(settings,)) as pool, \
            open(out / f"games_{tag}.jsonl", "a", encoding="utf-8") as jf, \
            open(out / f"games_{tag}.pgn", "a", encoding="utf-8") as pf:
        for i, (record, pgn) in enumerate(pool.imap_unordered(_play_one, todo), 1):
            jf.write(json.dumps(record) + "\n")
            jf.flush()
            pf.write(pgn + "\n\n")
            pf.flush()
            if i % args.log_every == 0 or i == len(todo):
                rate = i / (time.time() - start)
                print(f"{i}/{len(todo)} games, {rate:.2f} games/s, about "
                      f"{(len(todo) - i) / rate / 60:.0f} min left", flush=True)
    # Leaving the `with` block terminates the workers. Their Stockfish engines then see
    # their input close and exit on their own; quitting them from inside a worker at
    # shutdown can deadlock python-chess's engine thread.


# ---------------------------------------------------------------------- rating

SCORES = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}
K = np.log(10) / 400  # converts an Elo difference to the logistic scale


def read_games(dirs):
    """Return every played game as (white, black, white's score).

    The same game can appear twice if two runs of the same schedule overlapped;
    each game key is kept once.
    """
    games, seen = [], set()
    for d in dirs:
        for path in sorted(Path(d).glob("games_*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    g = json.loads(line)
                    if g["key"] in seen:
                        continue
                    seen.add(g["key"])
                    games.append((g["white"], g["black"], SCORES[g["result"]]))
    return games


def fit_elo(games, names, anchor, prior_draws=1.0, iters=100):
    """Maximum-likelihood Elo ratings (anchor fixed at 0) by Newton's method.

    games: list of (white, black, white's score). Returns an array of ratings in
    the order of `names`.
    """
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    # Per pair of players: number of games and points scored by the first player.
    count, points = np.zeros((n, n)), np.zeros((n, n))
    for white, black, score in games:
        i, j = idx[white], idx[black]
        count[i, j] += 1
        count[j, i] += 1
        points[i, j] += score
        points[j, i] += 1 - score
    played = count > 0
    count = count + prior_draws * played          # virtual draws between every pair that played
    points = points + 0.5 * prior_draws * played

    free = [i for i in range(n) if names[i] != anchor]
    r = np.zeros(n)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-K * (r[:, None] - r[None, :])))   # expected score of row vs column
        grad = K * (points - count * p).sum(axis=1)            # d loglik / d r_i
        w = K * K * count * p * (1 - p)
        hess = w - np.diag(w.sum(axis=1))                      # second derivatives
        step = np.linalg.solve(hess[np.ix_(free, free)], -grad[free])
        r[free] += step
        if np.max(np.abs(step)) < 1e-6:
            break
    return r


def check_connected(games, names):
    """Ratings are only comparable if every player is linked to every other by games."""
    links = {n: set() for n in names}
    for white, black, _ in games:
        links[white].add(black)
        links[black].add(white)
    seen, stack = set(), [names[0]]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack += links[n] - seen
    missing = set(names) - seen
    if missing:
        raise ValueError(f"these players aren't connected to {names[0]} by any games: {sorted(missing)}")


def rate(args):
    games = read_games(args.dirs)
    if not games:
        sys.exit(f"no games found in {args.dirs}")
    names = sorted({g[0] for g in games} | {g[1] for g in games})
    anchor = args.anchor if args.anchor in names else names[0]
    check_connected(games, names)

    elo = fit_elo(games, names, anchor, args.prior_draws)
    rng = np.random.default_rng(args.seed)
    boot = []
    for _ in range(args.bootstrap):
        sample = [games[i] for i in rng.integers(0, len(games), len(games))]
        present = {g[0] for g in sample} | {g[1] for g in sample}
        if present != set(names) or anchor not in present:
            continue
        try:
            check_connected(sample, names)
        except ValueError:
            continue
        boot.append(fit_elo(sample, names, anchor, args.prior_draws))
    boot = np.array(boot)
    low, high = (np.percentile(boot, [2.5, 97.5], axis=0) if len(boot) else (elo * np.nan, elo * np.nan))

    info = {}
    for d in args.dirs:
        f = Path(d) / "players.json"
        if f.exists():
            info.update(json.loads(f.read_text()))

    rows = []
    for i, name in enumerate(names):
        mine = [(g, g[0] == name) for g in games if name in (g[0], g[1])]
        score = sum(s if as_white else 1 - s for (_, _, s), as_white in mine)
        wins = sum((s == 1) if as_white else (s == 0) for (_, _, s), as_white in mine)
        draws = sum(s == 0.5 for (_, _, s), _ in mine)
        meta = info.get(name, {})
        rows.append({"player": name, "elo": round(elo[i], 1), "ci_low": round(low[i], 1),
                     "ci_high": round(high[i], 1), "games": len(mine), "wins": wins, "draws": draws,
                     "losses": len(mine) - wins - draws, "score": round(score / len(mine), 3),
                     "kind": meta.get("kind", ""), "condition": meta.get("condition", ""),
                     "n_eval": meta.get("n_eval", "")})
    rows.sort(key=lambda row: row["elo"])

    out = Path(args.dirs[0]) / "ratings.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(games)} games, {len(names)} players, anchor {anchor} = 0, "
          f"95% intervals from {len(boot)} bootstrap samples\n")
    print(f"{'player':<40} {'Elo':>7} {'95% interval':>17} {'games':>6} {'W-D-L':>12} {'score':>6}")
    for row in rows:
        wdl = f"{row['wins']}-{row['draws']}-{row['losses']}"
        print(f"{row['player']:<40} {row['elo']:>7.0f} {row['ci_low']:>8.0f} to {row['ci_high']:<5.0f} "
              f"{row['games']:>6} {wdl:>12} {row['score']:>6.2f}")
    print(f"\nwrote {out}")


# ------------------------------------------------------------------------ main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("play", help="play the matches")
    p.add_argument("--out", required=True, help="results folder (games_*.jsonl, games_*.pgn, players.json)")
    p.add_argument("--players", nargs="+", required=True, help="player specs (see the module docstring)")
    p.add_argument("--anchors", nargs="+", help="if given, each player plays only these (a gauntlet)")
    p.add_argument("--openings", type=int, default=None, help="use the first N openings (default all 24)")
    p.add_argument("--openings-file", help="text file with one starting FEN per line")
    p.add_argument("--every", type=int, default=1, help="with ckpts:, keep every Kth checkpoint")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    p.add_argument("--shard", default="0/1", help="I/N: play only every Nth game, starting at I")
    p.add_argument("--simulations", type=int, default=None, help="MCTS simulations per move (default: config, else 100)")
    p.add_argument("--c-puct", type=float, default=None)
    p.add_argument("--device", default="cpu", help="cpu or cuda, for network players")
    p.add_argument("--bf16", action="store_true", help="bf16 network evaluation on the GPU")
    p.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES, help="games longer than this are draws")
    p.add_argument("--stockfish", default=None, help="Stockfish binary (default: config paths.stockfish)")
    p.add_argument("--log-every", type=int, default=50)

    r = sub.add_parser("rate", help="fit Elo ratings to the played games")
    r.add_argument("dirs", nargs="+", help="results folders from `play`")
    r.add_argument("--anchor", default="Random", help="player fixed at Elo 0")
    r.add_argument("--prior-draws", type=float, default=1.0, help="virtual draws added per pair that played")
    r.add_argument("--bootstrap", type=int, default=200, help="bootstrap samples for the intervals")
    r.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.command == "play":
        from chesszero.config import load_config
        cfg = load_config()
        mcts = cfg.get("mcts") or {}
        args.simulations = args.simulations or mcts.get("simulations") or 100
        args.c_puct = args.c_puct or mcts.get("c_puct") or 1.25
        stockfish = args.stockfish or (cfg.get("paths") or {}).get("stockfish")
        args.stockfish = stockfish if stockfish and Path(stockfish).exists() else None  # else find_stockfish()
        play(args)
    else:
        rate(args)


if __name__ == "__main__":
    main()
