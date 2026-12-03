"""Matches with outside players that match_runner.py doesn't build, rated together with the main pool.

Currently Maia-2 ([Maia2] in docs/references.md): a 23M-parameter network trained on Lichess games to predict
the move a player of a given rating would make. It plays its most likely move, with no search, as in the Maia
papers. Spec `maia2:R` sets both its own and its opponent's rating to R (buckets: under 1100, 100-point bands,
2000 and up). The rapid model is loaded from <paths.shared_disk>/engines/maia2 (downloaded once by
`maia2.model.from_pretrained(type="rapid", save_root=...)`).

    python -m evaluation.extra_matches --out DIR --players maia2:1100 maia2:1500 \\
        --opponents sf:1 ckpt:FILE ... [--openings 12] [--workers 8] [--device cuda] [--bf16] [--shard i/N]

Search and time variants of our own networks (no search noise, as in every match):

    deep:SIMS:FILE    MCTS with SIMS simulations per move (the round robin uses 100), full precision
    timed:SEC:FILE    MCTS for about SEC seconds per move: each move's simulation count is the measured
                      speed so far times SEC (the search stops after a set number of simulations, not on a
                      clock); the mean seconds and simulations per move are recorded with each game
    sftime:SEC        Stockfish with SEC seconds per move, one thread (engine-tournament style)
    policy:FILE       the network's most likely legal move with no search, the way Maia plays

Maia-2 with search, to separate the network from the search when comparing with our models:

    maia2mcts:R:SIMS  our MCTS (as in the round robin, c_puct 1.25, no noise) with Maia-2's policy as the priors
                      and its value head as the evaluation, both at rating R

Each player plays each opponent and each other player (unless --no-round-robin) on every opening, twice with the colours swapped (like
match_runner's --anchors mode, plus a round robin among --players). Other specs are match_runner's, built by its
own code, with the same openings, game keys and game-file format, so

    python -m evaluation.match_runner rate DIR results/elo/final

fits one rating list over both folders (written to DIR/ratings.csv). Reruns skip games already in DIR.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import time
import zlib
from pathlib import Path

import chess

from evaluation import match_runner
from evaluation.match_runner import build_player, done_keys, game_key, opening_fens, player_info

_MAIA = {}  # per worker process: (model, prepared) once, then one player per rating
_EXTRA = {}  # per worker process: deep/timed/sftime players, built once


def maia2_name(spec):
    return f"Maia2-rapid-{spec.split(':')[1]}"


def info(spec):
    if spec.startswith("maia2:"):
        return maia2_name(spec), {"spec": spec, "kind": "maia2", "rating": int(spec.split(":")[1])}
    if spec.startswith(("deep:", "timed:")):
        kind, amount, path = spec.split(":", 2)
        base, meta = player_info("ckpt:" + path)
        suffix = f"@{amount}sims" if kind == "deep" else f"@{amount}s"
        setting = {"simulations": int(amount)} if kind == "deep" else {"seconds": float(amount)}
        return base + suffix, {**meta, "spec": spec, "kind": kind, **setting}
    if spec.startswith("policy:"):
        base, meta = player_info("ckpt:" + spec.split(":", 1)[1])
        return base + "@policy", {**meta, "spec": spec, "kind": "policy", "simulations": 0}
    if spec.startswith("maia2mcts:"):
        _, rating, sims = spec.split(":")
        return f"Maia2-rapid-{rating}@{sims}sims", {"spec": spec, "kind": "maia2-mcts", "rating": int(rating),
                                                    "simulations": int(sims)}
    if spec.startswith("sftime:"):
        return f"Stockfish-{spec.split(':')[1]}s", {"spec": spec, "kind": "stockfish-time", "seconds": spec.split(":")[1]}
    return player_info(spec)


class TimedMCTSPlayer:
    """MCTS for about `seconds` per move. The simulation count for each move is the speed measured on the
    previous moves times `seconds` (first move: `start_rate`), so the average think time is close to `seconds`."""

    def __init__(self, evaluator, seconds, name, start_rate=600.0):
        self.evaluator, self.seconds, self.name, self.rate = evaluator, float(seconds), name, start_rate
        self.moves = self.sims = 0
        self.think = 0.0

    def choose_move(self, board):
        from chesszero.mcts import BatchedMCTS, SearchSettings
        sims = max(10, int(self.rate * self.seconds))
        search = BatchedMCTS(self.evaluator, SearchSettings(simulations=sims, c_puct=1.25))
        start = time.time()
        move = search.run([board])[0].choose_move()
        dt = time.time() - start
        self.rate = 0.7 * self.rate + 0.3 * sims / max(dt, 1e-3)
        self.moves, self.sims, self.think = self.moves + 1, self.sims + sims, self.think + dt
        return move

    def stats(self):
        """Mean seconds and simulations per move since the last call, then reset."""
        out = {"seconds_per_move": round(self.think / max(self.moves, 1), 3),
               "sims_per_move": round(self.sims / max(self.moves, 1), 1)}
        self.moves = self.sims = 0
        self.think = 0.0
        return out


class TimedStockfish:
    def __init__(self, seconds, name):
        import chess.engine
        from chesszero.players import find_stockfish
        self.limit, self.name = chess.engine.Limit(time=float(seconds)), name
        self.engine = chess.engine.SimpleEngine.popen_uci(match_runner._SETTINGS.get("stockfish") or find_stockfish())
        self.engine.configure({"Threads": 1, "Hash": 64})

    def choose_move(self, board):
        return self.engine.play(board, self.limit).move

    def close(self):
        self.engine.quit()


_NETS = {}  # per worker: checkpoint path -> full-precision NetworkEvaluator


def _evaluator(path):
    if path not in _NETS:
        from chesszero.mcts import NetworkEvaluator
        from chesszero.storage import load_weights
        device = match_runner._SETTINGS.get("device", "cpu")
        _NETS[path] = NetworkEvaluator(load_weights(path, device=device)[0], device, bf16=False)
    return _NETS[path]


class Maia2Player:
    def __init__(self, model, prepared, rating, name):
        self.model, self.prepared, self.rating, self.name = model, prepared, rating, name

    def choose_move(self, board):
        from maia2 import inference
        probs, _ = inference.inference_each(self.model, self.prepared, board.fen(), self.rating, self.rating)
        return chess.Move.from_uci(next(iter(probs)))  # sorted by probability, most likely first

    def close(self):
        pass


class PolicyPlayer:
    """The legal move with the highest prior from `evaluator`; no search."""

    def __init__(self, evaluator, name):
        self.evaluator, self.name = evaluator, name

    def choose_move(self, board):
        (moves, _, priors), = self.evaluator([board])[0]
        return moves[int(priors.argmax())]

    def close(self):
        pass


class Maia2Evaluator:
    """A chesszero.mcts evaluator backed by Maia-2: priors from its move head over our legal moves, value from its
    value head. Maia-2 sees the board mirrored so the side to move is White, and its value is from the side to
    move's view, the same convention as ours."""

    def __init__(self, model, prepared, rating):
        import torch
        from maia2.utils import map_to_category
        self.model, self.torch = model, torch
        self.moves_dict, elo_dict, _ = prepared
        self.elo = map_to_category(rating, elo_dict)
        self.device = next(model.parameters()).device

    def __call__(self, boards):
        from chesszero.encoding import legal_moves_and_indices
        from chesszero.mcts import _softmax
        from maia2.utils import board_to_tensor, mirror_move
        torch = self.torch
        legal = [legal_moves_and_indices(b) for b in boards]
        x = torch.stack([board_to_tensor(b if b.turn == chess.WHITE else b.mirror()) for b in boards]).to(self.device)
        elo = torch.full((len(boards),), self.elo, dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits, _, value = self.model(x, elo, elo)
        logits, value = logits.float().cpu().numpy(), value.float().reshape(-1).clamp(-1, 1).cpu().numpy()
        out = []
        for b, (moves, idx), row in zip(boards, legal, logits):
            ucis = [m.uci() if b.turn == chess.WHITE else mirror_move(m.uci()) for m in moves]
            out.append((moves, idx, _softmax(row[[self.moves_dict[u] for u in ucis]])))
        return out, value


def _maia_model():
    if "model" not in _MAIA:
        from maia2 import inference, model
        from chesszero.config import load_config
        root = Path(load_config()["paths"]["shared_disk"]) / "engines" / "maia2"
        m = model.from_pretrained(type="rapid", device="gpu" if match_runner._SETTINGS.get("device") == "cuda"
                                  else "cpu", save_root=str(root))
        _MAIA["model"] = (m.eval(), inference.prepare())
    return _MAIA["model"]


def build(spec, seed):
    if spec.startswith(("deep:", "timed:", "sftime:", "policy:", "maia2mcts:")):
        if spec not in _EXTRA:  # cache per worker, like match_runner's players
            name = info(spec)[0]
            if spec.startswith("deep:"):
                from chesszero.players import MCTSPlayer
                _, sims, path = spec.split(":", 2)
                _EXTRA[spec] = MCTSPlayer(_evaluator(path), simulations=int(sims), c_puct=1.25, name=name)
            elif spec.startswith("policy:"):
                _EXTRA[spec] = PolicyPlayer(_evaluator(spec.split(":", 1)[1]), name)
            elif spec.startswith("maia2mcts:"):
                from chesszero.players import MCTSPlayer
                _, rating, sims = spec.split(":")
                _EXTRA[spec] = MCTSPlayer(Maia2Evaluator(*_maia_model(), int(rating)), simulations=int(sims),
                                          c_puct=1.25, name=name)
            elif spec.startswith("timed:"):
                _, sec, path = spec.split(":", 2)
                _EXTRA[spec] = TimedMCTSPlayer(_evaluator(path), sec, name)
            else:
                _EXTRA[spec] = TimedStockfish(spec.split(":")[1], name)
        return _EXTRA[spec]
    if not spec.startswith("maia2:"):
        return build_player(spec, seed=seed)
    if spec not in _MAIA:
        m, prepared = _maia_model()
        _MAIA[spec] = Maia2Player(m, prepared, int(spec.split(":")[1]), maia2_name(spec))
    return _MAIA[spec]


def _play_one(task):
    from chesszero.game import play_game
    key, white_spec, black_spec, opening, fen = task
    seed = zlib.crc32(key.encode())
    white, black = build(white_spec, seed), build(black_spec, seed + 1)
    start = time.time()
    r = play_game(white, black, start_fen=fen, max_plies=match_runner._SETTINGS.get("max_plies", 300),
                  event="CS435 Elo match", round_label=f"o{opening:02d}")
    r.pgn.headers["FEN"], r.pgn.headers["SetUp"] = fen, "1"
    record = {"key": key, "white": white.name, "black": black.name, "opening": opening, "result": r.result,
              "termination": r.termination, "plies": r.plies, "seconds": round(time.time() - start, 2)}
    for side, p in (("white", white), ("black", black)):
        if hasattr(p, "stats"):
            record[f"{side}_search"] = p.stats()
    return record, str(r.pgn)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--players", nargs="+", required=True, help="outside players (maia2:R)")
    ap.add_argument("--opponents", nargs="*", default=[], help="match_runner specs from the main pool")
    ap.add_argument("--openings", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--simulations", type=int, default=100)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-round-robin", action="store_true", help="--players don't play each other")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    players_file = out / "players.json"
    known = json.loads(players_file.read_text()) if players_file.exists() else {}
    for spec in a.players + a.opponents:
        name, meta = info(spec)
        known[name] = meta
    players_file.write_text(json.dumps(known, indent=2))

    fens = opening_fens(a.openings)
    pairs = [] if a.no_round_robin else list(itertools.combinations(a.players, 2))
    pairs += [(p, o) for p in a.players for o in a.opponents]
    schedule = [(game_key(info(w)[0], info(b)[0], i), w, b, i)
                for x, y in pairs for i in range(len(fens)) for w, b in ((x, y), (y, x))]
    shard, n_shards = (int(v) for v in a.shard.split("/"))
    finished = done_keys(out)
    todo = [(k, w, b, i, fens[i]) for j, (k, w, b, i) in enumerate(schedule)
            if j % n_shards == shard and k not in finished]
    print(f"{len(schedule)} games in the schedule, {len(todo)} to play in shard {shard}/{n_shards}", flush=True)
    if not todo:
        return

    from chesszero.config import load_config
    settings = {"simulations": a.simulations, "c_puct": 1.25, "device": a.device, "bf16": a.bf16,
                "max_plies": 300, "stockfish": load_config()["paths"]["stockfish"]}
    tag = f"extra_shard{shard}of{n_shards}"
    start = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=match_runner._init_worker, initargs=(settings,)) as pool, \
            open(out / f"games_{tag}.jsonl", "a", encoding="utf-8") as jf, \
            open(out / f"games_{tag}.pgn", "a", encoding="utf-8") as pf:
        for n, (record, pgn) in enumerate(pool.imap_unordered(_play_one, todo), 1):
            jf.write(json.dumps(record) + "\n")
            jf.flush()
            pf.write(pgn + "\n\n")
            pf.flush()
            if n % 25 == 0 or n == len(todo):
                rate = n / (time.time() - start)
                print(f"{n}/{len(todo)} games, {rate:.2f} games/s, about {(len(todo) - n) / rate / 60:.0f} min left",
                      flush=True)


if __name__ == "__main__":
    main()
