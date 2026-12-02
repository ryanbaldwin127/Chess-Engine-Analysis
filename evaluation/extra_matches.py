"""Matches with outside players that match_runner.py doesn't build, rated together with the main pool.

Currently Maia-2 ([Maia2] in docs/references.md): a 23M-parameter network trained on Lichess games to predict
the move a player of a given rating would make. It plays its most likely move, with no search, as in the Maia
papers. Spec `maia2:R` sets both its own and its opponent's rating to R (buckets: under 1100, 100-point bands,
2000 and up). The rapid model is loaded from <paths.shared_disk>/engines/maia2 (downloaded once by
`maia2.model.from_pretrained(type="rapid", save_root=...)`).

    python -m evaluation.extra_matches --out DIR --players maia2:1100 maia2:1500 \\
        --opponents sf:1 ckpt:FILE ... [--openings 12] [--workers 8] [--device cuda] [--bf16] [--shard i/N]

Each player plays each opponent and each other player on every opening, twice with the colours swapped (like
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


def maia2_name(spec):
    return f"Maia2-rapid-{spec.split(':')[1]}"


def info(spec):
    if spec.startswith("maia2:"):
        return maia2_name(spec), {"spec": spec, "kind": "maia2", "rating": int(spec.split(":")[1])}
    return player_info(spec)


class Maia2Player:
    def __init__(self, model, prepared, rating, name):
        self.model, self.prepared, self.rating, self.name = model, prepared, rating, name

    def choose_move(self, board):
        from maia2 import inference
        probs, _ = inference.inference_each(self.model, self.prepared, board.fen(), self.rating, self.rating)
        return chess.Move.from_uci(next(iter(probs)))  # sorted by probability, most likely first

    def close(self):
        pass


def build(spec, seed):
    if not spec.startswith("maia2:"):
        return build_player(spec, seed=seed)
    if spec not in _MAIA:
        if "model" not in _MAIA:
            from maia2 import inference, model
            from chesszero.config import load_config
            root = Path(load_config()["paths"]["shared_disk"]) / "engines" / "maia2"
            m = model.from_pretrained(type="rapid", device="gpu" if match_runner._SETTINGS.get("device") == "cuda"
                                      else "cpu", save_root=str(root))
            _MAIA["model"] = (m.eval(), inference.prepare())
        m, prepared = _MAIA["model"]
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
    return ({"key": key, "white": white.name, "black": black.name, "opening": opening, "result": r.result,
             "termination": r.termination, "plies": r.plies, "seconds": round(time.time() - start, 2)}, str(r.pgn))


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
    pairs = list(itertools.combinations(a.players, 2)) + [(p, o) for p in a.players for o in a.opponents]
    schedule = [(game_key(info(w)[0], info(b)[0], i), w, b, i)
                for x, y in pairs for i in range(len(fens)) for w, b in ((x, y), (y, x))]
    shard, n_shards = (int(v) for v in a.shard.split("/"))
    finished = done_keys(out)
    todo = [(k, w, b, i, fens[i]) for j, (k, w, b, i) in enumerate(schedule)
            if j % n_shards == shard and k not in finished]
    print(f"{len(schedule)} games in the schedule, {len(todo)} to play in shard {shard}/{n_shards}", flush=True)
    if not todo:
        return

    settings = {"simulations": a.simulations, "c_puct": 1.25, "device": a.device, "bf16": a.bf16,
                "max_plies": 300, "stockfish": None}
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
