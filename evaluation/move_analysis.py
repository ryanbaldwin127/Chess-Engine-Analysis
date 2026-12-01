"""Move quality: Stockfish scores each player's moves on a fixed set of test positions.

Run from the repo root on a department machine:
    python -m evaluation.move_analysis positions --out FILE (--parquet PATH | --random) [--count N]
    python -m evaluation.move_analysis score --positions FILE --out DIR --players SPEC [SPEC ...]

Player specs are the same as evaluation/match_runner.py (random, sf:N, material, ckpt:FILE, ckpts:RUN_DIR).
"""


import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine

from chesszero.players import find_stockfish
from evaluation import match_runner
from evaluation.match_runner import build_player, expand_specs, player_info

MATE = 10_000
LOSS_CAP = 1_000
MISTAKE, BLUNDER = 100, 300
ONLY_MOVE_CAP = 200


def write_lines(lines, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    os.replace(tmp, path)


def cp(score, color):
    return score.pov(color).score(mate_score=MATE)

#---------- positions ----------#

def fens_from_parquet(path, count, seed, fen_column, ply_column, min_ply):
    import pandas as pd

    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    random.Random(seed).shuffle(files)
    frames, rows = [], 0
    
    for f in files:
        df = pd.read_parquet(f)
        
        if fen_column not in df.columns:
            sys.exit(f"no column {fen_column!r} in {f}; columns are {list(df.columns)}")
        if ply_column in df.columns:
            df = df[df[ply_column] >= min_ply]
        
        frames.append(df[[fen_column]])
        rows += len(df)

        if rows >= 20 * count:
            break

    sample = pd.concat(frames).sample(n=min(count * 2, rows), random_state=seed)
    return list(sample[fen_column])


def random_fens(count, seed):
    rng = random.Random(seed)
    fens = []
    
    while len(fens) < count * 2:
        board = chess.Board()
        for _ in range(rng.randint(10, 40)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        fens.append(board.fen())
    
    return fens


def make_positions(args, engine, limit):
    if args.parquet:
        candidates = fens_from_parquet(args.parquet, args.count, args.seed,
                                        args.fen_column, args.ply_column, args.min_ply)
    else:
        candidates = random_fens(args.count, args.seed)

    lines, seen = [], set()
    
    for fen in candidates:
        board = chess.Board(fen)
        if fen in seen or board.is_game_over():
            continue

        seen.add(fen)
        infos = engine.analyse(board, limit, multipv=2)
        best_cp = cp(infos[0]["score"], board.turn)
        second_cp = cp(infos[1]["score"], board.turn) if len(infos) > 1 else None
        
        lines.append(json.dumps({
            "fen": fen,
            "best_move": infos[0]["pv"][0].uci(),
            "best_cp": best_cp,
            "second_cp": second_cp,
            "only_move": second_cp is not None and best_cp - second_cp >= ONLY_MOVE_CAP,
        }) + "\n")

        if len(lines) == args.count:
            break

    write_lines(lines, args.out)
    only = sum(json.loads(line)["only_move"] for line in lines)
    print(f"Saved {len(lines)} positions ({only} only-move positions) to {args.out}")

#----------score----------#

def move_loss(board, move, pos, engine, limit):
    if move.uci() == pos["best_move"]:
        return 0
    
    mover = board.turn
    board.push(move)

    if board.is_checkmate():
        after = MATE
    elif board.is_game_over(claim_draw=True):
        after = 0
    else:
        after = cp(engine.analyse(board, limit)["score"], mover)
    
    return min(max(pos["best_cp"] - after, 0), LOSS_CAP)


def score_player(spec, positions, engine, limit):
    name, info = player_info(spec)
    player = build_player(spec, seed=0)
    moves = []

    for i, pos in enumerate(positions):
        board = chess.Board(pos["fen"])
        move = player.choose_move(board.copy())
        
        if move not in board.legal_moves:
            raise ValueError(f"{name} played illegal move {move} in {pos['fen']}")
        
        loss = move_loss(board, move, pos, engine, limit)
        moves.append({"player": name, "position": i, "fen": pos["fen"], "move": move.uci(),
                      "best_move": pos["best_move"], "loss": loss, "only_move": pos["only_move"]})
    n = len(moves)
    only = [m for m in moves if m["only_move"]]

    summary = {
        "player": name, "positions": n,
        "avg_cp_loss": round(sum(m["loss"] for m in moves) / n, 1),
        "best_move_rate": round(sum(m["loss"] == 0 for m in moves) / n, 3),
        "mistake_rate": round(sum(m["loss"] >= MISTAKE for m in moves) / n, 3),
        "blunder_rate": round(sum(m["loss"] >= BLUNDER for m in moves) / n, 3),
        "only_move_positions": len(only),
        "only_move_found": round(sum(m["loss"] == 0 for m in only) / len(only), 3) if 
    only else "",
        "kind": info.get("kind", ""), "condition": info.get("condition", ""),
        "n_eval": info.get("n_eval", ""),
    }

    return summary, moves 
        

def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
    

def write_csv(rows, path):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def score(args, engine, limit):
    positions = [json.loads(line) for line in 
        Path(args.positions).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summaries = {row["player"]: row for row in read_csv(out / "summary.csv")}
    worst = [row for row in read_csv(out / "worst_moves.csv")]

    print(f"{len(positions)} positions, Stockfish at {args.nodes} nodes per analysis\n")
    print(f"{'player':<40} {'avg loss':>9} {'best':>6} {'mistake':>8} {'blunder':>8} {'only-move':>10}")

    try:
        for spec in expand_specs(args.players, args.every):
            start = time.time()
            summary, moves = score_player(spec, positions, engine, limit)
            name = summary["player"]
            summaries[name] = summary
            worst = [row for row in worst if row["player"] != name]
            worst += sorted(moves, key=lambda m: -m["loss"])[:args.worst]

            with open(out / "mpves.jsonl", "a", encoding="utf-8") as f:
                f.writelines(json.dumps(m) + "\n" for m in moves)
            print(f"{name:<40} {summary['avg_cp_loss']:>9} {summary['best_move_rate']:>6.0%} "
                  f"{summary['mistake_rate']:>8.0%} {summary['blunder_rate']:>8.0%} "
                  f"{str(summary['only_move_found']):>10} ({time.time() - start:.0f}s)", flush=True)
            
    finally:
        for player in match_runner._PLAYERS.values():
            player.close()

    write_csv(list(summaries.values()), out / "summary.csv")
    write_csv(worst, out / "worst_moves.csv")
    print(f"\nSaved {out / 'summary.csv'} and {out / 'worst_moves.csv'}")


#----------main----------#

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes", type=int, default=100_000, 
                        help="Stockfish nodes per analysis (fixed, reproducible)")
    parser.add_argument("--stockfish", default=None, 
                        help="Stockfish binary (default: find_stockfish())")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("positions", help="pick the fixed test positions")
    p.add_argument("--out", required=True, help="positions file to write (.jsonl)")
    
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", help="human rows: a Parquet file or a folder of shards")
    source.add_argument("--random", action="store_true", help="random positions, for testing only")

    p.add_argument("--count", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fen-column", default="fen")
    p.add_argument("--ply-column", default="ply")
    p.add_argument("--min-ply", type=int, default=10, help="skip positions before this ply")

    s = sub.add_parser("score", help="score players on the positions")
    s.add_argument("--positions", required=True)
    s.add_argument("--out", required=True, help="results folder")
    s.add_argument("--players", nargs="+", required=True, help="player specs, as in match_runner")
    s.add_argument("--every", type=int, default=1, help="with ckpts:, keep every Kth checkpoint")
    s.add_argument("--worst",type=int, default=10, help="worst moves kept per player")
    s.add_argument("--simulations", type=int, default=None, help="MCTS simulations (default: config, else 100)")
    s.add_argument("--device", default="cpu", help="cpu or cuda, for network players")

    args = parser.parse_args(argv)
    limit = chess.engine.Limit(nodes=args.nodes)
    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish or find_stockfish())
    engine.configure({"Threads": 1, "Hash": 64})

    try:
        if args.command == "positions":
            make_positions(args, engine, limit)
        else:
            from chesszero.config import load_config
            mcts = load_config().get("mcts") or {}
            match_runner._SETTINGS.update({"simulations": args.simulations or mcts.get("simulations") or 100,
                                           "c_puct": mcts.get("c_puct") or 1.25,
                                           "device": args.device,
                                           "stockfish": args.stockfish})
            score(args, engine, limit)
    finally:
        engine.quit()


if __name__ == "__main__":
    main()