"""How much does weight staleness change what the learner trains on?

A self-play position's training target is the visit distribution of a search run with the weights the worker had
loaded, which are some versions behind the learner (docs/distributed-system.md, section 5). This re-searches the
same positions with the learner's network (the checkpoint just before the positions were trained on) and with
networks 1 and 3 checkpoints older, and compares the targets. Weights are only kept at checkpoints (every B/100,
about 140 published versions), so staleness is measured in checkpoints; the self-play files' actual staleness, in
versions, is printed next to it.

As a yardstick, the same network is also searched with the Dirichlet root noise that self-play adds on purpose
(weight 0.25, docs/decisions.md #26): a target shift smaller than that is within the variation training already
absorbs.

For each point: KL(current target || other target) on the visit distributions, the share of positions whose most
visited move changes, and KL(current target || current raw policy), the size of the learning signal itself.
Different isn't necessarily worse, so each target's most visited move is also checked against Stockfish's choice
at SF_NODES nodes ([Stockfish]; evaluation only, never a training label): if stale targets agree with Stockfish as
often as current ones, staleness changes the targets without making them worse.

    python analysis/staleness_effect.py [--positions 300] [--device cpu]    # -> results/staleness_effect.csv
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess
import chess.engine
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from chesszero.config import load_config
from chesszero.mcts import BatchedMCTS, NetworkEvaluator, SearchSettings
from chesszero.storage import load_weights

POINTS = {0: [0.03, 0.1, 0.2, 0.4, 0.7, 0.95], 25: [0.4, 0.95], 75: [0.9, 0.95]}  # share of B
LAGS = [1, 3]  # checkpoints behind
SF_NODES = 50_000
EPS = 1e-3     # added to visit shares before the KL, so unvisited moves don't give infinities


def kl(p, q):
    p, q = p + EPS, q + EPS
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="final")
    ap.add_argument("--positions", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    cfg = load_config()
    runs = Path(cfg["paths"]["runs"]) / a.run
    engine = chess.engine.SimpleEngine.popen_uci(cfg["paths"]["stockfish"])
    engine.configure({"Threads": 1})
    plan = json.loads((ROOT / "results" / f"plan_{a.run}.json").read_text())
    B, step = int(plan["network_evaluations"]), int(plan["checkpoint_every"])
    settings = SearchSettings(simulations=100, c_puct=1.25)
    rng = np.random.default_rng(0)
    rows = []
    for c, points in POINTS.items():
        run = runs / f"condition_{c}"
        ingest = [json.loads(line) for line in open(run / "logs" / "ingest.jsonl")]
        ckpts = {r["checkpoint_target"]: r for r in map(json.loads, open(run / "logs" / "checkpoints.jsonl"))}
        for f in points:
            n = int(round(f * B / step)) * step
            if n - max(LAGS) * step not in ckpts or n not in ckpts:
                continue
            # positions the learner trained on right after checkpoint n: files ingested in (n, n + step]
            window = [r for r in ingest if r["counted"] and n < r["n_eval"] <= n + step]
            versions_per_ckpt = ckpts[n]["version"] - ckpts[n - step]["version"]
            stale = np.median([(r["staleness_min"] + r["staleness_max"]) / 2 for r in window])
            fens = []
            for r in rng.choice(window, size=min(10, len(window)), replace=False):
                t = pq.read_table(run / "inbox" / r["file"], columns=["fen"])["fen"].to_pylist()
                fens += list(rng.choice(t, size=a.positions // 10, replace=False))
            boards = [chess.Board(x) for x in fens]
            best = [engine.play(b, chess.engine.Limit(nodes=SF_NODES)).move for b in boards]

            def net(m):
                path = run / "weights" / f"n_eval_{m:015d}.pt"
                return NetworkEvaluator(load_weights(path, device=a.device)[0], a.device, bf16=False)

            def targets(evaluator, noise=False):
                search = BatchedMCTS(evaluator, settings, seed=1)
                roots = search.run(boards, add_noise=noise)
                return [r.N / r.N.sum() for r in roots], [r.moves for r in roots]

            current = net(n)
            cur, moves = targets(current)
            policy = [p for _, _, p in current(boards)[0]]
            signal = np.mean([kl(t, p) for t, p in zip(cur, policy)])

            def agrees(shares):
                return np.mean([m[int(t.argmax())] == b for t, m, b in zip(shares, moves, best)])

            others = {"current": cur, "noise": targets(current, noise=True)[0]}
            for k in LAGS:
                others[f"{k} behind"] = targets(net(n - k * step))[0]
            for name, other in others.items():
                rows.append({"condition": c, "at": f, "compare": name,
                             "versions_behind": int(name[0]) * versions_per_ckpt if "behind" in name else 0,
                             "actual_staleness_median": stale, "positions": len(boards),
                             "target_kl": np.mean([kl(x, y) for x, y in zip(cur, other)]),
                             "best_move_changed": np.mean([x.argmax() != y.argmax() for x, y in zip(cur, other)]),
                             "matches_stockfish": agrees(other), "signal_kl": signal})
                r = rows[-1]
                print(f"cond {c:>2} at {f:4.0%} (files {stale:4.0f} versions stale, {versions_per_ckpt} per ckpt) "
                      f"{name:>9}: target KL {r['target_kl']:.3f}, best move changed {r['best_move_changed']:5.1%}, "
                      f"top move = Stockfish's {r['matches_stockfish']:5.1%}"
                      f"  | learning signal KL {signal:.3f}", flush=True)
    engine.quit()
    out = ROOT / "results" / "staleness_effect.csv"
    pd.DataFrame(rows).round(4).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
