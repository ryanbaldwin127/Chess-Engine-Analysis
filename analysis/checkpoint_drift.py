"""How much does a network change between nearby checkpoints? A measure of what weight staleness costs.

Self-play workers play with weights that are minutes old (training_curves.ipynb, section 4). This compares
checkpoints 1 and 10 checkpoint intervals apart on human validation positions, with no search:
top-1 agreement of the policies, mean KL divergence between them, and mean absolute change in the value.

    python analysis/checkpoint_drift.py [--run final] [--positions 2000] [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess
import numpy as np
import pyarrow.parquet as pq
import torch

from chesszero.config import load_config
from chesszero.encoding import board_to_planes, legal_moves_and_indices
from chesszero.storage import load_weights

POINTS = {0: [0.3, 0.6, 0.95], 25: [0.5, 0.95], 50: [0.7, 0.95], 75: [0.85, 0.95], 100: [0.3, 0.95]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="final")
    ap.add_argument("--positions", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config()
    plan = json.loads((ROOT / "results" / f"plan_{a.run}.json").read_text())
    B, step = int(plan["network_evaluations"]), int(plan["checkpoint_every"])
    runs = Path(cfg["paths"]["runs"]) / a.run
    val = sorted((Path(cfg["paths"]["rows"]) / "val").glob("*.parquet"))[1]  # shard 0 is move_match.py's
    boards = [chess.Board(f) for f in pq.read_table(val, columns=["fen"])["fen"].to_pylist()[:a.positions]]
    planes = torch.from_numpy(np.stack([board_to_planes(b) for b in boards])).to(a.device)
    legal = [legal_moves_and_indices(b)[1] for b in boards]

    @torch.no_grad()
    def outputs(path):
        model, _ = load_weights(path, device=a.device)
        logits, values = model.eval()(planes)
        logits, values = logits.float().cpu().numpy(), values.float().reshape(-1).cpu().numpy()
        probs = []
        for row, idx in zip(logits, legal):
            x = np.exp(row[idx] - row[idx].max())
            probs.append(x / x.sum())
        return probs, values

    def compare(a_, b_):
        (pa, va), (pb, vb) = a_, b_
        agree = np.mean([x.argmax() == y.argmax() for x, y in zip(pa, pb)])
        kl = np.mean([np.sum(x * (np.log(x + 1e-12) - np.log(y + 1e-12))) for x, y in zip(pa, pb)])
        return agree, kl, np.mean(np.abs(va - vb))

    def ckpt(c, n):
        return runs / f"condition_{c}" / "weights" / f"n_eval_{n:015d}.pt"

    print(f"run {a.run}: {len(boards)} validation positions ({val.name}); one checkpoint interval = "
          f"{step / B:.0%} of B\n")
    print(f"{'condition':>9} {'at':>5} | {'1 interval: agree':>17} {'KL':>7} {'|dv|':>6} | "
          f"{'10 intervals: agree':>19} {'KL':>7} {'|dv|':>6}")
    for c, points in POINTS.items():
        for f in points:
            n = int(round(f * B / step)) * step
            if not (ckpt(c, n).exists() and ckpt(c, n + step).exists()):
                continue
            here = outputs(ckpt(c, n))
            near = compare(here, outputs(ckpt(c, n + step)))
            far = compare(outputs(ckpt(c, n - 10 * step)), here) if ckpt(c, n - 10 * step).exists() else (np.nan,) * 3
            print(f"{c:>9} {f:>5.0%} | {near[0]:>17.1%} {near[1]:>7.4f} {near[2]:>6.3f} | "
                  f"{far[0]:>19.1%} {far[1]:>7.4f} {far[2]:>6.3f}")


if __name__ == "__main__":
    main()
