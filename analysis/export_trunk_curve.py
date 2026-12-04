"""The 100% supervised run's learning curve, for "Has the 100% model converged?" in results_figures.ipynb.

Reads the trunk's logs on the shared folder (<paths.runs>/final/condition_100/logs) and writes
results/trunk_curve.csv, one row per checkpoint (every 1% of B):

    fraction            n_eval / B at the checkpoint
    epoch               pass over the 735M human training rows (0-3)
    val_top1            share of validation positions where the network's top move is the human's
    val_policy_loss     cross-entropy on the human move, validation positions (100,000)
    val_value_mse       value-head error on the game result, validation positions
    train_policy_loss   mean training policy loss since the previous checkpoint
    lr                  mean learning rate since the previous checkpoint

    python analysis/export_trunk_curve.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from chesszero.config import load_config


def main():
    logs = Path(load_config()["paths"]["runs"]) / "final" / "condition_100" / "logs"
    ck = [r for r in map(json.loads, (logs / "checkpoints.jsonl").read_text().splitlines()) if "val_top1" in r]
    tr = pd.DataFrame(map(json.loads, (logs / "train.jsonl").read_text().splitlines()))
    rows, prev = [], 0.0
    for r in sorted(ck, key=lambda r: r["fraction"]):
        f = min(r["fraction"], 1.0)
        window = tr[(tr.fraction > prev) & (tr.fraction <= r["fraction"])]
        rows.append({"fraction": round(f, 4), "epoch": r["epoch"], "val_top1": r["val_top1"],
                     "val_policy_loss": round(r["val_policy_loss"], 5), "val_value_mse": round(r["val_value_mse"], 5),
                     "train_policy_loss": round(window.policy_loss.mean(), 5) if len(window) else np.nan,
                     "lr": window.lr.mean() if len(window) else np.nan})
        prev = r["fraction"]
    out = pd.DataFrame(rows).drop_duplicates("fraction", keep="last")
    out.to_csv(ROOT / "results" / "trunk_curve.csv", index=False)
    print(f"{len(out)} checkpoints -> results/trunk_curve.csv")


if __name__ == "__main__":
    main()
