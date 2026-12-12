# Trained models and run records

The trained networks, training logs and raw evaluation records are too large for git. They are attached to the
GitHub release **`artifacts-v1`** as `chess-zero-artifacts-v1.tar` (about 820 MB). Unpack it in the repository root:

```bash
tar -xf chess-zero-artifacts-v1.tar      # creates archive/
```

Then point the code at it by setting `paths.runs: archive/runs` in `configs/base.yaml`, and run scripts from the
repository root. `archive/` is in `.gitignore`.

## What is included

| Path | Contents |
|---|---|
| `archive/runs/final/condition_<p>/weights/` | Network weights (about 10 MB each) for every checkpoint used in the report: the Elo tournament and the move-quality curves. `n_eval_000008100000000.pt` is the final model at the full budget B = 8.1 × 10⁹. 57 files across the five conditions |
| `archive/runs/final/condition_<p>/checkpoints/` | The final full learner state (weights, optimizer, step counters), to continue training |
| `archive/runs/final/condition_<p>/logs/` | Learner and worker logs, `train.jsonl`, `ingest.jsonl`, `checkpoints.jsonl`. Read by `analysis/system_figures.ipynb`, `analysis/training_curves_final.ipynb` and `analysis/staleness_effect.py` |
| `archive/runs/final/condition_<p>/inbox/` | One self-play game file per condition, as an example of the format (`training/selfplay_worker.py`) |
| `archive/runs/pilot/condition_<p>/` | The pilot run's final weights and logs (budget 1.2 × 10⁸) |
| `archive/results_raw/` | Raw match records for every tournament (`elo/`), and per-position move analysis (`move_analysis/`). The summaries in `results/` are built from these |
| `archive/data/openings/` | The Lichess opening names [LichessOpenings], CC0 |
| `archive/data/sha256sums.txt` | Checksums of the Lichess download, to verify a fresh copy |
| `archive/engines/stockfish-19/` | Stockfish version and checksum notes (not the binary) |

Condition 25, 50 and 75 directories start at their branch point; earlier checkpoints are the trunk's
(`condition_100`).

## Loading a model

```python
from chesszero.storage import load_weights
from chesszero.mcts import BatchedMCTS, NetworkEvaluator, SearchSettings

model, info = load_weights("archive/runs/final/condition_100/weights/n_eval_000008100000000.pt")
search = BatchedMCTS(NetworkEvaluator(model, "cpu"), SearchSettings(simulations=100, c_puct=1.25))
```

To play the models in a browser: `python -m gui.play_server --runs archive/runs` (see `gui/play_server.py`).

## Not included, and how to rebuild it

- **Training rows (40 GB) and filtered games (20 GB):** download the October 2026 standard rated file from the
  Lichess open database [Lichess], check it against `archive/data/sha256sums.txt`, then run `pipeline/chunk_pgn.py`
  and `bash pipeline/run_month.sh all` (see `docs/decisions.md` #9–#11).
- **Self-play game files (16 GB):** not kept. Only one example file per condition is included, so
  `analysis/staleness_effect.py`, which re-searches positions from these files, cannot be rerun as is.
- **Intermediate weights not used in the report** (one every B/100), and the `fbtest` run.
- **Lichess puzzle database:** public from the Lichess open database; the 327 puzzles we used are in
  `results/puzzles/puzzle_set.csv`.
- **Stockfish 19 binary:** download from stockfishchess.org [Stockfish] and set `paths.stockfish`.
