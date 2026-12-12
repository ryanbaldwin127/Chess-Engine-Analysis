# Chess-Engine-Analysis

How much of a fixed compute budget should an AlphaZero-style chess engine spend
learning from human games before switching to self-play? Five conditions spend
0, 25, 50, 75 and 100% of the same budget on human games, then the rest on
self-play.

![How each condition splits the budget](docs/diagrams/conditions.png)

## Documentation

- [Decisions](docs/decisions.md): decisions made during implementation and why
- [References](docs/references.md): papers, tools and data sources, with what each is used for
- [Distributed system](docs/distributed-system.md): how the learner and self-play workers share work across machines, with diagrams, guarantees and measurements
- [Project proposal](docs/proposal.pdf)
- [Method reference v1](docs/method-reference-v1.pdf): the full design, decisions and references
- [System overview diagram](docs/diagrams/system-overview.png): data flow from Lichess games to training and evaluation
- [Component dependencies diagram](docs/diagrams/component-dependencies.png): who owns each part and what it imports
- [File structure](docs/file-structure.md): what each file in the repo is for
- [Trained models and run records](docs/artifacts.md): the final weights, logs and raw results, attached to the `artifacts-v1` release
- [CLAUDE.md](CLAUDE.md): project rules and conventions for Claude Code sessions

## Setup

```bash
/usr/local/python/3.13.5/bin/python3 -m pip install --user -r requirements.txt
```

Use this full path because the default `python3` is a virtualenv that rejects
`--user`. Home directories are shared, so each person only needs to install once.

Run scripts from the repository root with `python -m`, for example
`python -m pytest tests`, so that `chesszero` can be imported.

Stockfish is needed for `chesszero/players.py` and `evaluation/move_analysis.py`.

## Shared disk

The team's shared directory is `/s/bach/a/class/cs435/cs435a/chess-zero`:

| Directory | Contents |
| --- | --- |
| `data/` | Source PGN files and other raw data |
| `checkpoints/` | Model checkpoints |
| `results/` | Match results, tables, and plots |
| `engines/` | Engine binaries: Stockfish 19 is at `engines/stockfish-19/stockfish` |

The directory is shared with the `cs435a` group and must keep `g+rwx`. A default
ACL gives new files created inside it group access automatically. Files brought
in with `mv` or `cp` keep the permissions they had before, which may be private,
so fix them afterwards:

```bash
chmod -R g+rwX /s/bach/a/class/cs435/cs435a/chess-zero/<path>
```

## Machines

Run GPU jobs on the fish machines. `training/scan_gpus.sh` lists them, least-used
GPU first.

## Stages

1. `pipeline/`: chunk, filter, and convert PGN games to Parquet with Spark.
2. `experiments/pilot.py`: measure throughput and set the budget.
3. `training/run_condition.py`: run one condition from `configs/`.
4. `evaluation/`: run matches, Stockfish scoring, puzzles, and opening analysis.
5. `analysis/plots.py`: produce the final plots.

## File formats

To be filled in as the pipeline is written.
