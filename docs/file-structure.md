chess-zero/
├── README.md               # setup, how to run each stage, file-format notes
├── requirements.txt
├── .gitignore              # data/, checkpoints/, *.pgn, *.parquet — never commit these
├── configs/
│   ├── base.yaml           # network size, MCTS sims, budget, HDFS paths
│   └── condition_25.yaml   # one small file per condition (0/25/50/75/100)
│
├── chesszero/              # shared library — everyone imports this
│   ├── encoding.py         # board → planes, move ↔ index, legal-move mask
│   ├── model.py            # ResNet with policy + value heads
│   ├── mcts.py             # search (PUCT, Dirichlet noise, temperature, batching)
│   ├── players.py          # Player interface + Random, Stockfish, MCTS players
│   ├── game.py             # play two players, draw rules, move cap, save PGN
│   ├── dataset.py          # PyTorch Dataset streaming Parquet shards from the shared folder
│   ├── budget.py           # network-evaluation counter, phase switch, checkpoint timing
│   ├── schedule.py         # learning rate as a function of n_eval / B (#19, #28)
│   └── storage.py          # shared-folder files: atomic writes, weights files, JSONL logs
│
├── gui/                    # play_server.py + static/index.html: play/watch checkpoints and Stockfish in the browser; play.sh launches it (local or ssh tunnel to a lab machine)
├── pipeline/               # Spark jobs
│   ├── chunk_pgn.py        # split a month's PGN into chunks on HDFS
│   ├── filter_games.py     # header filters + counts after each filter
│   ├── make_rows.py        # games → rows, split by game ID, shuffle, write Parquet
│   └── opening_book.py     # (position, move) counts for the first 10–15 plies
│
├── training/
│   ├── train_supervised.py # supervised learner: human rows until n_eval >= p * B (#28)
│   ├── learner_common.py   # run directory, checkpoints, weights, validation (both learners)
│   ├── launch.py           # start/status/stop a whole run in tmux across the fish machines (#32)
│   ├── selfplay_worker.py  # self-play games with the latest weights -> inbox/ game files (#30)
│   ├── train_selfplay.py   # self-play learner: ingest game files, train, publish weights (#31)
│   ├── run_condition.py    # runs one condition: supervised → switch → self-play → stop at budget
│   └── launch_workers.sh   # start workers on each machine with CUDA_VISIBLE_DEVICES
│
├── evaluation/
│   ├── sanity_checks.py
│   ├── match_runner.py     # round-robin games + Elo
│   ├── move_analysis.py    # Stockfish scoring, best/worst tables (Spark)
│   ├── move_match.py       # reference players' move-matching on the human val rows (#37)
│   ├── extra_matches.py    # outside players (Maia-2, also with our search), more search, policy only, time limits; rated with match_runner (#38)
│   ├── mate_puzzles.py     # sacrifice mates from the Lichess puzzle database, solved vs simulations per player (#27) -> results/puzzles/
│   └── opening_analysis.py # what the final models play from the start vs human games (#39) -> results/openings/
│
├── experiments/
│   ├── pilot.py            # plan a run: machines and hours -> B, workers per condition, forecast (#32)
│   └── scaling_test.py     # 1, 2, 5, 10 machines
│
├── analysis/
│   ├── plots.py            # Elo vs compute, training curves, scaling curves
│   ├── data_stats.py       # summarize the human-game data into results/data_stats_<month>.json
│   ├── pipeline_figures.ipynb  # data-pipeline figures and counts table -> figures/pipeline/
│   ├── system_figures.ipynb    # the training system: machines and files, the final run hour by hour, the self-play loop -> figures/system/
│   ├── mcts_figures.ipynb  # how the search works, noise, temperature, throughput -> figures/mcts/
│   ├── training_curves.ipynb  # a run's validation, losses, self-play games, system metrics -> figures/training/ (pilot; RUN=final gives training_curves_final.ipynb)
│   ├── checkpoint_drift.py # how much the network changes between nearby checkpoints (what staleness costs)
│   ├── staleness_effect.py # how much stale weights change self-play training targets, and whether for the worse -> results/staleness_effect.csv
│   ├── results_figures.ipynb  # Elo and move quality against compute, final results table -> figures/results/
│   ├── match_results.ipynb # all matches in one rating list: standings, head to head, search, game endings
│   ├── export_match_results.py  # match folders on the shared folder -> results/match_*.csv for that notebook
│   ├── export_trunk_curve.py  # the 100% run's validation and training curve -> results/trunk_curve.csv (results_figures.ipynb)
│   ├── puzzles_openings.ipynb  # sacrifice mates vs simulations; the models' openings, named and drawn as boards with where they leave theory (#27, #39) -> figures/results/
│   ├── architecture.ipynb  # our network and its move encoding drawn, next to AlphaZero/Maia-1/Maia-2, how Maia was made, why we beat Maia-2 -> figures/architecture/
│   └── train_demo_net.py   # 10-minute small network for the MCTS figures (not the real learner)
│
├── results/
│   ├── data_stats_2026-10.json  # small summary the pipeline figures read
│   ├── mcts_throughput_2026-11-28.json  # first search benchmark (decisions #26)
│   └── demo_net_2026-11-28.pt / .json   # demonstration network for the MCTS figures
│
├── figures/                # figures for the write-up, one folder per section
│   └── pipeline/           # PDF + PNG, and pipeline_counts.tex
│
└── tests/
    ├── test_encoding.py    # input planes; round-trip every legal move; mask support
    ├── test_dataset.py     # every row once per pass; rows encode like the live game
    ├── test_budget.py      # phases in order, aligned checkpoints, exact resume and branching
    ├── test_mcts.py        # finds mate-in-1/2 with the stand-in network
    └── test_game.py