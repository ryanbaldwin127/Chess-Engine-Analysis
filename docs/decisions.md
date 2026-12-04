# Decisions

A running record of project decisions and the reasoning behind them, for the final
write-up. Add an entry whenever a decision affects the experiment, the data, or how
results should be read. Don't rewrite old entries: if a decision changes, add a new
entry and mark the old one as superseded.

Each entry has a date, a status (decided, open or superseded), the decision, why we
made it, and the alternatives we considered. Sources are cited by key, like [Maia],
from [references.md](references.md).

## Index

| # | Decision | Status |
|---|---|---|
| 1 | [Measure compute in network evaluations](#1-measure-compute-in-network-evaluations) | Decided |
| 2 | [Train the value head on the game result in both phases](#2-train-the-value-head-on-the-game-result-in-both-phases) | Decided |
| 3 | [No Stockfish labels in training](#3-no-stockfish-labels-in-training) | Decided |
| 4 | [Self-play starts from the standard opening position](#4-self-play-starts-from-the-standard-opening-position) | Decided |
| 5 | [Split train and validation by game, not by position](#5-split-train-and-validation-by-game-not-by-position) | Decided |
| 6 | [Run GPU work on the fish machines](#6-run-gpu-work-on-the-fish-machines) | Decided |
| 7 | [Hand off files through the shared folder, not HDFS](#7-hand-off-files-through-the-shared-folder-not-hdfs) | Decided |
| 8 | [Use the October 2026 Lichess month, split into 100,000-game chunks](#8-use-the-october-2026-lichess-month-split-into-100000-game-chunks) | Decided |
| 9 | [Game filter thresholds](#9-game-filter-thresholds) | Decided |
| 10 | [Drop positions played with under 30 seconds on the clock](#10-drop-positions-played-with-under-30-seconds-on-the-clock) | Decided |
| 11 | [Which time controls go into the training rows](#11-which-time-controls-go-into-the-training-rows) | Open (after the pilot) |
| 12 | [bf16 mixed precision on the GPU](#12-bf16-mixed-precision-on-the-gpu) | Implemented (confirm in the pilot) |
| 13 | [Repetition-count input planes](#13-repetition-count-input-planes) | Decided |
| 14 | [Squeeze-and-excitation residual blocks](#14-squeeze-and-excitation-residual-blocks) | Open |
| 15 | [Training batch size](#15-training-batch-size) | Open |
| 16 | [Screen design choices on a small network](#16-screen-design-choices-on-a-small-network) | Open |
| 17 | [Self-play draw rate and the value signal](#17-self-play-draw-rate-and-the-value-signal) | Open |
| 18 | [Keep the simulation count fixed](#18-keep-the-simulation-count-fixed) | Open |
| 19 | [Learning-rate schedule](#19-learning-rate-schedule) | Implemented as #28 (values open) |
| 20 | [Starting value for unvisited moves in search](#20-starting-value-for-unvisited-moves-in-search) | Decided |
| 21 | [Use Stockfish 19 from the official release for evaluation](#21-use-stockfish-19-from-the-official-release-for-evaluation) | Decided |
| 22 | [Use a convolutional policy head](#22-use-a-convolutional-policy-head) | Decided |
| 23 | [Supervised row format and how the dataset reads it](#23-supervised-row-format-and-how-the-dataset-reads-it) | Decided |
| 24 | [Branch the conditions from one supervised run](#24-branch-the-conditions-from-one-supervised-run) | Open |
| 25 | [Count self-play evaluations when the learner ingests them](#25-count-self-play-evaluations-when-the-learner-ingests-them) | Decided (ratio value open) |
| 26 | [How the search is implemented](#26-how-the-search-is-implemented) | Decided (c_puct and simulations open) |
| 27 | [Probe: how many simulations a model needs to find a sacrifice](#27-probe-how-many-simulations-a-model-needs-to-find-a-sacrifice) | Open (proposed) |
| 28 | [The supervised learner: optimizer, schedule, checkpoints](#28-the-supervised-learner-optimizer-schedule-checkpoints) | Decided (values confirmed in the pilot) |
| 29 | [Network size is fixed, not compute-optimal](#29-network-size-is-fixed-not-compute-optimal) | Open (write-up caveat; optional side run) |
| 30 | [Self-play worker: continuous games, game file format](#30-self-play-worker-continuous-games-game-file-format) | Decided |
| 31 | [Self-play learner: ingest on demand, replay window, starting points](#31-self-play-learner-ingest-on-demand-replay-window-starting-points) | Decided (window size open) |
| 32 | [Planning and launching a run; the proposed final plan](#32-planning-and-launching-a-run-the-proposed-final-plan) | Final run finished Dec 1 (B = 8.1e9, 42.6 h) |
| 33 | [Match runner: schedule, Elo fit, weak Stockfish opponents](#33-match-runner-schedule-elo-fit-weak-stockfish-opponents) | Proposed (Munisa) |
| 34 | [End games on claimable draws and score the 300-ply cap as a draw](#34-end-games-on-claimable-draws-and-score-the-300-ply-cap-as-a-draw) | Decided |
| 35 | [Use distinct node limits for the Stockfish sanity-check ladder](#35-use-distinct-node-limits-for-the-stockfish-sanity-check-ladder) | Decided |
| 36 | [Score move quality with Stockfish on fixed human positions](#36-score-move-quality-with-stockfish-on-fixed-human-positions) | Decided |
| 37 | [Reference points for move-matching](#37-reference-points-for-move-matching) | Decided |
| 38 | [Outside reference players: Maia-2 and a Stockfish node ladder](#38-outside-reference-players-maia-2-and-a-stockfish-node-ladder) | Decided |

---

## 1. Measure compute in network evaluations

- **Date:** planning (method reference v1, Nov 3, 2026)
- **Status:** Decided
- **Decision:** The budget B is counted in network evaluations. Self-play counts every position sent through the network during search. Training counts samples × 3, since a forward and backward pass costs about three forward passes.
- **Why:** The question is how to split a fixed amount of compute, so supervised training and self-play need one shared unit. Wall time depends on which shared machines we get and how busy they are. Game counts aren't comparable either, because a self-play position costs about 35 times more than a supervised sample.
- **Alternatives:** Wall-clock time (not reproducible on shared machines); number of games or gradient steps (ignores the very different cost of each phase).

## 2. Train the value head on the game result in both phases

- **Date:** planning (method reference v1, Nov 3, 2026)
- **Status:** Decided
- **Decision:** The value target is the final game result z (+1, 0, -1 from the side to move's view) in both the supervised and self-play phases.
- **Why:** If self-play blended in the MCTS root value while the supervised phase used z, the two phases would train toward different targets. Differences between conditions could then come from the target rather than from the data source.
- **Alternatives:** Blending z with the root value during self-play, as some AlphaZero reimplementations do.

## 3. No Stockfish labels in training

- **Date:** planning (method reference v1, Nov 3, 2026)
- **Status:** Decided
- **Decision:** Stockfish is used only in evaluation, never to label training data.
- **Why:** Training on Stockfish moves or scores would be distillation from a much stronger engine. That would swamp the human-versus-self-play comparison the project is measuring.
- **Alternatives:** None seriously considered.

## 4. Self-play starts from the standard opening position

- **Date:** planning (method reference v1, Nov 3, 2026)
- **Status:** Decided
- **Decision:** Self-play training games start from the normal starting position. Varied opening positions are used only in evaluation matches.
- **Why:** Opening positions drawn from human games would inject human knowledge into the 0% condition, which is supposed to learn only from self-play. Evaluation still needs varied openings, because greedy MCTS is deterministic and would otherwise repeat the same game.
- **Alternatives:** Starting self-play from a human opening book for diversity.

## 5. Split train and validation by game, not by position

- **Date:** planning (method reference v1, Nov 3, 2026)
- **Status:** Decided
- **Decision:** Rows are split 90/10 into train and validation by a hash of the game ID, and we verify that no game ID appears in both.
- **Why:** Positions from the same game are highly correlated. Splitting by position would leak near-copies of training positions into validation and make validation loss look better than it is.
- **Alternatives:** A random split by position.

## 6. Run GPU work on the fish machines

- **Date:** Nov 10, 2026
- **Status:** Decided
- **Decision:** Self-play and training run on the CS department's "fish machines" rather than on our individual clusters. Spark jobs still run on our own clusters.
- **Why:** The professor directed us to them, and they have better GPUs. A scan on Nov 10 found 25 with an NVIDIA RTX 4000 Ada (20 GB) and the course Python environment, all able to write to the shared folder.
- **Alternatives:** Running everything on our own clusters.

## 7. Hand off files through the shared folder, not HDFS

- **Date:** Nov 11, 2026
- **Status:** Decided. This supersedes the HDFS hand-offs in the method reference.
- **Decision:** All hand-offs between people and between machines go through the shared folder `/s/bach/a/class/cs435/cs435a/chess-zero`: data, Parquet shards, weights, checkpoints and self-play games. HDFS is used only inside a Spark job on one person's cluster.
- **Why:** Each team member's Hadoop cluster is private to them, and the fish machines can't reach HDFS. The shared folder is the only storage the whole team and every lab machine can read.
- **Alternatives:** One shared HDFS cluster (we don't have one); copying files between personal clusters (manual and error-prone).

## 8. Use the October 2026 Lichess month, split into 100,000-game chunks

- **Date:** Nov 16, 2026 (Munisa)
- **Status:** Decided
- **Decision:** The human data is the Lichess standard rated games file for October 2026 (31 GB compressed, about 95.4M games). `pipeline/chunk_pgn.py` splits it into 954 zstd-compressed chunks of 100,000 complete games each, stored in `data/chunks_2026-10/` on the shared folder.
- **Why:** Chunks give Spark many independent units of work, and splitting at `[Event` lines means no game is ever cut in half. Keeping the chunks compressed avoids writing a decompressed copy, which would be several times the 31 GB download. The download matched Lichess's published SHA-256 checksum, and spot checks of the first and last chunks found them complete.
- **Alternatives:** Several months of data (not needed if one month gives enough games after filtering; see #9); uploading the raw file to HDFS and letting Spark split it (a single compressed file can't be split in parallel).

## 9. Game filter thresholds

- **Date:** Nov 19, 2026
- **Status:** Decided, Nov 27, 2026: the proposal below, as written. Implemented in `pipeline/filter_games.py` (written by Munisa, finished by Ryan) with the thresholds in `configs/base.yaml` (`data.filter_min_base_seconds: 300`, `data.filter_min_rating: 1000`).
- **Measured with the final rules** on 30 chunks (3M games): 25.9% kept. Dropped by first failed rule: BOT 0.5%, termination not Normal 32.3%, base under 5 minutes 37.9%, rating under 1000 3.4%. About 24.7M games for the month.
- **Full month (Nov 27, 2026, 4.9 min on Ryan's Spark cluster):** 24,952,027 of 95,395,628 games kept (26.2%), 20 GB in `data/filtered_2026-10/`. Dropped by first failed rule: base under 5 minutes 35,701,703 (37.4%), termination not Normal 30,700,571 (32.2%), rating under 1000 3,546,921 (3.7%), BOT 494,406 (0.5%). Counts in `data/filtered_2026-10/_stats.json`.
- **Question:** The method reference and the code on the `chunk-pgn` branch disagree:

  | Rule | Method reference | `filter_games.py` |
  |---|---|---|
  | Bots | Drop BOT titles | Drop BOT titles |
  | Termination | Normal only | Drops time forfeits only |
  | Time control | Base ≥ 300 s | Base > 300 s |
  | Rating | Both ≥ 1000 | Both ≥ 1200 |

  The system diagram also says "> 300 s", so the team docs disagree with each other.

- **Evidence so far:**
  - On the first and last chunks, abandoned games are 0.4% of kept games in the first chunk and 8.1% in the last. All of them have fewer than 10 plies, and over half have no moves at all. Normal games under 10 plies are below 1%, mostly early resignations.
  - Games with a 5-minute base (300+0 and 300+3) are about 16% of all games.
  - Share of games kept under each option, measured on three chunks (first, middle, last; 295,628 games):

    | Option | Kept | Month estimate |
    |---|---|---|
    | Current code (drop time forfeits, base > 300 s, rating ≥ 1200) | 11.0% | ~10.5M |
    | Normal only, base > 300 s, rating ≥ 1200 | 10.7% | ~10.2M |
    | Normal only, base ≥ 300 s, rating ≥ 1200 | 20.8% | ~19.8M |
    | Normal only, base ≥ 300 s, rating ≥ 1000 (method reference) | 24.8% | ~23.7M |
    | Normal only, base ≥ 180 s, rating ≥ 1200 | 38.5% | ~36.7M |

- **Proposed:** Match the method reference: `Termination` = Normal, base ≥ 300 s, both ratings ≥ 1000.
  - **Normal only:** abandoned games carry almost no moves and would add noise to the policy target. Requiring "Normal" also drops unterminated and rules-infraction games in one check, and costs almost no good games (11.0% to 10.7%).
  - **Generous time and rating thresholds:** the filter output keeps each game's time control and both ratings. A stricter cut can be applied later in `make_rows.py` without re-filtering the month (see #11), while a looser one would mean re-running the filter.
  - **Not below 5 minutes:** 3-minute games would add volume we likely don't need, and they're mostly fast blitz with noisier moves.

## 10. Drop positions played with under 30 seconds on the clock

- **Date:** Nov 19, 2026
- **Status:** Decided. The 30-second cutoff is tentative (`data.min_clock_seconds`). Implemented in `pipeline/make_rows.py` (owner: Ryan, taken over from Munisa).
- **Implementation:** the player to move's clock is the time they had left after their previous move (Lichess's `[%clk]` comment, which includes the increment), or the base time for each side's first move. On a sample of two chunks (20,584 games after the filter and the 10-minute default), the rule removed 10,091 of about 1.36M positions, about 0.7%.
- **Full month (Nov 27, 2026):** 5,359,898 positions removed out of 822,037,031 (0.65%), from the 12,594,706 games with a base of 10 minutes or more. Counts in `data/rows_2026-10/stats.json`.
- **Decision:** When expanding games into training rows, skip any position where the player to move had less than 30 seconds left. The clock comes from the `[%clk h:mm:ss]` comment Lichess records after each move. The rest of the game is still used, and the value target for kept positions is still the final result.
- **Why:** Most of the quality loss in faster games happens in time scrambles, where players make rushed moves and blunders. Dropping those positions removes the worst moves from every time control, including 10-minute games, without throwing away whole games. It also lets us keep 5-minute games if we need the volume (see #11).
- **Alternatives:** Dropping whole fast games (loses the good early and middle-game moves too); no clock filter (keeps time-scramble blunders as policy targets).
- **Notes:**
  - Record how many positions this removes, for the write-up.
  - The value target is unchanged, so a game decided by a time-scramble blunder still labels its earlier positions with that result. That's a known source of noise in z that this rule doesn't fix.
  - Precedent: Maia [Maia], a model trained to predict human moves on Lichess games, discarded moves made with less than 30 seconds left, according to Microsoft Research's write-up of the project. Quote the paper's methods section for the exact rule in the write-up.

## 11. Which time controls go into the training rows

- **Date:** Nov 19, 2026
- **Status:** Open until the pilot sets the budget B. The default is implemented as `data.rows_min_base_seconds: 600` in `configs/base.yaml`, applied in `pipeline/make_rows.py`.
- **Full month with the default (Nov 27, 2026):** of the 24,952,027 filtered games, 12,355,596 (49.5%) have a base under 10 minutes and were left out; 12,594,706 went into rows. That gave 816,677,133 rows (about 65 per game), 40 GB: train 735,064,499 rows from 11,335,375 games, val 81,612,634 rows from 1,259,331 games, no game in both. About 2 hours on Ryan's Spark cluster (10 one-core workers). Adding the 5-minute games would roughly double the rows.
- **Question:** Should the supervised training rows include 5-minute games (300+0, 300+3), or only games with a base of 10 minutes or more?
- **Considerations:**
  - **For leaving 5-minute games out:** players have less time to find good moves, more games are decided by late blunders, and the value target z is noisier. Games of 10 minutes or more still give about 10M games, or roughly 650M positions at a median of about 60 plies.
  - **For including them:** they double the number of games (to about 20M). At 1200+ ratings they're still far stronger than our models are likely to become, and the supervised phase only needs to give a sensible starting policy. #10 already removes the worst time-scramble moves.
  - **Fairness:** every condition with human data uses the same rows, so this choice affects how much human data helps overall, not whether the conditions are comparable. Mention it in the write-up either way.
- **Plan:** Default to games of 10+ minutes. After the pilot, compare the number of supervised samples the 100% condition will use (B / 3) with the positions available. Add the 5-minute games only if the 10+ minute rows would have to be repeated many times. Either way, this is a column filter in `make_rows.py`, so the month doesn't need re-filtering.

---

Entries 12–20 come from reviewing Cam's notes on his Ultimate Tic-Tac-Toe AlphaZero project, which also trained on the fish machines. Each stays open until the code it affects is being written. The recommendation is a starting point for that discussion, not a decision.

## 12. bf16 mixed precision on the GPU

- **Date:** Nov 19, 2026
- **Status:** Open. Revisit when writing `chesszero/model.py` and the training loop. (Nov 28, 2026: implemented in the supervised learner as `training.bf16`, on by default on the GPU; the masked softmax stays float32. Confirm stability in the pilot. See #28.)
- **Question:** Run self-play inference and training under bf16 autocast?
- **Recommendation:** Adopt. The fish machines' RTX 4000 Ada GPUs support bf16, which speeds up both self-play and training. It's standard practice and doesn't affect the comparison between conditions, provided every condition uses it.
- **Check when implementing:** confirm the loss and value outputs stay stable, and keep the softmax over masked moves in float32 if -inf masking misbehaves in bf16.

## 13. Repetition-count input planes

- **Date:** Nov 19, 2026
- **Status:** Decided Nov 24, 2026. Implemented in `chesszero/encoding.py` (planes 12–13). Needs a column from `pipeline/make_rows.py` (owner: Munisa).
- **Question:** Add two input planes marking whether the current position has occurred once or twice before?
- **Decision:** Adopt. Plane 12 is all 1s if the position occurred at least once before in the game, and plane 13 if at least twice.
- **Why:** We encode no move history, so the network can't tell that a move would allow a threefold-repetition draw, even though search and the game result both depend on it. Two constant planes are cheap. AlphaZero's chess input included repetition counts.
- **Supervised rows need a repetition column.** A board rebuilt from a FEN has no move history, so without the column these planes would always be 0 in the supervised phase but not in self-play, and conditions entering self-play would meet inputs they never trained on. `make_rows.py` replays each game anyway, so it adds `repetition_count` per row: the number of earlier occurrences of the position, keyed on the first four FEN fields (pieces, side to move, castling, en passant), which is the same key python-chess's `is_repetition` compares. `dataset.py` passes it to `board_to_planes(board, repetition_count=...)`. `tests/test_encoding.py::test_fen_rebuild_matches_live_board` checks that this reproduces the live board's encoding.
- **Alternatives:** Full 8-position history as in AlphaZero (multiplies the input size; more than this project needs); no repetition information; keep the planes but accept that they're always 0 in supervised data.
- **Related:** the en passant plane (19) is set only when an en passant capture is legal. python-chess sets `board.ep_square` after every double pawn push, but `board.fen()` writes it only when the capture is legal, so encoding the raw square would make a live board and its rebuilt FEN differ.

## 14. Squeeze-and-excitation residual blocks

- **Date:** Nov 19, 2026
- **Status:** Open. Revisit when writing `chesszero/model.py`, and again after the pilot.
- **Question:** Add a squeeze-and-excitation gate (global average pool, small MLP, sigmoid, channel scaling) to each residual block?
- **Recommendation:** Optional. It's cheap and gives each block whole-board context; Leela Chess Zero uses it. Try it if the pilot shows spare GPU time, and keep it only if a fixed-simulation match shows a gain.

## 15. Training batch size

- **Date:** Nov 19, 2026
- **Status:** Open. Revisit in the pilot.
- **Question:** Which batch size should the learner use?
- **Recommendation:** Start at 512. Cam found 512 clearly better than 256 at large network sizes. Our network is smaller, so confirm it in the pilot by checking throughput and validation loss. Use the same batch size in both phases and every condition.

## 16. Screen design choices on a small network

- **Date:** Nov 19, 2026
- **Status:** Open. Revisit when planning the pilot.
- **Question:** Test design choices (like #13 and #14) on a cheap, small network before committing to them in the main runs?
- **Recommendation:** Yes. In Cam's project, a small screening run predicted the large run's result, which made ideas cheap to test. Screening compute is outside the experiment's budget B and should be reported separately in the write-up.

## 17. Self-play draw rate and the value signal

- **Date:** Nov 19, 2026
- **Status:** Open. Measure in the pilot.
- **Problem:** Weak models often shuffle pieces until the 300-ply move cap or a repetition, so many self-play games may be draws. A draw gives z = 0, so if most games are draws, the value head gets almost no signal during self-play.
- **Plan:** Measure the self-play draw rate, and how games end (checkmate, repetition, 50-move rule, move cap), early in the pilot.
- **Ruled out:** Blending the MCTS root value into the value target, which Cam used. It conflicts with #2: blending only in self-play would make the two phases train toward different targets.
- **If the draw rate is high:** any fix must apply identically to every condition and get its own entry here. Options include a different move cap, or adjudicating capped games. Adjudicating by material would add a hand-written chess heuristic, which needs to be weighed against #3 and #4.

## 18. Keep the simulation count fixed

- **Date:** Nov 19, 2026
- **Status:** Open. Revisit when writing `training/selfplay_worker.py`.
- **Question:** Raise simulations per move as training goes on, as Cam did (100 → 400 → 800 → 1600)?
- **Recommendation:** Keep it fixed (about 100, tuned in the pilot). The budget unit already counts the extra cost, but conditions start self-play at different points. A schedule tied to training progress would give each condition different search settings, which breaks "same MCTS settings everywhere".

## 19. Learning-rate schedule

- **Date:** Nov 19, 2026
- **Status:** Open. Revisit when writing the training loop. (Nov 28, 2026: implemented as recommended, see #28.)
- **Question:** Which learning-rate schedule should the learner use?
- **Recommendation:** A simple schedule defined as a function of the budget spent (n_eval / B), identical across conditions. Cam's cosine schedule with decaying warm restarts has several settings that would each need tuning, and is harder to keep identical across five conditions.
- **Open sub-question:** whether the rate should reset when a run switches from supervised training to self-play.
- **Keep from Cam's project:** change the rate once per training iteration, not per gradient step. Stepping per gradient step caused accidental restarts.

## 20. Starting value for unvisited moves in search

- **Date:** Nov 19, 2026
- **Status:** Decided, Nov 28, 2026: the recommendation below. Implemented in `chesszero/mcts.py` (`Node.select`); `tests/test_mcts.py` checks the signs (values, backed-up Q and root value all positive for the winning side to move, both colours).
- **Question:** What value should search assume for a move it hasn't visited yet (first-play urgency, FPU)?
- **Recommendation:** Use the parent node's network value, as in CLAUDE.md, and test that the parent and child values use the same player's perspective. Leela's version (parent value minus a penalty that grows with the prior probability of the moves already visited) suits chess better at scale. Try it only if a match shows search quality is the weak point.
- **Alternatives:** Assuming 0, a draw (spreads visits across moves the network already rates poorly).

---

## 21. Use Stockfish 19 from the official release for evaluation

- **Date:** Nov 20, 2026
- **Status:** Decided.
- **Decision:** Every evaluation uses one shared copy of Stockfish 19, at `engines/stockfish-19/stockfish` on the shared folder (`paths.stockfish` in `configs/base.yaml`). It's the official Linux x86-64 "universal" build, released Sep 5, 2026, tag `sf_19`, and is driven from Python through python-chess's `chess.engine`.
  - The download matched GitHub's published SHA-256 digest (`9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f` for the archive). `VERSION.txt` and `SHA256-binary.txt` in the same folder record the details.
  - On a fish machine (Intel i9-13900K) it searches about 1.1M nodes per second on one thread in Stockfish's built-in benchmark.
- **Why:**
  - One pinned version means every Elo and move-quality number is measured against the same engine.
  - The universal build picks the fastest code path for each CPU, so the same file works on every fish machine.
  - The PyPI `stockfish` package is only a Python wrapper and doesn't include the engine. We'd still need this download, and python-chess already provides the same functionality.
- **Alternatives:** The PyPI wrapper (doesn't include the engine); building from source (slower to set up, with no benefit here).
- **Related, still open:** which node limits make up the Stockfish ladder in the Elo pool. Our models will be far weaker than Stockfish's built-in skill levels, so node limits (e.g. 1, 10, 100, 1000) are the likely way to get weaker opponents. They're also reproducible, which skill levels aren't. Settle this when writing `evaluation/match_runner.py`.

## 22. Use a convolutional policy head

- **Date:** Nov 20, 2026
- **Status:** Decided. Implemented in `chesszero/model.py`.
- **Decision:** The policy head is conv3x3 → batch norm → ReLU → conv1x1 to 73 planes, flattened to 4,672 logits. There's no fully connected layer. The flattening order fixes the move index as `move_plane * 64 + square`, which `chesszero/encoding.py` documents and must follow.
- **Why:** CLAUDE.md asked for a policy head that isn't squeezed to 2 channels before a 4,672-way fully connected layer (from Cam's project [CamUTTT]). But widening that version to 32 channels makes the fully connected layer 32 × 64 × 4,672 ≈ 9.6M weights, almost four times the 2.4M-parameter tower, so the head would dominate the network's size and cost. A convolutional head outputs AlphaZero's 73 move planes on the 8×8 board directly [AlphaZero], with about 157,000 weights, and keeps every square's moves tied to that square, as Leela's convolutional heads do [Lc0]. The whole network is about 2.56M parameters at 8 blocks × 128 filters.
- **Alternatives:** AlphaGo Zero's 2-channel head with a fully connected layer [AlphaGoZero] (about 0.6M weights, but the bottleneck CLAUDE.md warns against); a 32-channel head with a fully connected layer (about 9.6M weights).

## 23. Supervised row format and how the dataset reads it

- **Date:** Nov 24, 2026
- **Status:** Decided. Implemented in `chesszero/dataset.py`, which documents the format. `pipeline/make_rows.py` must write it; `tests/test_dataset.py::game_to_rows` is a reference for one game.
- **Decision:** `make_rows.py` turns the filter's one-row-per-game output (`game_id, white_elo, black_elo, result, time_control, pgn`) into one row per position: `game_id, ply, fen, uci, z, repetition_count, white_elo, black_elo`. `fen` is the position before the move and `uci` the move played. `z` is the game result from the **side to move's** view (+1 win, 0 draw, -1 loss), so it flips sign every ply in a decisive game; the dataset passes it through unchanged. Train and validation go to separate directories of Parquet shards on the shared folder (#5, #7).
- **Reading:** a streaming `IterableDataset`, not an in-memory one. Each pass reads every row once: shards are shuffled by (seed, epoch) and dealt round-robin to DataLoader workers, and rows go through a shuffle buffer (Spark has already shuffled globally). FEN parsing, planes and the legal-move mask are computed at load time (about 200 µs per sample on one core, mostly python-chess parsing the FEN and generating legal moves), so a learner likely needs several DataLoader workers; measure in the pilot.
- **Resuming:** after a restart the learner starts a new pass with a new epoch number rather than skipping into the interrupted one. Some positions from the interrupted pass are seen again and others not at all, which only matters if the supervised phase is short relative to the data. The budget is unaffected, because it counts samples actually trained on (#1).
- **Why:** storing z from the side to move's view matches the value target (CLAUDE.md) and leaves no sign flip in the reader, where a missed flip for Black would silently train the value head on the wrong sign. At hundreds of millions of rows the data doesn't fit in memory, so it has to stream. Exact mid-pass resume with several workers and a shuffle buffer is fiddly and the gain is small.
- **Alternatives:** store the result from White's view and flip it in `dataset.py`; pre-encode planes and masks in Spark (removes the CPU cost but makes shards far larger, since a mask is 4,672 values per row; the fallback if the loader can't keep up); exact mid-pass resume by tracking each worker's position.

## 24. Branch the conditions from one supervised run

- **Date:** Nov 24, 2026
- **Status:** Open. Proposed; settle before the pilot's training runs, since it shapes `training/run_condition.py` and the learning-rate schedule (#19).
- **Question:** Train five separate runs, or one supervised run ("trunk") from 0 to B whose checkpoints at 0.25·B, 0.5·B and 0.75·B each continue as that condition's self-play phase?
- **Recommendation:** Branch. The trunk at B is the 100% condition; the 0% condition is self-play from random weights, as before.
- **Why it's equivalent to separate runs:** a separate 25% run with the same seed, data order and settings would be identical to the trunk up to 0.25·B, because nothing in it knows yet where it will stop. Branching skips recomputing that shared work rather than removing randomness the separate runs would have. This holds only if nothing in supervised training depends on p:
  - the learning-rate schedule is a function of n_eval / B, the same for every condition (#19's recommendation); a schedule that decays to the end of each run's own supervised phase would break the equivalence;
  - every condition reads the same rows in the same order (same dataset seed, #23);
  - no early stopping or other per-run choices.
- **Advantages:**
  - Supervised compute totals 1.0·B instead of 2.5·B (0 + 0.25 + 0.5 + 0.75 + 1).
  - Less noise in the comparison: conditions share the same supervised start, so differences between them come from the switch point, not from one run getting a luckier start (a paired design).
  - Elo-vs-compute curves coincide below each branch point, because the models really are the same there; the trunk's checkpoints serve every condition.
- **Disadvantages:**
  - The wall-time saving is modest: self-play dominates (CLAUDE.md, Planning the budget) and still totals 2.5·B; only the supervised term shrinks, from 2.5·B / (3·R_sup) to 1.0·B / (3·R_sup). The pilot's R_sup and R_sp give the actual hours.
  - One trunk is one draw of luck that every condition from 25% up inherits. With one run per condition we couldn't measure seed variance either way; a second trunk with another seed, if time allows, would.
  - The 75% branch can't start until the trunk reaches 0.75·B. Supervised training is fast relative to self-play, so the 0% and 25% branches would already be running.
- **Bookkeeping if adopted:** each branch starts from the trunk's full checkpoint (weights and optimizer state) and keeps its n_eval, so its count starts at p·B, not 0; checkpoint metadata records the branch point. The write-up states the branching and this equivalence argument, so readers don't take the conditions as independent replicates.
- **Alternatives:** five independent runs with the same seed (equivalent results, 1.5·B more supervised compute); five independent runs with different seeds (independent noise per condition, but with one run each it can't be separated from the effect of p).

## 25. Count self-play evaluations when the learner ingests them

- **Date:** Nov 24, 2026
- **Status:** Decided. Implemented in `chesszero/budget.py`. The value of `budget.train_samples_per_position` is open until the pilot.
- **Decision:**
  - **Counting at ingest:** self-play evaluations count toward B when the learner ingests a game file, not when a worker generates it. Each game file reports the evaluations used to produce it (positions actually sent through the network; cache hits, terminal positions and batch padding are free).
  - **Discarded work:** games that never reach the learner (a worker killed mid-batch, files arriving after the run hits B) are recorded as discarded evaluations and games, reported separately, and not counted in n_eval.
  - **Outside B:** validation passes and evaluation matches don't change the model, so they aren't counted.
  - **Phase guard:** self-play games ingested during the supervised phase raise an error rather than being counted, because phases run in order (#1).
  - **Fixed train-to-data ratio:** in self-play, the learner trains on at most `train_samples_per_position` samples per position ingested, and waits for data when it's ahead. The value is the same in every condition.
  - **Checkpoint intervals:** checkpoints fall at multiples of `budget.checkpoint_every`, the same n_eval values in every condition. B must be a multiple of 4 × `checkpoint_every`, so every switch point (0, 0.25, 0.5, 0.75, 1 × B) is a checkpoint, which branching (#24) needs.
- **Why:**
  - Only the learner keeps state, so counting there keeps the count in one process, and it counts exactly the data that affected the model. The learner's checkpoint must also record which game files it has ingested, so a restart doesn't count a file twice (exactly-once ingest); that belongs in `training/train_selfplay.py`.
  - Without a fixed ratio, the samples trained per fresh position would depend on how many fish machines happened to be free, so conditions run on different numbers of machines would learn differently for reasons unrelated to p.
- **Game file metadata:** besides the games themselves, each self-play file records:
  - the worker's host,
  - the weights version it played with,
  - evaluations used, games and plies,
  - start and end times.

  The learner logs when it ingested each file and the weights version current then. That gives the staleness distribution (how many weight versions behind the data was), ingest lag, and discarded work, which are the measurements that describe the self-play system as a distributed system (asynchronous actors and learner, bounded staleness, exactly-once ingest, backpressure).
- **Alternatives:**
  - Counting at generation, which would need workers to report counts separately and would count work that never affected the model.
  - A synchronous design where all workers play one generation with the same weights and wait at a barrier: no staleness or discarded work, but machines sit idle waiting for the slowest. (Correction, Nov 27, 2026: this entry first called this "AlphaGo Zero-style". AlphaGo Zero actually ran training, evaluation and self-play asynchronously, with an evaluator choosing the network that plays [AlphaGoZero]. The barrier-per-generation loop is the one in the alpha-zero-general reference code [AZGeneral]. See `docs/distributed-system.md`, section 7.)
  - Letting the learner train as fast as it can.

## 26. How the search is implemented

- **Date:** Nov 28, 2026
- **Status:** Decided. Implemented in `chesszero/mcts.py` (Ryan, with Josh's agreement; it replaces the rollout search in `MCTS_Files/`). `mcts.simulations` and `mcts.c_puct` are tuned in the pilot.
- **Decisions:**
  - **No rollouts, no Stockfish in the search.** Each new position is evaluated once by the network (prior and value), as in AlphaZero [AlphaZero]. The earlier version in `MCTS_Files/` used random rollouts and a Stockfish evaluation, which #3 rules out for training; Stockfish stays in evaluation only.
  - **Batching:** a worker searches many games in lockstep; each simulation step takes one leaf per game and sends all leaves through the network in one batch, so no virtual loss is needed.
  - **A fresh tree for every move** (no reuse of the subtree after the move is played). Simpler, and makes the cost of every move at most `simulations + 1` evaluations. Reuse could be added later as a speed-up, identically in every condition.
  - **Terminal positions:** checkmate (−1 for the side to move), stalemate, insufficient material, the 50-move rule and threefold repetition (0). Terminal positions cost no evaluation. The game loop's 300-ply cap isn't known to the search.
  - **Budget counting:** `BatchedMCTS.evals` counts positions sent through the network, which is what each game file will report as its self-play evaluations (#1, #25). A test checks it against the evaluator's actual calls.
  - **c_puct = 1.25, constant,** as a starting value. AlphaZero's pseudocode starts its exploration term at 1.25 and lets it grow slowly with the visit count [AlphaZero]; the growth only matters at far more simulations than our ~100. **Unverified from memory: check the supplementary pseudocode before citing.**
  - **Evaluation play:** `MCTSPlayer` uses no noise and plays the most-visited move.
- **Tests:** mate-in-1 for both colours (uniform priors and an untrained network), mate-in-2 checked against a brute-force solver, signs and perspectives, batched search identical to searching each game alone, one network call per step, exact evaluation counts, the board restored after search, noise only when asked, and the network priors equal to the training loss's masked softmax.
- **Finding:** the material-count baseline needs about 3,000 simulations, not 800, to find a mate-in-2 that starts with a rook sacrifice, because its value function scores the sacrifice as losing (the horizon effect). Quiet mates-in-2 it finds at 800. Relevant when choosing the baseline's simulation count for the Elo pool.
- **Throughput (first measurement, blowfish, Nov 28):** an 8 × 128 residual network, 128 games in lockstep, 100 simulations: about 6,600 evaluations per second per worker process. The GPU is mostly idle: per batch of 128, the network takes about 2 ms, while python-chess's legal-move generation and our encoding take about 9 ms. Throughput adds up almost linearly across processes on one GPU: 4 processes gave about 25,000 evaluations per second in total, 8 about 47,000. So run several self-play workers per machine (the fish machines have 32 cores), leaving cores for other users. A lookup table for move indices would save only about 12%.

## 27. Probe: how many simulations a model needs to find a sacrifice

- **Date:** Nov 28, 2026
- **Status:** Done Dec 3 for the final models (Ryan; Kylie owns the evaluation folder but hadn't started it and didn't answer, so Ryan wrote it with the report due Dec 4). `evaluation/mate_puzzles.py`; results and figure in `analysis/puzzles_openings.ipynb`. Results below, after the plan.
- **Idea:** a value function sees a sacrifice as losing material, so a search guided only by values needs many simulations to see the mate behind it (the horizon effect, #26: the material baseline needs about 3,000 simulations for a mate in two that starts with a rook sacrifice). A good policy fixes this by giving the forcing move a high prior, so the search looks at it early. How few simulations a model needs to find such mates measures whether its policy has learned to look at forcing moves, separately from playing strength. `analysis/mcts_figures.ipynb` (figure `sacrifice_by_simulations`) shows the effect on one position: a hand-made prior that favours checks finds the mate in about 100 simulations.
- **Plan:**
  - A fixed set of positions where the only winning first move gives up material and leads to a forced mate (or a large material gain), checked with a brute-force solver or Stockfish. Source: the Lichess puzzle database [Lichess] (`lichess_db_puzzle.csv.zst`, about 6.2 million puzzles, CC0; checked Nov 28, 2026). Take puzzles whose `Themes` include `sacrifice` and `mateIn2` or `mateIn3` (theme keys from lila's `translation/source/puzzleTheme.xml`), filter by `Popularity` and `NbPlays`, and sample a few hundred across `Rating`. Format: `FEN` is the position *before* the opponent's move and the first move in `Moves` (UCI) is that move; apply it to get the probe position, and the second move is the answer. No need to search our own games for sacrifices.
  - For each model, search each position at 25, 50, 100, 200, 400, 800, 1,600 and 3,200 simulations, without noise, and record whether the most-visited move is the winning one and its share of the visits.
  - Report the share of positions solved at each simulation count, with the material baseline and uniform priors as reference lines, for the pilot model and each condition's final model (and at each checkpoint, if cheap). This could show whether supervised pre-training (which learns human moves, including human sacrifices) or self-play gives a policy that points the search at forcing moves sooner.
- **Cost:** a few hundred positions × 8 simulation counts × at most 3,200 simulations is a few million evaluations per model, minutes on one GPU, and outside the training budget (evaluation, like Elo matches).
- **What was run (Dec 3):** 327 puzzles (`results/puzzles/puzzle_set.csv`): `sacrifice` and `mateIn2` (156) or `mateIn3` (171), Popularity ≥ 80, NbPlays ≥ 1,000, about 19 per 200-point rating band from 1000 to 2800 for each length (only 4 mates in 2 rated 2600+ passed). Solved = the most-visited move is the puzzle's first move (Lichess puzzles have one winning first move). Players: the five final models; Maia-2 rapid at 2000 and 1100 with our search (its move and value heads, as `maia2mcts` in #38); uniform priors with value 0; the material baseline. Simulations 0 (the policy's top move), 25 to 3,200. About 3 minutes per player on blowfish.
- **Results** (share solved, no search / 100 simulations / 3,200): 0% 1 / 2 / 6%; 25% 14 / 33 / 52%; 50% 17 / 43 / 67%; 75% 18 / 49 / 68%; 100% 22 / 51 / 74%; Maia-2 2000 23 / 50 / 71%; Maia-2 1100 22 / 45 / 68%; uniform – / 10 / 62%; material – / 3 / 16% (12% at 25 simulations).
  - **More human data, a policy that finds sacrifices sooner,** in the same order at every simulation count and puzzle-rating band, unlike Elo, where 75% and 100% tie.
  - **The 0% model is worse than uniform priors:** its policy's median prior on the answer is 0.9% (uniform about 3%), and its value calls the sacrifice losing, so the answer gets 5% of the visits at 3,200 simulations, against 46% with uniform priors.
  - **The horizon effect** shows in the material baseline: 12% at 25 simulations, 3% at 100, because a short search sees the material lost but not the mate.
  - **Maia-2 without search** (how Maia plays) finds 23%, like our trunk's policy; with our search it tracks the trunk. Its network can find these mates, but not at a glance.

## 28. The supervised learner: optimizer, schedule, checkpoints

- **Date:** Nov 28, 2026
- **Status:** Decided. Implemented in `training/train_supervised.py`, `chesszero/schedule.py` and `chesszero/storage.py`; tested in `tests/test_train_supervised.py`. The values (learning rate, batch size, warm-up) are starting points the pilot confirms.
- **Decisions:**
  - **Optimizer: AdamW,** peak learning rate 2e-3, weight decay 1e-4 (the L2 term; no dropout). A 10-minute run of a small network with these settings reached 41% move-matching on validation (`results/demo_net_2026-11-28.json`), so they're a working start. AlphaZero used SGD with momentum [AlphaZero]; AdamW needs less tuning, which matters with one pilot.
  - **Schedule (#19):** linear warm-up over the first 1% of B, then cosine decay to 5% of the peak at B, as a function of n_eval / B only. The rate changes every 100 gradient steps, not every step. It doesn't depend on the condition, so it's continuous across the switch to self-play (answering #19's sub-question: no reset), and branching (#24) stays equivalent to separate runs.
  - **Same start everywhere:** weight initialization and data order come from `training.seed`. A test checks that a 25% run's weights at 0.25·B are bit-identical to the trunk's.
  - **Checkpoints:** at every multiple of `checkpoint_every` plus n_eval 0 (the random starting weights, where condition 0's self-play starts and every Elo curve begins). Weights-only files at every checkpoint, for self-play workers and the Elo pool; full state (optimizer and budget) only in `checkpoints/latest.pt` and at the switch points 0, B/4, B/2, 3B/4 and B, which branching needs (CLAUDE.md, Storage). Each checkpoint validates on the first 100,000 validation positions (outside B) and logs `Budget.record()` with the validation numbers to `logs/checkpoints.jsonl`.
  - **Resuming:** from `checkpoints/latest.pt`, with a new pass over the data (#23). SIGINT and SIGTERM save it first, and a run refuses to resume from a directory with a different network, budget or condition.
  - **Run directory:** `<paths.runs>/condition_<p>/{weights,checkpoints,logs}` on the shared folder (`paths.runs` = `checkpoints/`).
- **First measurement (blowfish, Nov 28, stand-in two-layer network, 494k parameters, bf16, 14 loader workers):** about 38,800 samples per second, with the GPU waiting for data 72–75% of the time. With a network this small the loader (python-chess decoding FENs) is the bottleneck; the real network does more GPU work per sample, so the pilot must measure R_sup with it, and try more loader workers (the machines have 32 cores) before considering pre-encoded shards (#23).
- **R_sup with the real network (blowfish, Nov 28, 8 × 128 residual tower, 2.56M parameters, bf16, batch 512, 14 loader workers, 3 minutes):** about **30,000 samples per second** (90,000 network evaluations per second of budget), with the GPU waiting for data only about 1% of the time. The GPU is the bottleneck, so the loader needs no optimization at this network size. Decoding costs about 170 µs per sample on one core (legal-move mask 55, FEN parsing 41, planes 18, per-sample tensor overhead about 48), so 14 workers supply roughly 40,000 samples per second.
- **Alternatives:** SGD with momentum and a step schedule, as in AlphaZero (more tuning); a schedule that decays to the end of each run's own supervised phase (breaks branching, #24); full state at every checkpoint (about three times the space, for no use).

## 29. Network size is fixed, not compute-optimal

- **Date:** Nov 28, 2026
- **Status:** Open. A caveat for the write-up, plus an optional side run if the pilot leaves time.
- **Context:** scaling-law work on language models finds that, for a fixed compute budget, the best results come from choosing model size and training length together, and that a larger model stopped well short of convergence beats a small model trained to convergence [ScalingLaws]. A later study moved the optimum toward smaller models trained on more data [Chinchilla]. For AlphaZero-style agents on Hex, similar laws hold, with a further trade-off between training compute and search compute [ScalingBoardGames].
- **What we do:** one network size (tentatively 8 × 128, about 2.4M parameters) for every condition, chosen for throughput, not as the compute-optimal size for B. That's required for the comparison (CLAUDE.md, Experiment rules: same network everywhere), and it means:
  - Our compute unit is consistent with theirs. A network evaluation costs a fixed number of FLOPs for a fixed network, so counting evaluations is counting FLOPs up to a constant, and the ×3 for training matches their 6N vs 2N per example (#1). For a convolutional network the FLOPs per evaluation are about 2N × 64 rather than 2N, since each convolution weight is applied at all 64 squares, but the 3× training-to-inference ratio is the same.
  - **The caveat:** the best split between supervised training and self-play could depend on model size. A small network may saturate on human data sooner, which would favour switching to self-play earlier, and a larger one may keep gaining from human data for longer. Our result holds for one size.
- **Optional side run:** repeat one or two conditions (say 25% and 75%) with a smaller and a larger network at the same B, on the screening setup of #16, to see whether the ranking changes. Outside B and reported separately.
- **For the write-up (Ryan):** even without the side run, state that [ScalingLaws] implies the best split would likely shift with model size. The result is directly useful to people building chess engines or other personal-scale models that need a similar supervised-then-self-play split. Combined with the finding that a larger model beats a smaller one even short of convergence, it suggests sizing the model to the data and compute available, which ties to a core big-data theme: progress on a problem is often limited by how much data can be collected.
- **Also worth relating in the write-up:** the 100% condition, by its end, has seen B / 3 human samples. If that's a small share of the 735M training rows, our supervised phase is data-rich and compute-limited, the regime [ScalingLaws] describes, rather than repeating data.

## 30. Self-play worker: continuous games, game file format

- **Date:** Nov 28, 2026
- **Status:** Decided. Implemented in `training/selfplay_worker.py`; tested in `tests/test_selfplay_worker.py`.
- **Decisions:**
  - **Continuous games, not fixed batches.** A worker keeps `selfplay.parallel_games` games in lockstep and starts a new game in a slot as soon as one ends, so every network batch stays full. With fixed batches (all games start together, the file is written when the last one ends) the batch shrinks as games finish and the GPU waits for the longest game, often one running to the 300-ply cap.
  - **Weights reload between files,** not between games. Games in flight can therefore span two weight versions, so **every position records the version that searched it**: staleness is measured per position, exactly, rather than per file (docs/distributed-system.md, section 5).
  - **Exact evaluation counts per file.** The search reports evaluations per board (`BatchedMCTS.last_evals`), the worker sums them per game, and a file's `evals` covers its own games only. Games in flight when a worker stops are lost and were never counted (#25).
  - **Game file:** Parquet, one row per position (`fen`, `repetition_count`, `z`, policy indices and visit counts, `root_value`, `weights_version`), with the #25 metadata (host, pid, seed, weight versions, evaluations, games, plies, start and end times, search settings, and per game the result, termination, evaluations and moves) as JSON in the file's schema metadata. The position columns match the supervised rows where they overlap, so the self-play learner decodes them with the same code (`encode_row`), and a test checks that a stored position decodes to exactly the planes the search saw. Moves are kept per game for PGN export (the archive, docs/distributed-system.md section 8).
  - **Names:** `<host>-<pid>-<start time>-<sequence>.parquet`, unique across machines and restarts, written under a temporary name and renamed into `inbox/`.
  - **Seeds differ per worker** (drawn from the OS unless given, and recorded in the file), otherwise workers on the same weights would play identical games.
  - **Stopping:** a `DONE` file in the run directory (written by the self-play learner when B is spent), a signal, or a limit.
  - **Rules:** games start from the standard position (#4) and end as in `chesszero/game.py` (checkmate, stalemate, insufficient material, claimable repetition or 50-move draws), with the 300-ply cap scored as a draw. Noise at the root, temperature 1 for the first 30 plies, then the most-visited move (#26).
  - **One CPU thread per worker** (`torch.set_num_threads(1)`), since several workers share a machine.
- **First measurement (blowfish, Nov 28):** 8 × 128 network after 3 minutes of supervised training, 100 simulations, 128 games per worker, bf16:
  - 1 worker: about **5,400 evaluations per second** (the search-only benchmark in #26 gave 6,600; the rest goes to game bookkeeping such as draw-claim checks and FEN strings).
  - 4 workers on one GPU: about **19,900 per second in total** (about 5,000 each), so close to linear again.
  - 832 games: median 78 plies, about 10,000 evaluations per game (99.6 per position), 98% ended in checkmate (this weak, sampled play rarely reaches the move cap). Files are about 100 bytes per position (0.27 MB per 32 games), so inbox space isn't a concern.
- **Alternatives:** fixed batches (simpler, wasted GPU time at the end of every batch); one file per game (too many small files on NFS, CLAUDE.md); storing planes instead of FENs (about 1,300 bytes per position instead of about 60, and the learner decodes FENs fast enough, #28).

## 31. Self-play learner: ingest on demand, replay window, starting points

- **Date:** Nov 28, 2026
- **Status:** Decided. Implemented in `training/train_selfplay.py` (with `training/learner_common.py`, shared with the supervised learner); tested in `tests/test_train_selfplay.py`. `selfplay.window_positions` and `budget.train_samples_per_position` are set in the pilot.
- **Decisions:**
  - **Ingest on demand.** The learner reads the next inbox file only when the samples the ratio allows are used up, so every file's samples are trained before the next file counts. The first version ingested every waiting file at once; a test caught it jumping n_eval past several checkpoints (and past B) with no training in between. With workers ahead of the learner, that would count budget for data never trained on and break the fixed ratio at the end of a run. Now unread files wait in the inbox, a bounded queue (docs/distributed-system.md, section 5), and the backlog is logged.
  - **Exactly-once:** ingested file names go in the checkpoint, in order. After a crash the learner returns to its last checkpoint and re-ingests later files, which is correct because the budget went back too.
  - **Replay window:** the most recent `selfplay.window_positions` positions (default 500,000), dropped a whole file at a time. Positions are decoded once at ingest: input planes 0-19 are binary, so they're stored as 160 packed bytes plus the 50-move counter, and the legal-move mask is the stored policy indices. Sampling a batch needs no chess work. Batches are drawn uniformly with replacement, as in AlphaZero [AlphaZero-arXiv]. The window isn't saved; after a restart it's rebuilt from the newest ingested files still in the inbox, which is why files must stay until they've aged out of the window.
  - **Targets:** policy = the root's visit distribution, value = z (CLAUDE.md, Experiment rules). The optimizer, learning-rate schedule (a function of n_eval / B), batch size, checkpoints and validation are the supervised learner's (#28), from the same code.
  - **Weights:** a new version every `selfplay.publish_every_steps` steps (default 50) and at every checkpoint.
  - **End of the run:** the checkpoint at B, then a `DONE` file (workers stop when they see it), then files arriving within `selfplay.drain_seconds` are recorded as discarded (#25).
  - **Starting points:** resume from the run's `checkpoints/latest.pt` (including the supervised learner's state after it crossed p·B); branch from the trunk's checkpoint at p·B with `--branch-from` (#24, via `Budget.branch`); or, for condition 0, the shared initial weights. The learner refuses to start while the run is still in the supervised phase, and a file written for another condition is discarded, not counted.
- **First end-to-end run (blowfish, Nov 28):** condition 0 from random weights, B = 2.4M, 2 workers at 25 simulations: 544 games in 17 files, ratio 0.98 against a target of 1.0, all 4 checkpoints, `DONE` written and both workers stopped on it, 2 late files (64 games) recorded as discarded, 22 weight versions, staleness at most 13 versions, median ingest lag 2 s. **Checkpoints land up to one file past their target** (e.g. 671k for the 600k target), because a file's evaluations count when it's ingested; in real runs a file is about 1.3M evaluations (128 games × 10k), a few percent of a B/100 interval. Elo curves use the actual n_eval, and the supervised switch points are unaffected.
- **DataLoader timeout:** on the first launch the learner hung in its start-up validation after a DataLoader worker process died (intermittent; not reproduced in later launches). Both learners now give their DataLoaders a 600 s timeout, so a dead worker raises an error and the learner can be restarted from its checkpoint instead of hanging silently.
- **Alternatives:** ingesting everything available (the bug above); saving the window in the checkpoint (hundreds of MB per save, instead of keeping files in the inbox); sampling recent positions more often than old ones (one more setting to tune and keep equal across conditions).

## 32. Planning and launching a run; the proposed final plan

- **Date:** Nov 28, 2026
- **Status:** Final plan set Nov 29; the final run finished Dec 1 (below). The tools are built (`experiments/pilot.py`, `training/launch.py`, tested in `tests/test_launch.py`).
- **Planner (`experiments/pilot.py`):** from machines and hours to B. The trunk (condition 100, #24) gets one machine and spends B at 3·R_sup evaluations per second, so condition p can start self-play after p·B / (3·R_sup). The other machines run self-play workers, split among conditions 0, 25, 50 and 75 so that all finish together; branched conditions start late, so they get more workers. The unit is the worker, not the machine (a machine can host workers of several conditions), which lets the finish times line up within a few hours; splitting by whole machines left one condition finishing 12 hours early. All times scale with B, so B follows from the hours, rounded to B = 100 × `checkpoint_every`.
- **Launcher (`training/launch.py`):** starts every process of a run at once in detached tmux sessions over SSH (CLAUDE.md, Architecture): the trunk on the first host, workers packed onto the others, each condition's learner on the host of its first worker. Branched learners wait for the trunk's checkpoint at p·B (`selfplay.branch_poll_seconds`) and workers wait for their learner's first weights, so nothing needs starting by hand later. `status` reads the run directories; `stop` sends Ctrl-C so learners save. Run directories are `<paths.runs>/<plan name>/condition_<p>`; settings that differ from `base.yaml` (B, `checkpoint_every`, the ratio, simulations) come from the plan on the command line.
- **Pilot rehearsal (started Nov 28, 22:16):** 3 machines (blowfish for the trunk, barracuda and dorado for 8 workers and 4 learners), B = 1.2 × 10⁸, `checkpoint_every` = 1.2 × 10⁶, ratio 4, 100 simulations; forecast 2.3 hours. Checks the orchestration end to end and measures R_sp with all workers running, before the final plan is fixed.
- **Found and fixed in the pilot (Nov 28):**
  - **Stale NFS handle:** a worker on dorado crashed with `OSError: [Errno 116] Stale file handle` while loading `weights/latest.pt` as the learner on barracuda replaced it (on NFS, replacing a file another machine has open drops the old copy). `storage.load_weights` now reads the whole file into memory first and retries a few times on ESTALE; other errors are still raised.
  - **Ctrl-C killed the learners' DataLoader workers:** `tmux send-keys C-c` reaches the whole process group, so the trunk and one learner crashed with "DataLoader worker exited unexpectedly" instead of saving (they resumed from their last checkpoints). DataLoader workers now ignore SIGINT, and `launch.py stop` sends SIGTERM to the python process only (started with `exec`). Checked with a group-wide SIGINT during loading.
  - The stop and restart itself worked as a rehearsal: every learner resumed from its checkpoint.
- **Waiting workers play for condition 0 (`--fallback-run-dir`):** a branched condition's workers would otherwise sit idle until the trunk reaches p·B, about 17% of the self-play capacity in the final plan. Until their own run has weights they play for condition 0, then switch, dropping their games in flight. The planner models it; with it the 48-hour plan's B rises about 15%.
- **Sharing the machines:** every process runs at `nice` 10, so logged-in users get priority; workers use one CPU thread and learners two. Footprint on the 32-core machines: about 6-8 cores per worker machine (4 workers and their learners), about 13 on the trunk's machine (12 loader workers).
- **Pilot result (finished Nov 29, 01:15):** all five conditions reached B and stopped on their own (`DONE`, workers exited, machines freed); nothing failed after the restart. 3.0 hours in total, including about 20 minutes stopped for the fixes above. Workers ran at a median 4,440 evaluations per second (barracuda 4,650, dorado 4,360), 11% below the planner's assumption, because each machine also runs learners; with that measured value the planner forecast 2.6 hours running time, matching the actual. `experiments/pilot.py` now defaults to R_sp = 17,750 per machine. Train-to-data ratio ended at 3.83-3.94 against a target of 4; staleness at most 58 versions (condition 0), median 14; condition 0 discarded 256 games that arrived after B.
- **What the pilot learned (validation on human games, at B):** condition 0, from random weights with self-play only (7,424 games), rose from 6.8% to 12.5% move-matching and its value error fell steadily, so it learns. Conditions 25, 50 and 75 all moved away from human play once self-play started (move-matching 48.2 -> 44.3%, 50.3 -> 46.8%, 50.8 -> 49.2%), more the longer they self-played; the trunk ended at 51.4%. Condition 0's games are long (145 plies, 36% draws, some at the move cap); the branched conditions' are short and decisive (about 92 plies, 9-12% draws). Strength still needs matches.
- **Games not trained on (pilot):** 1,024 games, about 10.6M search evaluations (2.7-4.3% of each condition's search), never reached training, because workers checked `DONE` only after writing a file and so finished a whole file (about 5 minutes of play) after the budget was spent. Only 2 of those 8 files arrived inside the learner's 60-second drain window and were logged as discarded; the other 6 sit unlogged in the inboxes. None of this costs budget (only trained-on games count, #25), only machine time; all of it is kept on disk. A further 12% of worker-hours were idle at the end because condition 25 finished 20-40 minutes after the others. Figure: `figures/training/pilot_after_budget` (`analysis/training_curves.ipynb`, section 5).
- **Fix (Nov 29):** workers now check `DONE` (and, when playing for condition 0, condition 0's `DONE`) every `selfplay.weights_poll_seconds`, stop within seconds, and write the games they have already finished as a last short file, marked in its metadata with `flush` (`"run done"`, `"signal"`, `"time limit"` or `"fallback done"`); games in flight are dropped as before. A worker stopped by `launch.py stop` also keeps its finished games now. So late files arrive within the drain window and are logged, and almost no play happens after B.
- **Fallback tested live (Nov 29, run `fbtest`):** the pilot never exercised it (every worker reported `fallback_files: 0`), so a short run (3 machines, B = 4 × 10⁷, 20 checkpoints) checked it before the final launch: every branched worker started by playing for condition 0, wrote one file of 128 games there, then switched to its own condition at its learner's current weights. It switches only at a file boundary, so a worker can play up to one file (about 5 minutes) for condition 0 after its own weights appear; negligible against the hours conditions 50 and 75 wait in the final run.
- **Planner games column:** it assumes 84 plies per game; condition 0's games ran 130-190 plies, so its real game count is about half the forecast (7,424 against 12,800). The evaluation counts are right.
- **Proposed final plan (to confirm after the pilot):** 8 machines for 48 hours, finishing by Wednesday Dec 2 so the report (due Friday Dec 4) has time for evaluation matches. With the fallback, the planner gives **B ≈ 1.0 × 10¹⁰** (about 1.06M games for condition 0); without it, **B ≈ 8.7 × 10⁹** (`checkpoint_every` ≈ 8.7 × 10⁷): 9, 8, 7 and 4 workers for conditions 0, 25, 50 and 75; the trunk reaches B after about 27 hours; about 920,000 self-play games for condition 0 and 230,000 for condition 75; the 100% condition sees 2.9 × 10⁹ human samples, about 3.9 passes over the 735M training rows (so the supervised phase repeats data, a point for #29). These numbers used the pre-pilot R_sp of 19,900 per machine.
- **Final plan (Nov 29), `results/plan_final.json`:** `python -m experiments.pilot --machines 8 --hours 44 --save`, with the pilot's measured R_sp (17,750 per machine) and the fallback. **B = 8.1 × 10⁹**, `checkpoint_every` = 8.1 × 10⁷, 100 simulations, ratio 4. Workers 6, 9, 8 and 5 for conditions 0, 25, 50 and 75 (28 on 7 machines); the trunk reaches B after about 25 hours; forecast 44 hours in all. The planner's 48 hours would give B = 8.84 × 10⁹ but leave no slack before Wednesday; the 4-hour margin (8% less B) covers a restart like the pilot's or a slower shared machine. The forecast's game counts assume 84 plies per game; the pilot's condition 0 games ran longer, so expect fewer games there.
- **Smoke test (Nov 29):** the final B and settings on 2 machines (barracuda, dorado) for about 10 minutes, run `smoke`: all 9 processes started, the trunk trained at about 30,900 samples per second (0.5% of B in about 8 minutes, consistent with 25 hours), condition 0's learner ingested its first file, branched workers played for condition 0 while waiting, and `launch.py stop` shut everything down cleanly. The run directory was deleted afterwards.
- **Launched Sun Nov 29, 19:39 MST**, a night early, to have slack if the machines get busier during the week: barracuda (trunk), dorado, flounder, herring, perch, sardine, tarpon, wahoo, all idle with nobody logged in (16 GPUs were free); spares char, swordfish, tuna. `python -m training.launch start results/plan_final.json --hosts barracuda,dorado,flounder,herring,perch,sardine,tarpon,wahoo`. All 33 processes came up. Forecast (MST): condition 25 starts self-play about 01:50 Mon, 50 about 08:10 Mon, 75 about 14:30 Mon; the trunk reaches B about 20:40 Mon; everything done about 15:40 Tue.
- **Final run finished (Tue Dec 1, 14:15 MST), 42.6 hours after launch** (forecast 44): every condition reached B and wrote `DONE` with nothing discarded, and no process failed or was restarted. Workers ran at about 4,650 evaluations per second (the planner assumed 4,440); another user's job on wahoo slowed its workers about 22% for a few hours on Nov 30. Times are MST.

  | Condition | Self-play from (n_eval) | Finished | Games | Plies | Train-to-data ratio |
  |---|---|---|---|---|---|
  | 100 (trunk) | none | Mon Nov 30, 21:44 (26.1 h) | 0 | 0 | |
  | 0 | 0 | Tue Dec 1, 00:13 | 623,616 | 72.3M | 4.00 |
  | 25 | 2.03 × 10⁹ (branched about 02:00 Mon) | Tue Dec 1, 14:07 | 488,960 | 54.5M | 4.00 |
  | 50 | 4.05 × 10⁹ (about 08:40 Mon) | Tue Dec 1, 13:48 | 352,000 | 36.4M | 4.00 |
  | 75 | 6.08 × 10⁹ (15:13 Mon) | Tue Dec 1, 14:15 | 185,600 | 18.2M | 4.00 |

  Final validation move-matching on human games: trunk 53.9%, 75% 46.9%, 50% 45.8%, 25% 45.9%, 0% 27.8%. Disk: the run used 20 GB (inboxes 15.8 GB, weights 3.5 GB). Elo of the checkpoints: `results/elo/final/ratings.csv` on the shared folder (#33); move quality: #36.
- **Disk:** the pilot used about 4 GB at B = 1.2 × 10⁸. Weights files don't grow with B (100 checkpoints of about 10 MB per condition), while inboxes scale with positions, so the final run needs about 20-25 GB. About 108 GB of the roughly 150 GB project space is in use (chunks 43 GB, filtered games 20 GB, rows 40 GB, runs 5.5 GB), which leaves enough room.
- **Starting values the pilot should sanity-check:** ratio 4 samples per position (training is then about 12 of the ~112 evaluations per position, so it hardly changes the number of games); 100 simulations (#18); a replay window of 500,000 positions (#31).
- **Alternatives:** five separate supervised runs (1.5·B more supervised compute, #24); fixed machine assignment per condition (simpler, but uneven finish times); reassigning machines when a condition finishes (better use of the trunk's machine after 27 hours, but more to manage by hand).
- **Possible follow-up, only if the pilot shows conditions still improving at B:** when a condition finishes, its workers (and the trunk's machine, once the trunk is done) join the unfinished condition furthest behind. Worth roughly 8-10% more B in the 48-hour plan (about 130 of 1,500 worker-hours are idle at the end). Not built: the final run should use code the pilot exercised. Halving the simulations (doubling the games) needs no new code and may matter more for condition 0.

## 33. Match runner: schedule, Elo fit, weak Stockfish opponents

- **Date:** Nov 29, 2026 (Munisa)
- **Status:** Proposed. Implemented in `evaluation/match_runner.py`; tested in `tests/test_match_runner.py`.
- **Schedule:** every pair plays every opening twice with the colours swapped, with noise and temperature off (CLAUDE.md, Evaluation). Two modes: a round robin, or a gauntlet (`--anchors`) where each checkpoint plays a fixed reference pool but not the other checkpoints. A full round robin of about 30 checkpoints plus baselines would be about 22,000 games; a gauntlet grows linearly with the number of checkpoints. Games can be split over machines with `--shard I/N` into one shared results folder, and a rerun skips games already played.
- **Openings:** until the opening book exists, 24 common human openings, 6-8 plies deep, hard-coded in the file. `--openings-file` takes one FEN per line, so the opening book can replace them without changing the code. Human openings are allowed here, since they're only used in evaluation (CLAUDE.md, Experiment rules).
- **Elo fit:** written in Python instead of running BayesElo or Ordo, so there is nothing extra to install on the lab machines. It's the same model: maximum likelihood under E = 1 / (1 + 10^(-(R_i - R_j)/400)), with a draw scored as half a win, Random fixed at 0, and one virtual draw per pair that played (as in BayesElo) so that a player who wins every game gets a finite rating. 95% intervals come from 200 bootstrap resamples of the games. The fit recovers known ratings within 25 Elo on simulated games (test).
- **Weak opponents:** Stockfish's node limit can't make it weak enough. It always finishes a minimal search of about 30 nodes, so 1, 10 and 100 nodes played at the same strength in a test round robin (480-486 Elo, overlapping intervals), with no players between Random (0) and Stockfish (about 480). Early checkpoints would fall in that gap. The proposed ladder adds Stockfish at 1 node that plays a random legal move 75%, 50% or 25% of the time (`sf:1:75`, `sf:1:50`, `sf:1:25`).
- **Sanity check** (6 openings, 336 games, Stockfish 16 locally, 50 simulations): Random 0, an untrained 8 × 128 network 24 (-56 to 93), Material-MCTS 157 (87 to 229), sf:1:75 167, sf:1:50 301, sf:1:25 467, sf:1 684, sf:1000 938 (838 to 1017). The ladder comes out in the expected order with no gap above about 220 Elo. Rerun with Stockfish 19 on the lab machines before using the numbers.
- **Pilot round robin (Nov 29, Ryan):** with Stockfish 19 on char, swordfish and tuna (16 processes each, GPU, bf16, 100 simulations), 21 players, 12 openings, 5,040 games in about 2 hours. The players were 14 pilot checkpoints (the trunk at 25/50/75/100% of B, each branch from its switch point to B, condition 0 at 25%, about 50%, about 75% and B; 50% and 75% are missing for condition 0, #32, so 49% and 74% stand in), Random, Material-MCTS, `sf:1:75`, `sf:1:50`, `sf:1:25`, `sf:1` and `sf:1000`. The ladder came out in order: 0, 184, 333, 488, 858, 1327. Elo (95% interval): trunk 947, 1052, 1150, 1177 at 25/50/75/100%; condition 75 at B 1083; condition 50 932 (75%), 909 (B); condition 25 718, 739, 778 (50/75/100%); condition 0 230, 305, 334, 361; Material-MCTS 298. Intervals are about ±50. Every branch is weaker than the trunk at its own switch point (condition 25 by about 230 Elo at 50%, condition 50 by about 120, condition 75 by about 70) and recovers only slowly, while condition 0 keeps climbing. An earlier run with a different runner and only 1.e4 openings gave the same ordering and the same drop. At pilot scale (B = 1.2 × 10⁸), switching to self-play first costs strength; the final run tests whether that persists with about 70 times more budget. Ratings: `results/elo_pilot_ratings.csv`; games on the shared folder in `results/elo/pilot/`.
- **Speed:** the 5,040 games took about 2 hours on 3 machines. Network-against-network games take about 60 seconds each (31 seconds against a baseline), because each process sends one position at a time to the GPU, so 16 processes keep the GPU at 99% with tiny batches. A full round robin of the final run's checkpoints (about 40 networks plus baselines, about 26,000 games with 24 openings) would take about 7 hours on 3 machines, or about 2.5 hours on the 8 run machines once the run ends. Feasible as is; playing many games in lockstep with batched evaluation, as the self-play workers do, would cut that several times.
- **Alternatives:** Stockfish's "Skill Level" (CLAUDE.md prefers node limits for reproducibility); weaker opponents from material-MCTS at fewer simulations (only one more step on the ladder); BayesElo/Ordo (another binary to build and run; the same model).

## 34. End games on claimable draws and score the 300-ply cap as a draw

- **Date:** Nov 21, 2026 (PR #6; recorded Dec 1, 2026)
- **Status:** Decided
- **Decision:** `chesszero/game.py` ends a game on checkmate, stalemate, or as soon as a draw can be claimed (threefold repetition, fifty-move rule), using `board.is_game_over(claim_draw=True)`. A game that reaches 300 plies is stopped and scored as a draw (`termination = "move_cap"`). A player that returns an illegal move raises an error instead of losing. Every player implements `choose_move(board) -> chess.Move`, and Stockfish players are limited by node count, not time, so results are reproducible.
- **Why:** The 300-ply cap comes from the method reference and keeps random or weak players from playing forever; scoring it as a draw treats an unfinished game as neither side winning. Claiming draws right away matches what a sensible player would do and keeps games short. An illegal move always means a bug in a player, so stopping loudly is safer than quietly recording a loss. In the sanity checks (#35), 65% of random-vs-random games (1,302 of 2,000) hit the cap. #17 discusses how often weak self-play games reach the cap.
- **Alternatives:** Adjudicating capped games with a Stockfish evaluation (rejected: Stockfish would decide results, and capped games should be rare between real models). Scoring illegal moves as losses (rejected: hides bugs).

## 35. Use distinct node limits for the Stockfish sanity-check ladder

- **Date:** Nov 24, 2026 (recorded Dec 1, 2026)
- **Status:** Decided
- **Decision:** `evaluation/sanity_checks.py` runs 2,000 random-vs-random games (pass if more than half are draws) and a Stockfish ladder of random < 1 < 100 < 1000 < 10000 nodes. Each level plays the level below it on 20 random 4-ply openings, each played twice with colors swapped (pass if the stronger side scores above 50%). Results are saved to `results/sanity_checks.json`.
- **Why:** These checks have known answers, so they test the game runner and Stockfish setup before any model exists. Random openings are needed because Stockfish at a fixed node count plays the same game every time from the same position. Stockfish 19 searches a minimum of about 21 nodes (depth 2) from the start position, so node limits of 1 and 10 play identically: in the first full run, 10 nodes vs 1 node scored 0.41 over 40 games, with 29 draws. The 10-node level was dropped and 10,000 added. With the new ladder every rung passed (scores 0.99, 0.68, 0.96, 0.99), and random vs random was 85.9% draws.
- **Alternatives:** The 1/10/100/1000 ladder suggested in #21 and CLAUDE.md (rejected: duplicate level). Stockfish skill levels (rejected: CLAUDE.md says to use node limits).
- **Related:** #33 found the same floor with Stockfish 16 (1, 10 and 100 nodes played alike, about 30 nodes minimum). With Stockfish 19 on the lab machines, 1 and 10 still match (21 nodes), but 100 is distinctly stronger (101 nodes searched; it scored 0.68 against 1 node). This partly answers #33's note to rerun with Stockfish 19.

## 36. Score move quality with Stockfish on fixed human positions

- **Date:** Dec 1, 2026
- **Status:** Decided
- **Decision:** `evaluation/move_analysis.py` scores every player on the same 500 positions, sampled once from the human validation rows (skipping the first 10 plies). Stockfish 19 at 100,000 nodes finds the best move in each; a player's centipawn loss is how much worse its move is, capped at 1,000. It reports average loss, best-move rate, mistakes (≥100), blunders (≥300), and only-move finds. Players load through `match_runner.py`'s specs (#33). Checkpoints are scored every 10th file, since each takes about 110 s on a CPU.
- **Why:** CLAUDE.md requires fixed test positions shared by every model. Positions from random play didn't separate players (Stockfish at 1 and 1000 nodes scored 31 vs 34), but human positions did: random 390, material-MCTS 344, Stockfish 1 node 56, Stockfish 1000 nodes 42. The final condition-0 checkpoint scored 126.
Human moves (Lichess 1000+) average 87, between the final condition-0 model and Stockfish.
- **Results (final checkpoint, 8.1B evaluations):** average centipawn loss 32.4 at 75% human data, 34.6 at 100%, 41.7 at 50%, 47.9 at 25% and 124.3 at 0%. Supervised training (condition 100) fell to about 40 within 0.81B evaluations and stayed between 34 and 36 from 2.4B on. Every self-play phase started from the supervised model at 30-33; the 25% and 50% conditions ended worse than their switch point, and 75% ended about where it started. Pure self-play was still improving at the end of the budget. Scoring the same checkpoint twice differed by about 1-2 points, so gaps that small are noise. All checkpoints: `results/move_analysis/all_checkpoints.csv`.
- **Alternatives:** Positions from each model's own games (rejected: not identical across models). Running it in Spark as planned in `file-structure.md` (not done for time; conditions run as parallel processes instead).

## 37. Reference points for move-matching

- **Date:** Nov 29, 2026 (Ryan)
- **Status:** Decided. `evaluation/move_match.py`; results in `results/move_match_baselines.json` and `results/move_match_pilot.json`; drawn as reference lines in `analysis/training_curves.ipynb`, section 1.
- **Why:** the learners log `val_top1`, how often the network's top policy move is the human's move on the validation rows. Without reference points it's unclear what 12% or 50% means, or whether a self-play condition losing a few points is getting worse.
- **Method:** each player picks a move in the first 20,000 rows of the first val shard (Spark shuffled the split globally, so these are a random sample; the pilot networks' raw-policy scores on them match their logged `val_top1` on 100,000 rows within the ±0.7% interval). Player specs are `match_runner.py`'s, plus `policy:FILE` for a network's raw policy, which is what `val_top1` measures. Random is scored by its expected value, the mean of 1 / (legal moves). Searching players see only the FEN, so not the game's earlier moves.
- **Results (top-1, ±0.7% at 95%):** random 6.6%; Material-MCTS 20.6%; Stockfish 19 at 1, 10, 100, 1,000, 10,000 and 100,000 nodes 37.3, 37.3, 38.0, 38.1, 39.6, 40.6%. Pilot networks at B, raw policy: trunk 52.0%, condition 75 49.4%, 50 47.5%, 25 44.9%, 0 12.3%; with 100-simulation search, the trunk 51.7% and condition 0 12.0%.
- **Reading it:** move-matching measures how human-like a policy is, not how strong it is. Stockfish far outplays every network yet matches only about 40% of human moves, and more nodes barely raise it, while the human-trained trunk reaches 52%; Maia found the same gap between engines and human-trained networks [Maia]. So a self-play condition drifting down is not by itself a loss of strength; only matches measure strength (CLAUDE.md). Condition 0, which never sees a human move, is best compared with random (6.6%) and material search (20.6%). Search hardly changes the trunk's match rate (52.0 -> 51.7%).
- **Alternatives:** the learners' own validation with the baselines added (they can't run Stockfish in the training loop, and a separate script keeps the training code unchanged); centipawn loss against Stockfish (a measure of move quality; now in `evaluation/move_analysis.py`, #36).

## 38. Outside reference players: Maia-2 and a Stockfish node ladder

- **Date:** Dec 2, 2026
- **Status:** Decided
- **Decision:** place the final models against players from outside the project, in one rating list with the final round robin (#33). `match_runner rate results/elo/extended results/elo/final results/elo/maia2 results/elo/ladder/g0 ... g5` (shared folder) fits all 15,744 games, Random = 0; copy in `results/elo_extended_ratings.csv`.
  - **Maia-2** ([Maia2]), the released rapid model, plays its most likely move with no search, at rating settings 1100, 1500, 1900 and 2000+ (`evaluation/extra_matches.py`, spec `maia2:R`). Each setting plays nine pool players from material search to Stockfish at 1,000 nodes, and the other settings, on the 12 match openings with both colours (1,008 games).
  - **Stockfish ladder:** node limits doubling from 1,000 to 1,000,000 per move (one thread), played in overlapping round robins of neighbouring rungs (2k/4k/8k, 8k/16k/32k, 32k/64k/128k, 128k/256k/512k, 512k/1M), with 2k and 4k also playing the trunk and the 75% model at B (528 games). Played with `match_runner play` unchanged.
  - **Move-matching** (#37): Maia-2 and every condition's final raw policy on the same 20,000 validation positions (`evaluation/move_match.py`, specs `maia2:R` and `maia2:game`, the latter with each game's real ratings).
- **Results:**
  - Elo: Maia-2 582, 645, 667 and 685 at 1100, 1500, 1900 and 2000+, all close to Stockfish at 1 node (678) and far below our supervised conditions at B (25%: 1009, 50%: 1118, trunk: 1152, 75%: 1156; condition 0: 476). Maia-2 doesn't search and ours search 100 simulations, so this compares the whole player, not the networks.
  - The ladder: 1,165 at 1k nodes, 1,395 at 2k, 1,546 at 4k, 1,689 at 8k, about 1,940 at 32k, about 2,100 from 128k up. The trunk scored 2-2-20 (W-D-L) against 2k nodes and 0-7-17 against 4k; the 75% model 1-6-17 and 0-5-19.
  - Move-matching: trunk 54.9%, Maia-2 51.5% with the real ratings (50.1-51.2% at fixed settings), conditions 75/50/25 47.5/46.4/46.2%, condition 0 27.9% (±0.7%).
- **Reading it:** our best models are far from strong engines: Stockfish at about a second per move on one core (1M nodes) is at least 1,000 Elo above them. That is a lower bound, because strong Stockfish settings draw each other from our balanced openings (23 of 24 games between 512k and 1M ended by repetition), which compresses the top of the ladder. Our trunk predicting human moves better than Maia-2 is partly home advantage: it trained on the same month, filters and time controls as these positions.
- **More search and equal time (Dec 2):** every condition's final model with 400 and 1,600 simulations per move (`deep:SIMS:FILE` in `evaluation/extra_matches.py`; 1,440 games against Stockfish ladder rungs, with Stockfish 1 node at 25% random moves, Maia-2 1500 and Stockfish 1 node added as opponents for the weaker conditions), and the two best with about 1 s per move (`timed:1:FILE`) against Stockfish with 1, 0.1 and 0.01 s per move on one thread (`sftime:SEC`; 240 games). Then the 15 pairs no set had scheduled, so the head-to-head figure has no gaps: Stockfish at 2,000 and 4,000 nodes against conditions 0/25/50, Random, Material-MCTS, Stockfish 1 node and Maia-2 2000+, and Maia-2 2000+ against Random (360 games, `results/elo/fill` and `fill_maia`; every one went to the expected side). All rated in one fit with everything above (17,784 games, 64 players at the time; 19,152 games and 71 players with the no-search set; `results/elo_all_ratings.csv`, notebook `analysis/match_results.ipynb`).
  - Elo at 100 / 400 / 1,600 simulations: 0%: 468 / 489 / 540; 25%: 997 / 1131 / 1136; 50%: 1101 / 1210 / 1296; 75%: 1135 / 1176 / 1302; 100%: 1138 / 1205 / 1350 (intervals about ±35-70; final fit with the no-search games below). At 1,600 simulations the trunk (1350) is level with Stockfish at 2,000 nodes (1342), still below 4,000 (1498).
  - **Search helps the networks trained on human data much more:** +139 to +212 Elo from 100 to 1,600 simulations for conditions 25-100, but +72 for condition 0, which stays below Stockfish at 1 node even with 16× the search. A search can only be as good as the evaluations it combines, and condition 0's value head barely learned to judge positions until late in its run (`training_curves_final.ipynb`).
  - **Equal time:** with about 1 s per move our best models lost every game to Stockfish with 1 s (0-0-24 each) and scored 0.02 against 0.1 s and 0.06-0.08 against 0.01 s. The timed player sets each move's simulation count from its measured speed, so it overshot: 1.0-1.3 s and 660-850 simulations per move on average, recorded with each game (`results/match_timed_search.csv`). Stockfish searches about a million nodes in that second on one core.
- **Why our models beat Maia-2: search, not the network (Dec 2):** every condition's final network playing its policy only (`policy:FILE`, the most likely legal move, as Maia plays), and Maia-2 2000+ with 100 simulations of our MCTS (`maia2mcts:2200:100`: its move head as priors, its value head as the evaluation, checked against `maia2.inference` to within rounding), against each other, Maia-2 as released, material search, Stockfish at 1 node (also 25% random) and 1,000 nodes, and our 75% and 100% models with search (1,512 games, `results/elo/nosearch`).
  - Elo with no search → with 100 simulations: 0% 292 → 468; 25% 650 → 997; 50% 679 → 1101; 75% 679 → 1135; 100% 636 → 1138; Maia-2 2000+ 662 → 1131 (intervals about ±50). Head to head: the trunk's policy 6-8-10 against Maia-2, the 75% policy 11-8-5; Maia-2 with search 7-9-8 against the trunk with search.
  - **Reading it:** without search our human-trained networks and Maia-2 are level, and with the same search they are level again. Our win over Maia-2 in the matches above comes from search, not from network size (Maia-2 is 9× larger), data (it trained on about 3× more positions) or our recipe. Self-play after the supervised phase didn't measurably change the raw policy's strength. Write-up and figures: `analysis/architecture.ipynb`.
- **Alternatives:** Maia-1 and Leela Chess Zero networks ([Maia], [Lc0]) need the lc0 engine built from source, without CUDA on these machines; not done for time. Stockfish's own calibrated strength setting (`UCI_Elo`, time-based, so less reproducible) as anchors; not needed to show the gap. Openings from an engine-testing book with more imbalance would spread the top of the ladder.

## 39. What the final models play from the starting position

- **Date:** Dec 3, 2026
- **Status:** Done (Ryan; in place of Kylie's planned `opening_analysis.py`, which had no written plan). `evaluation/opening_analysis.py`; figure in `analysis/puzzles_openings.ipynb`.
- **Why:** every Elo match starts from one of 12 set openings (#33), so the matches never show what a model plays on its own. Playing the 0% model in the GUI, Ryan saw it open with a- and h-pawn pushes.
- **Method:**
  - First move: each final model's policy at the starting position, exactly, against how often humans play each first move (ply 0 of 40 of the 400 shuffled validation shards: 125,604 games).
  - Move types over the first 10 plies: 2,000 openings sampled from each policy at temperature 1 (also 2), each move sorted as centre pawn (d, e), flank pawn (c, f), wing pawn (a, b, g, h), knight or other, against every human move at those plies.
  - The line each model plays: 100-simulation search from the start, no noise, as in the GUI.
  - Named openings: each sampled opening, each search line and 20,000 random human game starts (all 400 validation shards, since they are shuffled by position) named by the deepest position reached in the Lichess opening list [LichessOpenings], matched by position as Lichess does. Book depth = the ply of that position (at most 10).
- **Results:**
  - **0%:** a nearly flat first move (top 1.d4 at 10%, humans 1.e4 at 65%); 37% of its first 10 plies are wing-pawn moves (humans 7%); its line is 1.d4 a5 2.a3 d5 3.h4 e6. Self-play never learned the opening, where a game's final result says least about any one move.
  - **100%:** matches the human data (1.e4 66%, 1.d4 24%, wing pawns 7%); plays an Italian Game (1.e4 e5 2.Nf3 Nc6 3.Bc4 Nf6 4.d3 Bc5 5.O-O O-O).
  - **25-75%:** 1.e4 still on top (44-58%) and real openings, but wing pawns at 11-14%, about twice the human rate: self-play drifted them partway toward the 0% model's style.
  - **Named openings:** the trunk's top five families match the humans' in order and share (Sicilian 9 vs 10%, Queen's Pawn Game 8 vs 9%, Italian 7 vs 7%, French 6 vs 6%, Caro-Kann 5 vs 6%), with the same book depth (mean 4.8 vs 4.7 plies; 65 vs 64% still in theory at ply 4). The 0% model leaves theory after 1.3 plies on average (1% in theory at ply 4); its openings carry names only because nearly every first move has one (Mieses 1.d3, Polish 1.b4, Saragossa 1.c3, Kádas 1.h4). Branches 2.6-3.2 plies (21-33%); the 50% and 75% models favour the French Defense (36% and 25%).
  - Search lines: 0% Queen's Pawn Game, out of theory after 1.d4; 25% Philidor Defense, Exchange Variation; 50% and 75% French Defense, Exchange Variation (by transposition: 2.Nf3 and 4.d4 for the textbook 2.d4 and 4.Nf3); 100% Italian Game, Giuoco Pianissimo. Figure `opening_boards`: each model's line as arrows on the board, with where it leaves theory.
  - Temperature 2 flattens every model toward the 0% model's spread and adds little.
- **Maia-2 left out:** its training skips the first 10 plies of every game (`first_n_moves: 10` in the released `config.yaml`, engines/maia2 on the shared folder), so its opening moves (1.Nf3 33%, 1.Nc3 24%, 1.Na3 8%) are outside what it was trained on.
