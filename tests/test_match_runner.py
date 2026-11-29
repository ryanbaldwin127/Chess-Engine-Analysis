"""Tests for evaluation/match_runner.py.
Run from the repo root: python -m pytest tests/test_match_runner.py -v
Stockfish tests are skipped if no Stockfish binary is found.
"""

import json

import chess
import numpy as np
import pytest

from evaluation.match_runner import (OPENINGS, expand_specs, fit_elo, game_key, main, make_schedule,
                                     opening_fens, player_info, read_games)
from chesszero.players import find_stockfish


def has_stockfish():
    try:
        find_stockfish()
        return True
    except FileNotFoundError:
        return False


# -------------- openings and schedule --------------

def test_openings_are_legal_and_distinct():
    fens = opening_fens()
    assert len(fens) == len(OPENINGS) == 24
    assert len(set(fens)) == len(fens)
    for fen in fens:
        board = chess.Board(fen)
        assert board.is_valid() and not board.is_game_over()


def test_schedule_round_robin_swaps_colours():
    games = make_schedule(["random", "sf:1", "sf:10"], None, 3)
    assert len(games) == 3 * 3 * 2              # 3 pairs x 3 openings x 2 colours
    assert len({key for key, *_ in games}) == len(games)
    pair = [(w, b) for _, w, b, o in games if o == 0 and {w, b} == {"random", "sf:1"}]
    assert sorted(pair) == sorted([("random", "sf:1"), ("sf:1", "random")])


def test_schedule_gauntlet():
    games = make_schedule(["ckpt:/x/c25/weights/n_eval_000100.pt"], ["random", "sf:1"], 2)
    assert len(games) == 1 * 2 * 2 * 2          # 1 player x 2 anchors x 2 openings x 2 colours
    assert all("ckpt:" in w or "ckpt:" in b for _, w, b, _ in games)


def test_game_key_ignores_listing_order():
    assert game_key("A", "B", 3) == game_key("A", "B", 3)
    assert game_key("A", "B", 3) != game_key("B", "A", 3)          # colours differ
    assert game_key("A", "B", 3).split("|w=")[0] == game_key("B", "A", 3).split("|w=")[0]


def test_player_info_checkpoint():
    name, info = player_info("ckpt:/s/chess-zero/checkpoints/condition_25/weights/n_eval_000500.pt")
    assert name == "condition_25/n_eval_000500"
    assert info["condition"] == 25 and info["n_eval"] == 500


def test_expand_ckpts(tmp_path):
    weights = tmp_path / "condition_50" / "weights"
    weights.mkdir(parents=True)
    for n in range(5):
        (weights / f"n_eval_{n:06d}.pt").touch()
    specs = expand_specs([f"ckpts:{tmp_path / 'condition_50'}"], every=2)
    assert [s.split("_")[-1] for s in specs] == ["000000.pt", "000002.pt", "000004.pt"]


# -------------- Elo fit --------------

def simulate(true_elo, games_per_pair, seed=0):
    rng = np.random.default_rng(seed)
    names = list(true_elo)
    games = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            p = 1 / (1 + 10 ** (-(true_elo[a] - true_elo[b]) / 400))
            for _ in range(games_per_pair):
                games.append((a, b, float(rng.random() < p)))
    return games


def test_fit_recovers_known_ratings():
    true = {"Random": 0, "A": 200, "B": 400, "C": 500}
    games = simulate(true, 2000)
    elo = fit_elo(games, list(true), "Random", prior_draws=0)
    assert elo[0] == 0
    np.testing.assert_allclose(elo, list(true.values()), atol=25)


def test_fit_is_finite_when_one_player_wins_everything():
    games = [("Random", "SF", 0.0)] * 20
    elo = fit_elo(games, ["Random", "SF"], "Random", prior_draws=1.0)
    assert np.isfinite(elo).all() and elo[1] > 300


def test_all_draws_give_equal_ratings():
    elo = fit_elo([("Random", "X", 0.5)] * 10, ["Random", "X"], "Random")
    assert abs(elo[1]) < 1e-6


# -------------- end to end --------------

def test_play_and_rate_random_players(tmp_path, capsys):
    out = tmp_path / "elo"
    main(["play", "--out", str(out), "--players", "random", "material", "--openings", "2",
          "--simulations", "8", "--workers", "1", "--max-plies", "40"])
    games = read_games([out])
    assert len(games) == 4
    # Rerunning skips the games already played.
    main(["play", "--out", str(out), "--players", "random", "material", "--openings", "2",
          "--simulations", "8", "--workers", "1", "--max-plies", "40"])
    assert len(read_games([out])) == 4
    main(["rate", str(out), "--bootstrap", "20"])
    assert (out / "ratings.csv").exists()
    assert json.loads((out / "players.json").read_text())["Material-MCTS"]["kind"] == "material"


@pytest.mark.skipif(not has_stockfish(), reason="Stockfish not found")
def test_stockfish_beats_random(tmp_path):
    out = tmp_path / "elo"
    main(["play", "--out", str(out), "--players", "random", "sf:100", "--openings", "4", "--workers", "2"])
    main(["rate", str(out), "--bootstrap", "20"])
    rows = (out / "ratings.csv").read_text().splitlines()
    assert rows[-1].startswith("Stockfish-nodes100")   # sorted by Elo, strongest last


def test_mixed_stockfish_spec_names():
    assert player_info("sf:1")[0] == "Stockfish-nodes1"
    name, info = player_info("sf:1:50")
    assert name == "Stockfish-nodes1-rand50" and info["random_percent"] == 50
