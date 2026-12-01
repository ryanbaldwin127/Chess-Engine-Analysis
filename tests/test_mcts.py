"""MCTS finds mate-in-1 and mate-in-2, keeps perspectives straight, batches correctly
and counts network evaluations exactly.

Run from the repo root: python -m pytest tests/test_mcts.py -v
"""

import chess
import numpy as np
import pytest
import torch

from chesszero.mcts import (BatchedMCTS, MaterialEvaluator, NetworkEvaluator, SearchSettings,
                            UniformEvaluator, terminal_value)
from chesszero.model import ChessNet, masked_log_softmax

SCHOLAR = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"   # 4. Qxf7#
SCHOLAR_BLACK = chess.Board(SCHOLAR).mirror().fen()                                 # same, Black to mate
BACK_RANK_2 = "r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - - 0 1"                            # 1. Rd8+ Rxd8 2. Rxd8#


def settings(simulations, **kw):
    return SearchSettings(simulations=simulations, **kw)


def mates_in(board, n):
    """First moves that force mate within n moves of the side to move (brute force)."""
    def forced(depth):  # side to move can force mate within `depth` of its own moves
        if depth == 0:
            return False
        for move in list(board.legal_moves):
            board.push(move)
            ok = board.is_checkmate() or (
                not board.is_game_over() and all(_after(reply, depth - 1) for reply in list(board.legal_moves)))
            board.pop()
            if ok:
                return True
        return False

    def _after(reply, depth):
        board.push(reply)
        ok = forced(depth)
        board.pop()
        return ok

    winners = []
    for move in list(board.legal_moves):
        board.push(move)
        if board.is_checkmate() or (n > 1 and not board.is_game_over()
                                    and all(_after(r, n - 1) for r in list(board.legal_moves))):
            winners.append(move)
        board.pop()
    return winners


def best_move(fen, evaluator, simulations):
    board = chess.Board(fen)
    root = BatchedMCTS(evaluator, settings(simulations)).run([board])[0]
    return board, root, root.choose_move()


class CountingEvaluator:
    """Wraps an evaluator and counts the boards it is given."""

    def __init__(self, inner):
        self.inner, self.boards, self.calls = inner, 0, 0

    def __call__(self, boards):
        self.boards += len(boards)
        self.calls += 1
        return self.inner(boards)


@pytest.fixture(scope="module")
def stand_in_net():
    torch.manual_seed(0)
    return ChessNet(residual_blocks=2, filters=32, tower="stand_in")


# --- finding mates ------------------------------------------------------------

@pytest.mark.parametrize("fen", [SCHOLAR, SCHOLAR_BLACK])
def test_mate_in_one_uniform(fen):
    board, root, move = best_move(fen, UniformEvaluator(), 200)
    board.push(move)
    assert board.is_checkmate()


def test_mate_in_one_with_stand_in_network(stand_in_net):
    """An untrained network's priors are arbitrary; the search still finds the mate."""
    board, _, move = best_move(SCHOLAR, NetworkEvaluator(stand_in_net), 400)
    board.push(move)
    assert board.is_checkmate()


QUIET_MATES_2 = ["6k1/8/5K2/8/8/8/8/R7 w - - 0 1", "7k/8/5K2/8/8/8/8/6R1 w - - 0 1"]  # rook endings, no sacrifice


def check_mate_in_two(fen, evaluator, simulations):
    board = chess.Board(fen)
    assert not mates_in(board, 1)
    winners = mates_in(board, 2)
    assert winners
    _, root, move = best_move(fen, evaluator, simulations)
    assert move in winners
    assert root.root_value() > 0.5


def test_mate_in_two_uniform():
    check_mate_in_two(BACK_RANK_2, UniformEvaluator(), 800)


@pytest.mark.parametrize("fen", QUIET_MATES_2 + [chess.Board(f).mirror().fen() for f in QUIET_MATES_2])
def test_mate_in_two_material(fen):
    check_mate_in_two(fen, MaterialEvaluator(), 800)


def test_material_search_finds_a_sacrifice_given_more_simulations():
    """1. Rd8+ gives up a rook, which the material value scores as losing, so 800
    simulations aren't enough (the horizon effect); 3,000 are."""
    check_mate_in_two(BACK_RANK_2, MaterialEvaluator(), 3000)


# --- perspective and sign -----------------------------------------------------

def test_terminal_values():
    mated = chess.Board(SCHOLAR)
    mated.push_san("Qxf7#")
    assert terminal_value(mated) == -1.0                      # bad for the side to move (Black)
    assert terminal_value(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == 0.0   # stalemate
    assert terminal_value(chess.Board("8/8/4k3/8/8/4K3/8/8 w - - 0 1")) == 0.0    # insufficient material
    assert terminal_value(chess.Board()) is None


@pytest.mark.parametrize("fen", [
    "4k3/8/8/8/8/8/3QPPPP/4K3 w - - 0 1",   # White to move, a queen up
    "4k3/3qpppp/8/8/8/8/8/4K3 b - - 0 1",   # Black to move, a queen up
])
def test_winning_side_to_move_sees_positive_values(fen):
    """Network value, backed-up Q and root value all say 'good for the side to move'."""
    board = chess.Board(fen)
    evaluator = MaterialEvaluator()
    _, values = evaluator([board])
    assert values[0] > 0
    root = BatchedMCTS(evaluator, settings(100)).run([board])[0]
    assert root.value > 0
    assert root.root_value() > 0
    best = int(np.argmax(root.N))
    assert root.W[best] / root.N[best] > 0


def test_mating_move_has_q_near_one():
    board = chess.Board(SCHOLAR)
    root = BatchedMCTS(UniformEvaluator(), settings(200)).run([board])[0]
    i = root.moves.index(chess.Move.from_uci("h5f7"))
    assert root.W[i] / root.N[i] == pytest.approx(1.0)


# --- bookkeeping ----------------------------------------------------------------

def test_board_is_restored():
    board = chess.Board(SCHOLAR)
    board.push_san("a3")
    board.push_san("a6")
    before_fen, before_stack = board.fen(), list(board.move_stack)
    BatchedMCTS(UniformEvaluator(), settings(150)).run([board])
    assert board.fen() == before_fen and board.move_stack == before_stack


def test_visit_counts_and_policy():
    root = BatchedMCTS(UniformEvaluator(), settings(120)).run([chess.Board()])[0]
    assert root.N.sum() == 120
    indices, probs = root.visit_policy()
    assert len(indices) == 20 and probs.sum() == pytest.approx(1.0)


def test_eval_count_matches_network_calls():
    """evals counts every position sent to the evaluator; terminal positions are free."""
    for fen, sims in ((chess.STARTING_FEN, 64), (SCHOLAR, 200)):
        counter = CountingEvaluator(UniformEvaluator())
        search = BatchedMCTS(counter, settings(sims))
        search.run([chess.Board(fen)])
        assert search.evals == counter.boards
        assert counter.calls == sims + 1 or fen == SCHOLAR    # one batch per step, plus the root
        assert search.evals <= sims + 1
    assert search.evals < 200 + 1   # in the mate position, revisiting the mate costs nothing


def test_evals_per_board_add_up():
    counter = CountingEvaluator(UniformEvaluator())
    search = BatchedMCTS(counter, settings(50))
    boards = [chess.Board(), chess.Board(SCHOLAR), chess.Board(BACK_RANK_2)]
    search.run(boards)
    assert search.last_evals.sum() == search.evals == counter.boards
    assert search.last_evals[0] == 51                 # no terminal positions reachable from the start
    assert search.last_evals[1] < 51                  # revisiting the mate costs nothing
    search.run(boards[:1])
    assert search.last_evals.tolist() == [51] and search.evals == counter.boards


def test_batched_equals_one_at_a_time():
    fens = [chess.STARTING_FEN, SCHOLAR, BACK_RANK_2, SCHOLAR_BLACK]
    together = BatchedMCTS(MaterialEvaluator(), settings(60)).run([chess.Board(f) for f in fens])
    for fen, root in zip(fens, together):
        alone = BatchedMCTS(MaterialEvaluator(), settings(60)).run([chess.Board(fen)])[0]
        assert np.array_equal(root.N, alone.N)
        assert np.allclose(root.W, alone.W)


def test_one_network_call_per_step_for_many_games():
    counter = CountingEvaluator(UniformEvaluator())
    BatchedMCTS(counter, settings(10)).run([chess.Board() for _ in range(16)])
    assert counter.calls == 11 and counter.boards == 16 * 11


def test_finished_position_is_rejected():
    board = chess.Board(SCHOLAR)
    board.push_san("Qxf7#")
    with pytest.raises(ValueError):
        BatchedMCTS(UniformEvaluator(), settings(10)).run([board])


# --- noise and move choice ------------------------------------------------------

def test_noise_only_when_asked():
    clean = BatchedMCTS(UniformEvaluator(), settings(0)).run([chess.Board()])[0]
    noisy = BatchedMCTS(UniformEvaluator(), settings(0), seed=1).run([chess.Board()], add_noise=True)[0]
    assert np.allclose(clean.prior, 1 / 20)
    assert noisy.prior.sum() == pytest.approx(1.0) and not np.allclose(noisy.prior, 1 / 20)
    assert noisy.prior.min() >= 0.75 / 20 - 1e-12             # 75% of the prior is kept


def test_choose_move():
    root = BatchedMCTS(UniformEvaluator(), settings(200)).run([chess.Board(SCHOLAR)])[0]
    assert root.choose_move() == chess.Move.from_uci("h5f7")
    rng = np.random.default_rng(0)
    picks = [root.choose_move(temperature=1.0, rng=rng) for _ in range(2000)]
    share = picks.count(chess.Move.from_uci("h5f7")) / len(picks)
    expected = root.N[root.moves.index(chess.Move.from_uci("h5f7"))] / root.N.sum()
    assert share == pytest.approx(expected, abs=0.03)


# --- network evaluator ------------------------------------------------------------

def test_network_priors_match_masked_softmax(stand_in_net):
    """Softmax over legal moves equals the training loss's masked softmax (CLAUDE.md, legal-move mask)."""
    from chesszero.encoding import board_to_planes, legal_move_mask
    boards = [chess.Board(), chess.Board(SCHOLAR), chess.Board(SCHOLAR_BLACK)]
    expansions, values = NetworkEvaluator(stand_in_net)(boards)
    with torch.no_grad():
        logits, _ = stand_in_net.eval()(torch.from_numpy(np.stack([board_to_planes(b) for b in boards])))
        mask = torch.from_numpy(np.stack([legal_move_mask(b) for b in boards]))
        reference = masked_log_softmax(logits, mask).exp().numpy()
    for (moves, idx, prior), ref, board in zip(expansions, reference, boards):
        assert set(moves) == set(board.legal_moves)
        assert np.allclose(prior, ref[idx], atol=1e-6)
        assert prior.sum() == pytest.approx(1.0)
    assert np.all(np.abs(values) <= 1)


# --- config and player ---------------------------------------------------------------

def test_settings_from_config():
    from chesszero.config import load_config
    s = SearchSettings.from_config(load_config())
    assert (s.c_puct, s.dirichlet_alpha, s.dirichlet_weight, s.temperature_plies) == (1.25, 0.3, 0.25, 30)
    assert SearchSettings.from_config({"mcts": {"simulations": 400}}).simulations == 400


def test_mcts_player_plays_a_full_game():
    """Material-count MCTS against a random player: every move legal, the game ends, MCTS doesn't lose."""
    from chesszero.game import play_game
    from chesszero.players import MCTSPlayer, RandomPlayer
    result = play_game(MCTSPlayer(MaterialEvaluator(), simulations=50), RandomPlayer(seed=0), max_plies=200)
    assert result.plies > 0
    assert result.result in ("1-0", "1/2-1/2")
