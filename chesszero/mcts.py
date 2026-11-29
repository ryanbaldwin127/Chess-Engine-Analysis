"""Search: PUCT, Dirichlet noise, temperature, batching.

AlphaZero-style Monte Carlo tree search [AlphaZero]: no random rollouts. Each new
position (leaf) is sent through the network once, which returns a prior over the
legal moves and a value; the value is backed up the path to the root. After the
simulations, the root's visit counts are the improved policy: self-play samples
a move from them early in the game and stores them as the policy target.

Batching. A self-play worker searches many games at once. In each simulation
step, every game descends its own tree to one leaf, the leaves of all games go
through the network in one batch, and each game backs up its own result. One
leaf per game per step needs no virtual loss.

Perspective. Every value is from the point of view of the side to move:
- the network value of a position, and a terminal value (-1 if the side to move
  is checkmated, 0 for a draw);
- a node's edge statistics: W[i] / N[i] is the mean value of move i for the
  side to move at that node.
Backing up negates the value at every step, because the side to move alternates.

Selection (PUCT [PUCT], as used in [AlphaZero]): at a node with total visit
count N_total (including the node's own evaluation), pick the move maximising

    Q(i) + c_puct * P(i) * sqrt(N_total) / (1 + N(i))

where an unvisited move's Q is the node's own network value (first-play urgency,
docs/decisions.md #20).

Rules. The search runs on the game's own board with board.push / board.pop, so
the move stack (and with it repetition detection and the repetition planes)
stays correct. Transposed positions are never merged (CLAUDE.md, Model and search).
A position is terminal on checkmate, stalemate, insufficient material, the
50-move rule, or a threefold repetition; the game loop's move cap is not known
to the search.

Budget. `evals` counts positions actually sent through the network, which is
what self-play adds to n_eval (docs/decisions.md #1), and `last_evals` splits the
last run() call's count by board, so a worker can attribute evaluations to each
game exactly. Terminal positions are free. Each move's search starts from a fresh tree (no reuse), so the cost per
move is at most simulations + 1 evaluations.

Typical self-play use:

    search = BatchedMCTS(NetworkEvaluator(model, device), SearchSettings.from_config(cfg))
    roots = search.run(boards, add_noise=True)
    for board, root in zip(boards, roots):
        indices, probs = root.visit_policy()                  # policy target
        board.push(root.choose_move(temperature=1.0 if board.ply() < 30 else 0.0, rng=rng))
"""

from dataclasses import dataclass

import chess
import numpy as np
import torch

from chesszero.encoding import board_to_planes, legal_moves_and_indices


@dataclass(frozen=True)
class SearchSettings:
    """Search settings, identical in every condition (CLAUDE.md, Experiment rules)."""

    simulations: int = 100        # leaf selections per move, after the root is expanded
    c_puct: float = 1.25          # exploration constant; tune in the pilot
    dirichlet_alpha: float = 0.3  # [AlphaZero], chess
    dirichlet_weight: float = 0.25
    temperature_plies: int = 30   # sample from visit counts for this many plies, then play the most visited

    @classmethod
    def from_config(cls, cfg: dict) -> "SearchSettings":
        """Read the `mcts:` section of a loaded config; missing or null keys keep the defaults above."""
        section = {k: v for k, v in (cfg.get("mcts") or {}).items() if v is not None}
        return cls(**{k: section[k] for k in cls.__dataclass_fields__ if k in section})


def terminal_value(board: chess.Board) -> float | None:
    """Value of a finished position for the side to move, or None if the game goes on."""
    if board.is_checkmate():
        return -1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.halfmove_clock >= 100 or board.is_repetition(3)):
        return 0.0
    return None


class Node:
    """A searched position. Children are created when first visited; None until then."""

    __slots__ = ("moves", "indices", "prior", "value", "N", "W", "children", "terminal")

    def __init__(self, moves=None, indices=None, prior=None, value=0.0, terminal=None):
        self.moves = moves            # legal moves
        self.indices = indices        # their policy indices (0..4671), same order
        self.prior = prior            # network prior over the legal moves, same order
        self.value = value            # network value for the side to move (or the terminal value)
        self.terminal = terminal      # None, or the value of a finished position
        if moves is not None:
            self.N = np.zeros(len(moves), dtype=np.int64)
            self.W = np.zeros(len(moves), dtype=np.float64)
            self.children = [None] * len(moves)

    @classmethod
    def finished(cls, value: float) -> "Node":
        return cls(value=value, terminal=value)

    def select(self, c_puct: float) -> int:
        """Index of the move to follow, by PUCT."""
        n = self.N
        q = np.where(n > 0, self.W / np.maximum(n, 1), self.value)  # unvisited: the node's own value (#20)
        u = c_puct * self.prior * np.sqrt(n.sum() + 1) / (1 + n)
        return int(np.argmax(q + u))

    def add_noise(self, rng: np.random.Generator, alpha: float, weight: float) -> None:
        """Mix Dirichlet noise into the priors. Root only, self-play only, once per move."""
        noise = rng.dirichlet(np.full(len(self.prior), alpha))
        self.prior = (1 - weight) * self.prior + weight * noise

    def visit_policy(self) -> tuple[np.ndarray, np.ndarray]:
        """The policy target: legal-move indices and their visit counts as probabilities."""
        return self.indices, self.N / self.N.sum()

    def root_value(self) -> float:
        """Mean value of the search for the side to move (the network value if nothing was visited)."""
        total = self.N.sum()
        return float(self.W.sum() / total) if total else float(self.value)

    def choose_move(self, temperature: float = 0.0, rng: np.random.Generator | None = None) -> chess.Move:
        """Most visited move (temperature 0), or sample in proportion to N ** (1 / temperature)."""
        if temperature == 0:
            best = np.flatnonzero(self.N == self.N.max())
            return self.moves[int(best[0] if rng is None else rng.choice(best))]
        weights = self.N.astype(np.float64) ** (1.0 / temperature)
        return self.moves[int(rng.choice(len(self.moves), p=weights / weights.sum()))]


class BatchedMCTS:
    """Searches many positions in lockstep, with one batched network call per simulation step.

    `evaluator(boards)` returns, for a list of non-terminal boards, a list of
    (moves, indices, priors) and an array of values for the side to move.
    """

    def __init__(self, evaluator, settings: SearchSettings = SearchSettings(), seed: int | None = None):
        self.evaluator = evaluator
        self.settings = settings
        self.rng = np.random.default_rng(seed)
        self.evals = 0  # positions sent through the network, over this object's lifetime
        self.last_evals = np.zeros(0, dtype=np.int64)  # per board, in the last run() call

    def _evaluate(self, boards) -> list[Node]:
        self.evals += len(boards)  # callers add to last_evals for the boards they send
        expansions, values = self.evaluator(boards)
        return [Node(moves, indices, prior, float(value))
                for (moves, indices, prior), value in zip(expansions, values)]

    def run(self, boards: list[chess.Board], add_noise: bool = False) -> list[Node]:
        """Search each board (none may be finished) and return the roots.

        The boards are pushed and popped during the search and are back in their
        original state afterwards.
        """
        s = self.settings
        if any(terminal_value(b) is not None for b in boards):
            raise ValueError("cannot search a finished position")
        self.last_evals = np.ones(len(boards), dtype=np.int64)  # each root is one evaluation
        roots = self._evaluate(boards)
        if add_noise:
            for root in roots:
                root.add_noise(self.rng, s.dirichlet_alpha, s.dirichlet_weight)

        for _ in range(s.simulations):
            paths, pending = [], []
            for g, (board, root) in enumerate(zip(boards, roots)):
                path, node = [], root
                while True:  # descend to a child that hasn't been created yet, or a finished one
                    i = node.select(s.c_puct)
                    path.append((node, i))
                    board.push(node.moves[i])
                    child = node.children[i]
                    if child is None or child.terminal is not None:
                        break
                    node = child
                paths.append(path)
                if child is None:
                    value = terminal_value(board)
                    if value is None:
                        pending.append(g)
                        continue
                    node.children[i] = child = Node.finished(value)
                self._backup(path, child.value)
                self._pop(board, path)

            if pending:
                self.last_evals[pending] += 1
                for g, leaf in zip(pending, self._evaluate([boards[g] for g in pending])):
                    node, i = paths[g][-1]
                    node.children[i] = leaf
                    self._backup(paths[g], leaf.value)
                    self._pop(boards[g], paths[g])
        return roots

    @staticmethod
    def _backup(path, value: float) -> None:
        """value is for the side to move at the leaf; each edge stores it for the side that chose it."""
        for node, i in reversed(path):
            value = -value
            node.N[i] += 1
            node.W[i] += value

    @staticmethod
    def _pop(board: chess.Board, path) -> None:
        for _ in path:
            board.pop()


# ---------------------------------------------------------------------------
# Evaluators
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class NetworkEvaluator:
    """Priors and values from a ChessNet, in one forward pass per batch of boards."""

    def __init__(self, model: torch.nn.Module, device: str | torch.device = "cpu", bf16: bool = False):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.bf16 = bf16 and self.device.type == "cuda"  # docs/decisions.md #12

    @torch.no_grad()
    def __call__(self, boards):
        legal = [legal_moves_and_indices(b) for b in boards]
        planes = torch.from_numpy(np.stack([board_to_planes(b) for b in boards])).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            logits, values = self.model(planes)
        logits = logits.float().cpu().numpy()
        values = values.float().reshape(-1).cpu().numpy()
        # Softmax over the legal moves only: the same as masking illegal slots to -inf.
        return [(moves, idx, _softmax(row[idx])) for (moves, idx), row in zip(legal, logits)], values


class UniformEvaluator:
    """Uniform priors and value 0: plain search guided only by terminal positions. For tests."""

    def __call__(self, boards):
        out = []
        for b in boards:
            moves, idx = legal_moves_and_indices(b)
            out.append((moves, idx, np.full(len(moves), 1.0 / len(moves))))
        return out, np.zeros(len(boards))


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


class MaterialEvaluator(UniformEvaluator):
    """Uniform priors, value from the material balance. The material-count baseline for the Elo pool."""

    def __init__(self, scale: float = 10.0):
        self.scale = scale  # material difference that maps to tanh(1) ~ 0.76

    def __call__(self, boards):
        out, _ = super().__call__(boards)
        values = []
        for b in boards:
            diff = sum(v * (len(b.pieces(p, b.turn)) - len(b.pieces(p, not b.turn))) for p, v in PIECE_VALUES.items())
            values.append(np.tanh(diff / self.scale))
        return out, np.array(values)
