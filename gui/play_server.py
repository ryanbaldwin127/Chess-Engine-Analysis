"""Play chess against trained models (or watch them play each other) in the browser. Stdlib server; see --help.

    python -m gui.play_server --port 8435 --run final        (or: bash gui/play.sh)

Endpoints (JSON; every POST returns the game state, or {"error": ...} with a 4xx/5xx status):
  GET  /                 the page
  GET  /api/opponents    conditions/checkpoints (with pool Elo), baselines, simulation choices
  POST /api/new          {white: spec|null, black: spec|null, fen?}; null = human. spec = {opponent, checkpoint, simulations}
                         (old form {opponent, checkpoint, simulations, colour} still works)
  POST /api/move         {game_id, uci}: a human move; the engine replies only if the other side is human-free
  POST /api/step         {game_id}: the side to move (an engine) plays one move
  POST /api/undo         {game_id}
  POST /api/analyse      {game_id, helper: {condition, checkpoint, simulations}} -> {move, san, value_white, top}
  POST /api/sfeval       {game_id} -> {cp, mate} from White's view (separate Stockfish analysis engine)
State carries last_engine = {move, san, value_white, top[3]} when an MCTS player moved last.
"""
import argparse
import csv
import json
import math
import random
import re
import socket
import threading
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parent.parent
INDEX = Path(__file__).resolve().parent / "static" / "index.html"
CONDITIONS = (0, 25, 50, 75, 100)
SIMULATIONS = (1, 50, 100, 400)
LICHESS = [(-9, 5, 50), (-5, 5, 100), (-1, 5, 150), (3, 5, 200), (7, 5, 300), (11, 8, 400), (16, 13, 500), (20, 22, 1000)]
RATED = (1400, 1600, 1800, 2000, 2200, 2500)
NODE_PLAYERS = ((1, 0), (1000, 0), (1, 25))  # (nodes, % random moves); others only if in ratings.csv
CKPT_RE = re.compile(r"n_eval_(\d{15})\.pt$")


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class SFPlayer:
    """A Stockfish engine with fixed options and limit; `rand` = probability of a random legal move."""

    def __init__(self, path, options, limit, rand=0.0):
        import chess.engine
        self.limit, self.rand = limit, rand
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.engine.configure({"Threads": 1, "Hash": 16, **options})

    def choose_move(self, board):
        if self.rand and random.random() < self.rand:
            return random.choice(list(board.legal_moves))
        return self.engine.play(board, self.limit).move

    def close(self):
        if self.engine:
            self.engine.quit()
            self.engine = None


def load_ratings(run):
    try:
        from chesszero.config import load_config
        f = Path(load_config()["paths"]["shared_disk"]) / "results" / "elo" / run / "ratings.csv"
        with open(f) as fh:
            return {r["player"]: round(float(r["elo"])) for r in csv.DictReader(fh)}
    except (OSError, KeyError, ValueError, ImportError):
        return {}


class Game:
    def __init__(self, board, players, labels):
        self.board, self.players, self.labels = board, players, labels  # dicts keyed by chess.WHITE/BLACK; player None = human
        self.base = 0  # plies that undo may not remove (the engine's opening move)
        self.last_engine = None
        self.lock = threading.Lock()

    def humans(self):
        return [c for c in (chess.WHITE, chess.BLACK) if self.players[c] is None]


class App:
    def __init__(self, runs, run, device="cpu", stockfish=None, elo=None):
        self.runs, self.run, self.device = Path(runs), run, device
        self.stockfish = stockfish  # path or None
        self.elo = elo or {}  # ratings.csv player name -> pool Elo
        self.games = {}
        self.models = OrderedDict()  # checkpoint path -> evaluator (LRU)
        self.sf_players = {}
        self.engine_lock = threading.Lock()  # one engine search / model load at a time
        self.sf_lock = threading.Lock()  # the analysis engine (eval bar) only
        self.sf_eval = None
        self.budget = self._budget()

    # ---- checkpoints -------------------------------------------------
    def _ckpts(self, cond):
        d = self.runs / self.run / f"condition_{cond}" / "weights"
        if not d.is_dir():
            return []
        return sorted(int(m.group(1)) for p in d.glob("n_eval_*.pt") if (m := CKPT_RE.search(p.name)))

    def _budget(self):
        plan = ROOT / "results" / f"plan_{self.run}.json"
        try:
            return int(json.loads(plan.read_text())["network_evaluations"])
        except (OSError, ValueError, KeyError):
            top = self._ckpts(100)
            return top[-1] if top else None

    def _elo_text(self, name):
        return f" (pool Elo {self.elo[name]})" if name in self.elo else ""

    def baselines(self):
        base = [{"id": "random", "kind": "random", "label": "Random" + self._elo_text("Random")},
                {"id": "material", "kind": "material", "label": "Material search" + self._elo_text("Material-MCTS")}]
        if not self.stockfish:
            return base
        for i, (skill, depth, ms) in enumerate(LICHESS, 1):
            approx = f" (\u2248, skill clamped to 0)" if skill < 0 else ""
            base.append({"id": f"lichess{i}", "kind": "stockfish", "label": f"Lichess level {i}{approx}"})
        base += [{"id": f"rated{n}", "kind": "stockfish", "label": f"Stockfish rated {n}"} for n in RATED]
        nodes = list(NODE_PLAYERS)
        for name in self.elo:  # extra node counts that were rated in the round robin
            m = re.fullmatch(r"Stockfish-nodes(\d+)", name)
            if m and (int(m.group(1)), 0) not in nodes:
                nodes.append((int(m.group(1)), 0))
        for n, r in nodes:
            name = f"Stockfish-nodes{n}" + (f"-rand{r}" if r else "")
            what = f"{n} node{'s' if n != 1 else ''}" + (f", {r}% random moves" if r else "")
            base.append({"id": f"nodes{n}r{r}", "kind": "stockfish", "label": f"Stockfish {what}" + self._elo_text(name)})
        return base

    def opponents(self):
        conds = []
        for c in CONDITIONS:
            n = self._ckpts(c)
            if n:
                conds.append({"condition": c, "label": f"{c}% supervised",
                              "checkpoints": [{"n_eval": x, "percent": round(100 * x / self.budget, 1) if self.budget else None,
                                               "elo": self.elo.get(f"condition_{c}/n_eval_{x:015d}")} for x in n]})
        return {"run": self.run, "budget": self.budget, "conditions": conds, "baselines": self.baselines(),
                "simulations": list(SIMULATIONS), "default_simulations": 100, "stockfish": bool(self.stockfish)}

    # ---- players -----------------------------------------------------
    def _stockfish_player(self, bid):
        if not self.stockfish:
            raise ApiError("Stockfish is not available on this server")
        if bid not in self.sf_players:
            import chess.engine
            m, opts, limit, rand = None, {}, None, 0.0
            if m := re.fullmatch(r"lichess([1-8])", bid):
                skill, depth, ms = LICHESS[int(m.group(1)) - 1]
                opts, limit = {"Skill Level": max(skill, 0)}, chess.engine.Limit(depth=depth, time=ms / 1000)
            elif m := re.fullmatch(r"rated(\d+)", bid):
                if int(m.group(1)) not in RATED:
                    raise ApiError("unknown Stockfish option")
                opts = {"UCI_LimitStrength": True, "UCI_Elo": int(m.group(1))}
                limit = chess.engine.Limit(time=1.0)
            elif m := re.fullmatch(r"nodes(\d+)r(\d+)", bid):
                if bid not in {b["id"] for b in self.baselines()}:
                    raise ApiError("unknown Stockfish option")
                limit, rand = chess.engine.Limit(nodes=int(m.group(1))), int(m.group(2)) / 100
            else:
                raise ApiError("unknown Stockfish option")
            self.sf_players[bid] = SFPlayer(self.stockfish, opts, limit, rand)
        return self.sf_players[bid]

    def make_player(self, spec, ckpt, sims):
        """Validate a spec against the published list; returns (player, label)."""
        from chesszero.mcts import MaterialEvaluator, NetworkEvaluator
        from chesszero.players import MCTSPlayer, RandomPlayer
        if not isinstance(spec, dict):
            raise ApiError("opponent must be an object")
        if sims not in SIMULATIONS:
            raise ApiError("simulations must be one of %s" % (SIMULATIONS,))
        kind = spec.get("kind")
        if kind == "random":
            return RandomPlayer(), "Random"
        if kind == "material":
            return MCTSPlayer(MaterialEvaluator(), simulations=sims), f"Material search ({sims} sims)"
        if kind == "stockfish":
            known = {b["id"]: b["label"] for b in self.baselines() if b["kind"] == "stockfish"}
            bid = spec.get("id")
            if bid not in known:
                raise ApiError("Stockfish option unavailable")
            return self._stockfish_player(bid), known[bid]
        if kind == "network":
            cond = spec.get("condition")
            if cond not in CONDITIONS or not isinstance(ckpt, int) or ckpt not in self._ckpts(cond):
                raise ApiError("unknown condition/checkpoint")
            path = self.runs / self.run / f"condition_{cond}" / "weights" / f"n_eval_{ckpt:015d}.pt"
            key = str(path)
            if key in self.models:
                self.models.move_to_end(key)
            else:
                from chesszero.storage import load_weights
                model, _ = load_weights(path, device=self.device)
                self.models[key] = NetworkEvaluator(model, self.device, bf16=False)
                while len(self.models) > 3:
                    self.models.popitem(last=False)
            pct = f", {100 * ckpt / self.budget:.0f}% of budget" if self.budget else ""
            return MCTSPlayer(self.models[key], simulations=sims), f"{cond}% supervised{pct} ({sims} sims)"
        raise ApiError("unknown opponent kind")

    def from_spec(self, spec):
        """spec = {opponent, checkpoint, simulations} or None (human) -> (player, label)."""
        if spec is None:
            return None, "Human"
        if not isinstance(spec, dict):
            raise ApiError("player spec must be an object or null")
        with self.engine_lock:  # model loading shares the lock with searches
            return self.make_player(spec.get("opponent") or {}, spec.get("checkpoint"), spec.get("simulations", 100))

    @staticmethod
    def summarise(board, root):
        """Search result for a position: best move, White-view value, top 3 moves by visits."""
        v = root.root_value()
        total = max(int(root.N.sum()), 1)
        top = [{"move": root.moves[i].uci(), "san": board.san(root.moves[i]), "share": round(int(root.N[i]) / total, 3)}
               for i in sorted(range(len(root.moves)), key=lambda i: -root.N[i])[:3]]
        best = root.choose_move()
        return {"move": best.uci(), "san": board.san(best), "value_white": round(v if board.turn == chess.WHITE else -v, 4),
                "top": top}, best

    def engine_move(self, game):
        b = game.board
        player = game.players[b.turn]
        with self.engine_lock:
            if hasattr(player, "search"):
                info, move = self.summarise(b, player.search.run([b])[0])
                info["label"] = game.labels[b.turn]
            else:
                info, move = None, player.choose_move(b)
        if move not in b.legal_moves:
            raise ApiError("engine produced an illegal move", 500)
        game.last_engine = info
        b.push(move)

    # ---- state -------------------------------------------------------
    @staticmethod
    def state(gid, game):
        b = game.board
        over = b.is_game_over(claim_draw=True)
        san, tmp = [], b.root()
        for mv in b.move_stack:
            san.append(tmp.san(mv))
            tmp.push(mv)
        mine = game.players[b.turn] is None and not over
        outcome = b.outcome(claim_draw=True) if over else None
        names = {chess.WHITE: "white", chess.BLACK: "black"}
        hs = game.humans()
        return {
            "game_id": gid, "fen": b.fen(), "human": names[hs[0]] if len(hs) == 1 else None,
            "white": game.labels[chess.WHITE], "black": game.labels[chess.BLACK],
            "white_human": game.players[chess.WHITE] is None, "black_human": game.players[chess.BLACK] is None,
            "turn": names[b.turn], "opponent": " vs ".join(game.labels[c] for c in (chess.WHITE, chess.BLACK) if c not in hs),
            "legal_moves": [m.uci() for m in b.legal_moves] if mine else [],
            "last_move": b.peek().uci() if b.move_stack else None, "ply": len(b.move_stack),
            "san": san, "check": b.is_check(), "game_over": over,
            "result": b.result(claim_draw=True) if over else None,
            "reason": outcome.termination.name.lower().replace("_", " ") if outcome else None,
            "can_undo": len(b.move_stack) > game.base, "last_engine": game.last_engine,
        }

    # ---- endpoints ---------------------------------------------------
    def new_game(self, d):
        if "white" in d or "black" in d:
            specs = {chess.WHITE: d.get("white"), chess.BLACK: d.get("black")}
        else:  # old form: one opponent, human plays `colour`
            colour = d.get("colour", "white")
            if colour == "random":
                colour = random.choice(["white", "black"])
            if colour not in ("white", "black"):
                raise ApiError("bad colour")
            spec = {k: d.get(k) for k in ("opponent", "checkpoint", "simulations") if k in d}
            specs = {chess.WHITE: None if colour == "white" else spec, chess.BLACK: None if colour == "black" else spec}
        try:
            board = chess.Board(d["fen"]) if d.get("fen") else chess.Board()  # fen: test hook
        except ValueError:
            raise ApiError("bad fen")
        built = {c: self.from_spec(specs[c]) for c in specs}
        game = Game(board, {c: built[c][0] for c in built}, {c: built[c][1] for c in built})
        gid = uuid.uuid4().hex
        with game.lock:
            hs = game.humans()
            if len(hs) == 1 and not board.is_game_over(claim_draw=True) and board.turn != hs[0]:
                self.engine_move(game)
                game.base = len(board.move_stack)
            self.games[gid] = game
            return self.state(gid, game)

    def _game(self, d):
        game = self.games.get(d.get("game_id"))
        if not game:
            raise ApiError("unknown game", 404)
        return d["game_id"], game

    def move(self, d):
        gid, game = self._game(d)
        with game.lock:
            b = game.board
            try:
                mv = chess.Move.from_uci(str(d.get("uci")))
            except ValueError:
                raise ApiError("malformed move")
            if b.is_game_over(claim_draw=True) or game.players[b.turn] is not None or mv not in b.legal_moves:
                raise ApiError("illegal move")
            b.push(mv)
            game.last_engine = None if len(game.humans()) == 2 else game.last_engine
            if not b.is_game_over(claim_draw=True) and game.players[b.turn] is not None and len(game.humans()) == 1:
                self.engine_move(game)
            return self.state(gid, game)

    def step(self, d):
        gid, game = self._game(d)
        with game.lock:
            b = game.board
            if b.is_game_over(claim_draw=True) or game.players[b.turn] is None:
                raise ApiError("not an engine's turn")
            self.engine_move(game)
            return self.state(gid, game)

    def undo(self, d):
        gid, game = self._game(d)
        with game.lock:
            b = game.board
            if len(b.move_stack) <= game.base:
                raise ApiError("nothing to undo")
            b.pop()
            hs = game.humans()
            if len(hs) == 1 and b.turn != hs[0] and len(b.move_stack) > game.base:
                b.pop()
            game.last_engine = None
            return self.state(gid, game)

    def analyse(self, d):
        gid, game = self._game(d)
        h = d.get("helper")
        if not isinstance(h, dict):
            raise ApiError("helper required")
        player, _ = self.from_spec({"opponent": {"kind": "network", "condition": h.get("condition")},
                                    "checkpoint": h.get("checkpoint"), "simulations": h.get("simulations", 100)})
        with game.lock:
            b = game.board.copy()
        if b.is_game_over(claim_draw=True):
            raise ApiError("game is over")
        with self.engine_lock:
            info, _ = self.summarise(b, player.search.run([b])[0])
        return {**info, "fen": b.fen(), "ply": len(b.move_stack)}

    def sfeval(self, d):
        import chess.engine
        gid, game = self._game(d)
        if not self.stockfish:
            raise ApiError("Stockfish is not available on this server")
        with game.lock:
            b = game.board.copy()
        with self.sf_lock:
            if self.sf_eval is None:
                self.sf_eval = chess.engine.SimpleEngine.popen_uci(self.stockfish)
                self.sf_eval.configure({"Threads": 1, "Hash": 64})
            score = self.sf_eval.analyse(b, chess.engine.Limit(nodes=500_000))["score"].white()
        return {"cp": score.score(), "mate": score.mate(), "fen": b.fen(), "ply": len(b.move_stack)}

    def close(self):
        for p in self.sf_players.values():
            p.close()
        if self.sf_eval:
            self.sf_eval.quit()
            self.sf_eval = None


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, status, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/opponents":
                self._send(200, app.opponents())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            routes = {"/api/new": app.new_game, "/api/move": app.move, "/api/undo": app.undo,
                      "/api/step": app.step, "/api/analyse": app.analyse, "/api/sfeval": app.sfeval}
            fn = routes.get(self.path)
            if not fn:
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(data, dict):
                    raise ApiError("body must be a JSON object")
                self._send(200, fn(data))
            except ApiError as e:
                self._send(e.status, {"error": str(e)})
            except (ValueError, KeyError) as e:
                self._send(400, {"error": f"bad request: {e}"})
            except Exception as e:  # keep the server alive
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
    return Handler


def create_server(runs, run, host="127.0.0.1", port=0, device="cpu", stockfish=None, elo=None):
    app = App(runs, run, device, stockfish, elo)
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    srv.daemon_threads = True
    srv.app = app
    return srv


def main():
    from chesszero.config import load_config
    from chesszero.players import find_stockfish
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8435)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--run", default="final")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--runs", default=None, help="runs root (default: config paths.runs)")
    a = ap.parse_args()
    cfg = load_config()["paths"]
    try:
        sf = find_stockfish()
    except FileNotFoundError:
        sf = None
    srv = create_server(a.runs or cfg["runs"], a.run, a.host, a.port, a.device, sf, load_ratings(a.run))
    print(f"Run '{a.run}', budget {srv.app.budget}, device {a.device}, Stockfish: {sf or 'not found'}")
    print(f"Serving on http://{a.host}:{a.port}")
    print(f"From your laptop:  ssh -L {a.port}:localhost:{a.port} {socket.gethostname()}")
    print(f"then open http://localhost:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.app.close()


if __name__ == "__main__":
    main()
