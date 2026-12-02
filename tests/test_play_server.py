import json
import threading
import urllib.error
import urllib.request

import pytest

from chesszero.players import find_stockfish
from gui.play_server import create_server

try:
    SF = find_stockfish()
except FileNotFoundError:
    SF = None
needs_sf = pytest.mark.skipif(SF is None, reason="Stockfish not found")


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    for c, ns in ((25, (1000, 2000)), (100, (1000, 2000, 4000))):
        w = runs / "fake" / f"condition_{c}" / "weights"
        w.mkdir(parents=True)
        for n in ns:
            (w / f"n_eval_{n:015d}.pt").write_bytes(b"x")
        (w / "latest.pt").write_bytes(b"x")
    from chesszero.model import ChessNet
    from chesszero.storage import save_weights  # one real tiny random network: condition 100, n_eval 4000
    save_weights(ChessNet(1, 8), {"residual_blocks": 1, "filters": 8}, 1, 4000, runs / "fake" / "condition_100" / "weights" / f"n_eval_{4000:015d}.pt")
    elo = {"Stockfish-nodes1": 691, "condition_25/n_eval_%015d" % 1000: 222}
    srv = create_server(runs, "fake", port=0, stockfish=SF, elo=elo)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.app.close()


def call(base, path, data=None):
    req = urllib.request.Request(base + path, json.dumps(data).encode() if data is not None else None)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def new(base, colour="white", **kw):
    st, d = call(base, "/api/new", {"opponent": {"kind": "random"}, "colour": colour, "simulations": 1, **kw})
    assert st == 200, d
    return d


def test_index_and_opponents(base):
    with urllib.request.urlopen(base + "/") as r:
        assert b"<html" in r.read().lower()
    st, d = call(base, "/api/opponents")
    assert st == 200 and d["budget"] == 4000
    conds = {c["condition"]: c["checkpoints"] for c in d["conditions"]}
    assert set(conds) == {25, 100}
    assert [c["n_eval"] for c in conds[25]] == [1000, 2000]
    assert conds[100][-1]["percent"] == 100.0 and conds[25][0]["percent"] == 25.0
    assert {b["kind"] for b in d["baselines"]} >= {"random", "material"}


def test_new_white_and_black(base):
    w = new(base, "white")
    assert w["turn"] == "white" and len(w["legal_moves"]) == 20 and not w["san"]
    b = new(base, "black")
    assert len(b["san"]) == 1 and b["turn"] == "black" and b["human"] == "black"
    assert not b["can_undo"]


def test_illegal_and_reply(base):
    g = new(base)
    assert call(base, "/api/move", {"game_id": g["game_id"], "uci": "e2e5"})[0] == 400
    st, d = call(base, "/api/move", {"game_id": g["game_id"], "uci": "e2e4"})
    assert st == 200 and len(d["san"]) == 2 and d["san"][0] == "e4" and d["turn"] == "white"
    assert call(base, "/api/move", {"game_id": "nope", "uci": "e2e4"})[0] == 404


def test_material_opponent(base):
    st, g = call(base, "/api/new", {"opponent": {"kind": "material"}, "colour": "white", "simulations": 1})
    assert st == 200
    st, d = call(base, "/api/move", {"game_id": g["game_id"], "uci": "d2d4"})
    assert st == 200 and len(d["san"]) == 2


def test_game_over(base):
    fen = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1"  # Qxf7#
    g = new(base, fen=fen)
    st, d = call(base, "/api/move", {"game_id": g["game_id"], "uci": "h5f7"})
    assert st == 200 and d["game_over"] and d["result"] == "1-0" and d["legal_moves"] == []
    assert call(base, "/api/move", {"game_id": g["game_id"], "uci": "a2a3"})[0] == 400


def test_undo(base):
    g = new(base)
    assert call(base, "/api/undo", {"game_id": g["game_id"]})[0] == 400
    call(base, "/api/move", {"game_id": g["game_id"], "uci": "e2e4"})
    st, d = call(base, "/api/undo", {"game_id": g["game_id"]})
    assert st == 200 and d["san"] == [] and len(d["legal_moves"]) == 20
    b = new(base, "black")  # the engine's opening move stays
    call(base, "/api/move", {"game_id": b["game_id"], "uci": b["legal_moves"][0]})
    st, d = call(base, "/api/undo", {"game_id": b["game_id"]})
    assert st == 200 and len(d["san"]) == 1
    assert call(base, "/api/undo", {"game_id": b["game_id"]})[0] == 400


RAND = {"opponent": {"kind": "random"}, "simulations": 1}
MAT = {"opponent": {"kind": "material"}, "simulations": 1}


def test_step_engine_vs_engine(base):
    st, g = call(base, "/api/new", {"white": MAT, "black": RAND})
    assert st == 200 and g["human"] is None and not g["san"] and g["legal_moves"] == []
    for i in range(4):
        st, g = call(base, "/api/step", {"game_id": g["game_id"]})
        assert st == 200 and g["ply"] == i + 1
    assert g["last_engine"] is None  # random mover (ply 4) reports nothing
    st, g = call(base, "/api/step", {"game_id": g["game_id"]})  # ply 5: material, White
    assert g["last_engine"]["top"] and -1 <= g["last_engine"]["value_white"] <= 1
    assert call(base, "/api/undo", {"game_id": g["game_id"]})[1]["ply"] == 4  # one ply


def test_human_vs_human_and_step_errors(base):
    st, g = call(base, "/api/new", {"white": None, "black": None})
    assert st == 200 and len(g["legal_moves"]) == 20
    assert call(base, "/api/step", {"game_id": g["game_id"]})[0] == 400
    st, g = call(base, "/api/move", {"game_id": g["game_id"], "uci": "e2e4"})
    assert st == 200 and g["ply"] == 1 and g["turn"] == "black" and len(g["legal_moves"]) == 20
    st, g = call(base, "/api/move", {"game_id": g["game_id"], "uci": "e7e5"})
    assert g["ply"] == 2


def test_new_form_human_vs_engine(base):
    st, g = call(base, "/api/new", {"white": RAND, "black": None})
    assert st == 200 and g["human"] == "black" and g["ply"] == 1
    st, g = call(base, "/api/move", {"game_id": g["game_id"], "uci": g["legal_moves"][0]})
    assert g["ply"] == 3
    assert call(base, "/api/step", {"game_id": g["game_id"]})[0] == 400  # human's turn


def test_spec_validation(base):
    bad = [{"white": {"opponent": {"kind": "nope"}}, "black": None},
           {"white": {"opponent": {"kind": "network", "condition": 100}, "checkpoint": 7}, "black": None},
           {"white": {"opponent": {"kind": "network", "condition": 3}, "checkpoint": 1000}, "black": None},
           {"white": {"opponent": {"kind": "random"}, "simulations": 7}, "black": None},
           {"white": {"opponent": {"kind": "stockfish", "id": "rated1"}}, "black": None},
           {"white": "x", "black": None},
           {"white": None, "black": None, "fen": "garbage"},
           {"opponent": {"kind": "random"}, "colour": "green"}]
    for body in bad:
        st, d = call(base, "/api/new", body)
        assert st == 400 and "error" in d, body
    assert call(base, "/api/analyse", {"game_id": "nope", "helper": {}})[0] == 404
    g = new(base)
    assert call(base, "/api/analyse", {"game_id": g["game_id"], "helper": {"condition": 100, "checkpoint": 5, "simulations": 1}})[0] == 400


def test_analyse_with_tiny_network(base):
    g = new(base)
    h = {"condition": 100, "checkpoint": 4000, "simulations": 50}
    st, d = call(base, "/api/analyse", {"game_id": g["game_id"], "helper": h})
    assert st == 200, d
    assert len(d["move"]) >= 4 and d["san"] and -1 <= d["value_white"] <= 1 and len(d["top"]) == 3 and d["ply"] == 0
    # network as a player records last_engine
    net = {"opponent": {"kind": "network", "condition": 100}, "checkpoint": 4000, "simulations": 50}
    st, g = call(base, "/api/new", {"white": None, "black": net})
    st, g = call(base, "/api/move", {"game_id": g["game_id"], "uci": "e2e4"})
    assert st == 200 and sum(t["share"] for t in g["last_engine"]["top"]) <= 1.001


def test_elo_labels(base):
    d = call(base, "/api/opponents")[1]
    assert d["conditions"][0]["checkpoints"][0]["elo"] == 222
    if SF:
        labels = [b["label"] for b in d["baselines"]]
        assert "Stockfish 1 node (pool Elo 691)" in labels and "Lichess level 8" in labels
        assert "Stockfish rated 1400" in labels and not any("10000" in x for x in labels)


@needs_sf
def test_sfeval(base):
    g = call(base, "/api/new", {"white": None, "black": None, "fen": "6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1"})[1]
    st, d = call(base, "/api/sfeval", {"game_id": g["game_id"]})
    assert st == 200 and d["mate"] == 1


@needs_sf
@pytest.mark.parametrize("bid", ["lichess1", "lichess8", "rated1400", "nodes1r25"])
def test_stockfish_baselines(base, bid):
    ops = call(base, "/api/opponents")[1]["baselines"]
    spec = next(b for b in ops if b["id"] == bid)
    st, g = call(base, "/api/new", {"white": None, "black": {"opponent": spec}})
    assert st == 200
    st, g = call(base, "/api/move", {"game_id": g["game_id"], "uci": "e2e4"})
    assert st == 200 and g["ply"] == 2
