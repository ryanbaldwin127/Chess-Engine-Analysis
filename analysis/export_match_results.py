"""Summarize every match folder into small CSVs in results/, for analysis/match_results.ipynb.

The games themselves (games_*.jsonl, one line per game) stay on the shared folder; this keeps only
what the notebook needs, so it runs from the repo alone:

    results/match_pairs.csv          one row per pair of players: games, wins, draws, losses, score,
                                     mean plies, how the games ended, which match set they came from
    results/match_timed_search.csv   for the time-limited network players: mean seconds and simulations
                                     per move in each game

Ratings come from `match_runner rate` over the same folders (results/elo_all_ratings.csv):

    python -m evaluation.match_runner rate <shared>/results/elo/all <shared>/results/elo/{final,maia2,ladder/g0,...}
    python analysis/export_match_results.py
"""
import collections
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from chesszero.config import load_config

SETS = {"round robin": ["final"], "Maia-2": ["maia2"],
        "Stockfish ladder": [f"ladder/g{i}" for i in range(6)], "deep search": ["deep"], "1 s per move": ["timed"],
        "fill-in": ["fill", "fill_maia"], "no search": ["nosearch"]}
SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def main():
    elo = Path(load_config()["paths"]["shared_disk"]) / "results" / "elo"
    pairs = collections.defaultdict(lambda: collections.Counter())
    plies = collections.defaultdict(list)
    timed, seen = [], set()
    for set_name, dirs in SETS.items():
        for d in dirs:
            for path in sorted((elo / d).glob("games_*.jsonl")):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    if g["key"] in seen:  # same rule as match_runner.read_games
                        continue
                    seen.add(g["key"])
                    a, b = sorted([g["white"], g["black"]])
                    s = SCORE[g["result"]] if g["white"] == a else 1 - SCORE[g["result"]]
                    c = pairs[(a, b, set_name)]
                    c["games"] += 1
                    c["a_wins" if s == 1 else "b_wins" if s == 0 else "draws"] += 1
                    c[g["termination"]] += 1
                    plies[(a, b, set_name)].append(g["plies"])
                    for side, other in (("white", "black"), ("black", "white")):
                        if f"{side}_search" in g:
                            timed.append({"player": g[side], "opponent": g[other], "result_for_player":
                                          SCORE[g["result"]] if side == "white" else 1 - SCORE[g["result"]],
                                          **g[f"{side}_search"]})
    rows = []
    for (a, b, set_name), c in pairs.items():
        n = c["games"]
        rows.append({"set": set_name, "player_a": a, "player_b": b, "games": n, "a_wins": c["a_wins"],
                     "draws": c["draws"], "b_wins": c["b_wins"],
                     "a_score": round((c["a_wins"] + 0.5 * c["draws"]) / n, 4),
                     "mean_plies": round(sum(plies[(a, b, set_name)]) / n, 1),
                     **{f"end_{k}": v for k, v in c.items() if k not in ("games", "a_wins", "b_wins", "draws")}})
    out = pd.DataFrame(rows).fillna(0)
    for col in [c for c in out.columns if c.startswith("end_")]:
        out[col] = out[col].astype(int)
    out.to_csv(ROOT / "results" / "match_pairs.csv", index=False)
    pd.DataFrame(timed).to_csv(ROOT / "results" / "match_timed_search.csv", index=False)
    ratings = elo / "all" / "ratings.csv"
    if ratings.exists():
        shutil.copy(ratings, ROOT / "results" / "elo_all_ratings.csv")
    print(f"{len(seen)} games, {len(out)} pairings, {len(timed)} timed-player games -> results/")


if __name__ == "__main__":
    main()
