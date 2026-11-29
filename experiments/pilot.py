"""Plan a run: from machines and hours to the budget B, machines per condition and a forecast.

    python -m experiments.pilot --machines 8 --hours 48
    python -m experiments.pilot --machines 3 --budget 1.2e8 --name pilot --save   # a fixed B instead

The model (docs/decisions.md #32):
- **The trunk** (condition 100, supervised only, #24) gets one machine to itself and
  spends B at 3 * R_sup evaluations per second, so it reaches condition p's switch
  point p * B after p * B / (3 * R_sup) seconds.
- **Self-play** runs on the other machines, split among conditions 0, 25, 50 and 75.
  Condition p spends (1 - p) * B in self-play, of which E / (E + 3 * ratio) goes to
  search (E = evaluations per position, about the simulation count; each position
  is trained on `ratio` times at 3 evaluations each), at R_sp evaluations per second
  per machine. Its learner runs on one of its own worker machines; it needs the GPU
  only for the ratio's training, a small fraction of the time.
- **Waiting workers help condition 0:** until a branched condition starts, its
  workers play for condition 0 (selfplay_worker.py --fallback-run-dir), which needs
  the most games and starts at once. Turn off with --no-fallback.
- **Workers are split so every condition finishes together:** a branched condition
  starts late (it waits for the trunk) and gets more workers. Workers, not machines,
  are the unit: a machine can host workers of several conditions. All times scale with
  B, so B follows from the hours available, rounded down to 100 checkpoint intervals
  (B = 100 * checkpoint_every, a multiple of 4 * checkpoint_every as Budget needs).

Defaults are the measurements of Nov 28 on blowfish (#28, #30, #31): R_sup = 30,000
samples/s; R_sp = 19,900 evaluations/s per machine with 4 workers at 100
simulations; 99.6 evaluations per position; 84 plies per game.
Pilot (Nov 28-29): workers ran at a median 4,440 evaluations/s with the learners on
the same machines, so R_sp defaults to 4 x 4,440 = 17,750; with it the planner
matched the pilot's actual time. Pass measured values
from the pilot rehearsal to refine the forecast. `--save` writes the plan to
results/plan_<name>.json for training/launch.py.

The hours should already exclude the reserve for reruns and evaluation matches
(CLAUDE.md, Planning the budget: about 30%).
"""

import argparse
import json
import math
from pathlib import Path

CONDITIONS = (0, 25, 50, 75, 100)
SELFPLAY_CONDITIONS = (0, 25, 50, 75)
TRAIN_ROWS = 735_100_000   # data/rows_2026-10/train (CLAUDE.md, Current status)


def condition_work(B: float, a: dict) -> dict:
    """Per self-play condition: (start seconds, search evaluations) for budget B."""
    E, r = a["evals_per_position"], a["ratio"]
    search_share = E / (E + 3 * r)
    return {c: (c / 100 * B / (3 * a["r_sup"]), (1 - c / 100) * B * search_share) for c in SELFPLAY_CONDITIONS}


def finish_time(workers: dict, B: float, a: dict) -> dict:
    work = condition_work(B, a)
    per_worker = a["r_sp"] / a["workers_per_machine"]
    out = {c: s + w / (workers[c] * per_worker) for c, (s, w) in work.items()}
    if a.get("fallback", True):
        # Until a branched condition starts, its workers play for condition 0 (selfplay_worker --fallback-run-dir).
        t, remaining = 0.0, work[0][1]
        rate = sum(workers.values()) * per_worker
        for c in sorted((c for c in SELFPLAY_CONDITIONS if c > 0), key=lambda c: work[c][0]):
            start = work[c][0]
            if remaining <= rate * (start - t):
                break
            remaining -= rate * (start - t)
            t, rate = start, rate - workers[c] * per_worker
        out[0] = t + remaining / rate
    out[100] = B / (3 * a["r_sup"])
    return out


def split_workers(B: float, a: dict, worker_machines: int) -> dict:
    """Workers per self-play condition (at least 1 each) minimizing the latest finish.

    Workers are independent processes, so a machine can host workers of different
    conditions; splitting by worker rather than by machine lets every condition
    finish at nearly the same time.
    """
    total = worker_machines * a["workers_per_machine"]
    if worker_machines < 1 or total < len(SELFPLAY_CONDITIONS):
        raise ValueError("need at least 2 machines (the trunk's and one for self-play workers)")
    workers = {c: 1 for c in SELFPLAY_CONDITIONS}
    for _ in range(total - len(SELFPLAY_CONDITIONS)):   # give each extra worker to the latest condition
        finish = finish_time(workers, B, a)
        workers[max(SELFPLAY_CONDITIONS, key=lambda c: finish[c])] += 1
    return workers


def plan(a: dict) -> dict:
    worker_machines = a["machines"] - 1
    if a.get("budget"):
        B = a["budget"]
    else:
        # Everything is linear in B: plan at B = 1e9, then scale to the hours available.
        unit = 1e9
        makespan = max(finish_time(split_workers(unit, a, worker_machines), unit, a).values())
        B = unit * a["hours"] * 3600 / makespan
    every = max(1, math.floor(B / 100 / a["round_to"]) * a["round_to"])
    B = 100 * every
    workers = split_workers(B, a, worker_machines)
    finish = finish_time(workers, B, a)
    work = condition_work(B, a)
    E, plies = a["evals_per_position"], a["plies_per_game"]
    rows = []
    for c in CONDITIONS:
        supervised = c / 100 * B / 3
        row = {"condition": c, "workers": 0 if c == 100 else workers[c],
               "start_h": 0.0 if c == 100 else work[c][0] / 3600, "finish_h": finish[c] / 3600,
               "supervised_samples": supervised, "passes_over_rows": supervised / TRAIN_ROWS}
        if c != 100:
            positions = work[c][1] / E
            row.update(selfplay_positions=positions, selfplay_games=positions / plies,
                       selfplay_samples=positions * a["ratio"])
        rows.append(row)
    return {"name": a["name"], "inputs": a, "network_evaluations": int(B), "checkpoint_every": int(every),
            "train_samples_per_position": a["ratio"], "simulations": a["simulations"],
            "workers_per_machine": a["workers_per_machine"], "makespan_h": max(finish.values()) / 3600,
            "conditions": rows}


def describe(p: dict) -> str:
    lines = [f"Plan {p['name']!r}: B = {p['network_evaluations']:.3e} network evaluations, "
             f"checkpoint every {p['checkpoint_every']:.3e}, finishing in {p['makespan_h']:.1f} h",
             "", f"{'cond':>4} {'workers':>8} {'start h':>8} {'finish h':>9} {'sup. samples':>13} "
             f"{'passes':>6} {'self-play games':>16}"]
    for r in p["conditions"]:
        games = f"{r['selfplay_games']:>16,.0f}" if "selfplay_games" in r else f"{'-':>16}"
        lines.append(f"{r['condition']:>4} {(r['workers'] or 'trunk'):>8} {r['start_h']:>8.1f} {r['finish_h']:>9.1f} "
                     f"{r['supervised_samples']:>13.3e} {r['passes_over_rows']:>6.2f} {games}")
    lines += ["", "configs/base.yaml:", "  mcts:", f"    simulations: {p['simulations']}", "  budget:",
              f"    network_evaluations: {p['network_evaluations']}",
              f"    checkpoint_every: {p['checkpoint_every']}",
              f"    train_samples_per_position: {p['train_samples_per_position']}"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--machines", type=int, required=True, help="GPUs in total, including the trunk's")
    ap.add_argument("--hours", type=float, help="usable wall-clock hours (after the reserve)")
    ap.add_argument("--budget", type=float, help="fix B instead of deriving it from --hours")
    ap.add_argument("--name", default="final")
    ap.add_argument("--simulations", type=int, default=100)
    ap.add_argument("--ratio", type=float, default=4.0, help="training samples per self-play position (#25)")
    ap.add_argument("--r-sup", type=float, default=30_000, help="supervised samples/s on one GPU")
    ap.add_argument("--r-sp", type=float, default=17_750, help="self-play evaluations/s per machine")
    ap.add_argument("--workers-per-machine", type=int, default=4, help="the setting R_sp was measured with")
    ap.add_argument("--evals-per-position", type=float, help="default: 0.996 * simulations")
    ap.add_argument("--plies-per-game", type=float, default=84)
    ap.add_argument("--round-to", type=float, default=1e5, help="checkpoint_every is a multiple of this")
    ap.add_argument("--no-fallback", dest="fallback", action="store_false",
                    help="don't count waiting workers as playing for condition 0")
    ap.add_argument("--save", action="store_true", help="write results/plan_<name>.json")
    args = ap.parse_args(argv)
    if (args.hours is None) == (args.budget is None):
        ap.error("give exactly one of --hours and --budget")
    a = dict(vars(args))
    a.pop("save")
    a["evals_per_position"] = a["evals_per_position"] or 0.996 * a["simulations"]
    p = plan(a)
    print(describe(p))
    if args.save:
        path = Path(__file__).resolve().parent.parent / "results" / f"plan_{args.name}.json"
        path.write_text(json.dumps(p, indent=2) + "\n")
        print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
