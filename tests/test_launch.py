"""Tests for experiments/pilot.py (the planner) and training/launch.py (process layout)."""

import pytest

from experiments.pilot import plan
from training.launch import layout, remote_command

DEFAULTS = {"name": "t", "fallback": True, "simulations": 100, "ratio": 4.0, "r_sup": 30_000, "r_sp": 17_750,
            "workers_per_machine": 4, "evals_per_position": 99.6, "plies_per_game": 84, "round_to": 1e5}


def make(machines, hours=None, budget=None):
    return plan({**DEFAULTS, "machines": machines, "hours": hours, "budget": budget})


def test_budget_fills_the_hours_and_checkpoints_divide_it():
    p = make(8, hours=48)
    assert p["network_evaluations"] == 100 * p["checkpoint_every"]
    assert p["network_evaluations"] % (4 * p["checkpoint_every"]) == 0
    assert 46 <= p["makespan_h"] <= 48
    assert sum(r["workers"] for r in p["conditions"]) == 7 * 4


def test_budget_scales_with_hours_and_machines():
    assert make(8, hours=48)["network_evaluations"] > make(8, hours=24)["network_evaluations"]
    assert make(10, hours=48)["network_evaluations"] > make(8, hours=48)["network_evaluations"]


def test_branches_start_when_the_trunk_reaches_them():
    rows = {r["condition"]: r for r in make(8, hours=48)["conditions"]}
    assert rows[0]["start_h"] == 0
    assert rows[25]["start_h"] < rows[50]["start_h"] < rows[75]["start_h"] < rows[100]["finish_h"]


def test_layout_places_every_worker_and_one_learner_per_condition():
    p = make(3, budget=1.2e8)
    procs = layout(p, ["trunkhost", "a", "b"])
    assert procs[0]["host"] == "trunkhost" and procs[0]["role"] == "trunk"
    by_host = {}
    for q in procs[1:]:
        if q["role"].startswith("w"):
            by_host[q["host"]] = by_host.get(q["host"], 0) + 1
    assert by_host == {"a": 4, "b": 4}
    learners = [q for q in procs if q["role"] == "learner"]
    assert sorted(q["condition"] for q in learners) == [0, 25, 50, 75]
    assert all("--branch-from" in q["args"] for q in learners if q["condition"] > 0)
    assert len({q["session"] for q in procs}) == len(procs)
    assert "tmux new-session -d -s cs435-t-c100-trunk" in remote_command(procs[0])


def test_layout_refuses_too_few_hosts():
    p = make(3, budget=1.2e8)
    with pytest.raises(ValueError):
        layout(p, ["only"])
    with pytest.raises(ValueError, match="workers"):
        layout({**p, "workers_per_machine": 1}, ["trunk", "a"])


def test_fallback_workers_buy_a_larger_budget():
    with_fb = plan({**DEFAULTS, "machines": 8, "hours": 48, "budget": None})
    without = plan({**DEFAULTS, "fallback": False, "machines": 8, "hours": 48, "budget": None})
    assert with_fb["network_evaluations"] > 1.05 * without["network_evaluations"]
    assert 46 <= with_fb["makespan_h"] <= 48


def test_workers_of_branched_conditions_get_a_fallback():
    procs = layout(make(3, budget=1.2e8), ["trunkhost", "a", "b"])
    for q in procs:
        if q["role"].startswith("w"):
            assert ("--fallback-run-dir" in q["args"]) == (q["condition"] > 0)

