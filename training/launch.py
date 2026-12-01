"""Start, watch and stop a whole run across the fish machines, from a plan made by experiments/pilot.py.

    python -m training.launch start results/plan_pilot.json --hosts blowfish,cod,eel --dry-run
    python -m training.launch start results/plan_pilot.json --hosts blowfish,cod,eel
    python -m training.launch status results/plan_pilot.json
    python -m training.launch stop results/plan_pilot.json

Layout (docs/decisions.md #32):
- the first host runs the trunk: train_supervised.py for condition 100;
- the other hosts get `workers_per_machine` self-play workers each, assigned to
  conditions 0, 25, 50, 75 in the numbers the plan gives (a host may serve several
  conditions); each condition's learner (train_selfplay.py) runs on the host of its
  first worker. Branched learners wait for the trunk's checkpoint at p * B; until
  then their workers play for condition 0 (--fallback-run-dir), and switch to their
  own condition when its first weights appear. Everything starts at once.
- Run directories: <paths.runs>/<plan name>/condition_<p>, on the shared folder.
- Every process runs at `nice` 10, so people using the machine get priority, in
  its own detached tmux session on its host, named
  cs435-<plan>-c<p>-<role>, so it survives a dropped SSH connection (CLAUDE.md,
  Architecture). Output goes to <run dir>/logs/<host>-<role>.log.
- The settings that differ from configs/base.yaml (B, checkpoint_every, the ratio,
  simulations) are passed on the command line from the plan, so base.yaml needn't be
  edited for a pilot.

`stop` sends SIGTERM to each session's python process (not its whole process group),
which learners handle by saving and workers by dropping games in flight; rerun `start`
to resume. DataLoader workers ignore Ctrl-C, so pressing Ctrl-C in a session is safe too.
Check `who` and the team sign-up note before claiming machines (CLAUDE.md, Infrastructure).
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from chesszero.config import REPO_ROOT, load_config
from chesszero.storage import read_jsonl

PYTHON = "/usr/local/python-env/py313/bin/python3"
PYTHONPATH = "$HOME/.local/lib/python3.13/site-packages"
NICE = 10   # lower priority than anyone logged in: the machines are shared (CLAUDE.md, Infrastructure)


def layout(plan: dict, hosts: list[str]) -> list[dict]:
    """The processes to start: one dict per tmux session."""
    if len(hosts) < 2:
        raise ValueError("need at least 2 hosts: the trunk's and one for workers")
    cfg = load_config()
    root = Path(cfg["paths"]["runs"]) / plan["name"]
    B, every = plan["network_evaluations"], plan["checkpoint_every"]
    per_host = plan["workers_per_machine"]
    workers = {r["condition"]: r["workers"] for r in plan["conditions"] if r["condition"] != 100}
    slots = [h for h in hosts[1:] for _ in range(per_host)]
    if sum(workers.values()) > len(slots):
        raise ValueError(f"plan needs {sum(workers.values())} workers, {len(hosts) - 1} hosts give {len(slots)}")
    budget = f"--budget {B} --checkpoint-every {every}"
    procs = [{"host": hosts[0], "condition": 100, "role": "trunk",
              "args": f"-m training.train_supervised configs/condition_100.yaml --run-dir {root}/condition_100 {budget}"}]
    k = 0
    for c in sorted(workers):
        run_dir = f"{root}/condition_{c}"
        branch = f" --branch-from {root}/condition_100" if c > 0 else ""
        procs.append({"host": slots[k], "condition": c, "role": "learner",
                      "args": f"-m training.train_selfplay configs/condition_{c}.yaml --run-dir {run_dir} {budget} "
                              f"--ratio {plan['train_samples_per_position']}{branch}"})
        fallback = f" --fallback-run-dir {root}/condition_0 --fallback-condition 0" if c > 0 else ""
        for i in range(workers[c]):
            procs.append({"host": slots[k], "condition": c, "role": f"w{i}",
                          "args": f"-m training.selfplay_worker configs/condition_{c}.yaml --run-dir {run_dir} "
                                  f"--simulations {plan['simulations']}{fallback}"})
            k += 1
    for p in procs:
        p["session"] = f"cs435-{plan['name']}-c{p['condition']}-{p['role']}"
        p["log"] = f"{root}/condition_{p['condition']}/logs/{p['host']}-{p['role']}.log"
        p["run_dir"] = f"{root}/condition_{p['condition']}"
    return procs


def remote_command(p: dict) -> str:
    inner = (f"umask 002; cd {shlex.quote(str(REPO_ROOT))}; export PYTHONPATH={PYTHONPATH}; "
             f"export CUDA_VISIBLE_DEVICES=0; mkdir -p {shlex.quote(str(Path(p['log']).parent))}; "
             f"exec nice -n {NICE} {PYTHON} {p['args']} >> {shlex.quote(p['log'])} 2>&1")  # exec: the pane's process is python
    return f"tmux new-session -d -s {p['session']} {shlex.quote(inner)}"


def ssh(host: str, command: str, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, command],
                          capture_output=True, text=True, check=check)


def sessions_on(host: str, prefix: str) -> list[str]:
    out = ssh(host, "tmux ls -F '#S' 2>/dev/null || true", check=False).stdout
    return [s for s in out.split() if s.startswith(prefix)]


def launch_file(plan_path: Path) -> Path:
    return plan_path.with_name(plan_path.stem.replace("plan_", "launch_") + ".json")


def start(plan_path: Path, hosts: list[str], dry_run: bool) -> None:
    plan = json.loads(plan_path.read_text())
    procs = layout(plan, hosts)
    for p in procs:
        cmd = remote_command(p)
        if dry_run:
            print(f"{p['host']}: {cmd}\n")
            continue
        if p["session"] in sessions_on(p["host"], p["session"]):
            print(f"{p['host']}: {p['session']} already running")
            continue
        ssh(p["host"], cmd)
        print(f"{p['host']}: started {p['session']}")
    if not dry_run:
        launch_file(plan_path).write_text(json.dumps({"hosts": hosts, "processes": procs}, indent=2) + "\n")


def status(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text())
    launched = json.loads(launch_file(plan_path).read_text())
    prefix = f"cs435-{plan['name']}-"
    running = {h: set(sessions_on(h, prefix)) for h in launched["hosts"]}
    for c in sorted({p["condition"] for p in launched["processes"]}):
        procs = [p for p in launched["processes"] if p["condition"] == c]
        alive = sum(p["session"] in running[p["host"]] for p in procs)
        run_dir = Path(procs[0]["run_dir"])
        logs = run_dir / "logs"
        ckpts = read_jsonl(logs / "checkpoints.jsonl")
        last_ckpt = ckpts[-1] if ckpts else {}
        last_val = next((r for r in reversed(ckpts) if "val_top1" in r), {})
        # Live numbers: the newest line of the checkpoint, training and ingest logs.
        candidates = [(r.get("timestamp", 0), r) for r in ckpts[-1:]]
        candidates += [(r.get("time", 0), r) for r in read_jsonl(logs / "train.jsonl")[-1:]]
        ingest = read_jsonl(logs / "ingest.jsonl")
        candidates += [(r.get("ingest_time", 0), r) for r in ingest[-1:]]
        live = max(candidates, key=lambda t: t[0])[1] if candidates else {}
        n_eval = live.get("n_eval", 0)
        games = sum(r["games"] for r in ingest if r["counted"])
        inbox = len(list((run_dir / "inbox").glob("*.parquet"))) if (run_dir / "inbox").exists() else 0
        state = "DONE" if (run_dir / "DONE").exists() else last_ckpt.get("phase", "not started")
        print(f"condition {c:>3}: {alive}/{len(procs)} processes up, {state}, "
              f"n_eval {n_eval:.3e} ({n_eval / plan['network_evaluations']:.1%} of B), games {games:,}, "
              f"inbox files {inbox}, last val top-1 {last_val.get('val_top1', float('nan')):.1%}")


def stop(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text())
    launched = json.loads(launch_file(plan_path).read_text())
    for h in launched["hosts"]:
        for s in sessions_on(h, f"cs435-{plan['name']}-"):
            # SIGTERM to the session's python process only (it was started with exec), not its
            # whole process group: a learner's DataLoader workers must not be killed under it.
            ssh(h, f"kill -TERM $(tmux display-message -p -t {s} '#{{pane_pid}}')", check=False)
            print(f"{h}: sent SIGTERM to {s}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["start", "status", "stop"])
    ap.add_argument("plan", type=Path)
    ap.add_argument("--hosts", help="comma-separated; the first runs the trunk")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.action == "start":
        if not args.hosts:
            ap.error("start needs --hosts")
        start(args.plan, args.hosts.split(","), args.dry_run)
    elif args.action == "status":
        status(args.plan)
    else:
        stop(args.plan)


if __name__ == "__main__":
    sys.exit(main())
