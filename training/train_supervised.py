"""Supervised learner: train on the human rows until n_eval >= p * B.

Run from the repo root on a fish machine, inside tmux:

    python -m training.train_supervised configs/condition_100.yaml

Options override the config, mainly for the pilot and for tests:

    --budget B --checkpoint-every C   budget settings while they're still null in the config
    --max-minutes M                   stop after M minutes (saves a checkpoint; rerun to resume)
    --run-dir DIR                     default: <paths.runs>/condition_<p>
    --tower stand_in                  the temporary two-layer tower, while ResidualTower is a stub

To measure R_sup (supervised samples per second) for the pilot, give a budget too
large to reach and a time limit, and read samples_per_s from the summary it prints:

    python -m training.train_supervised configs/condition_100.yaml --budget 1000000000000 \\
        --max-minutes 10 --run-dir /tmp/$USER/rsup

What it does:
- **Budget** (docs/decisions.md #1): every sample trained on counts 3 network
  evaluations. The run trains until n_eval reaches p * B, the condition's switch
  point; the batch that crosses it is counted in full. Condition 100 (the trunk,
  #24) runs to B; condition 0 has nothing to train and only writes the starting
  weights.
- **Checkpoints** fall where n_eval crosses a multiple of budget.checkpoint_every,
  the same n_eval values in every condition, plus one at n_eval 0 with the random
  starting weights. Each one validates on a fixed set of positions (outside the
  budget) and appends a line to logs/checkpoints.jsonl.
- **Same in every condition** (#24): weight initialization and data order come
  from training.seed, and the learning rate is a function of n_eval / B
  (chesszero/schedule.py), so a condition's run is identical to the trunk up to
  its switch point.
- **Resuming:** rerunning with the same run directory continues from
  checkpoints/latest.pt with a new pass over the data (#23). SIGINT or SIGTERM saves
  that file first, so stopping the tmux session loses nothing.

Run directory (CLAUDE.md, Architecture):

    weights/latest.pt                  newest weights, what self-play workers load
    weights/n_eval_<target>.pt         weights at every checkpoint, for the Elo pool
    checkpoints/latest.pt              full learner state (weights, optimizer, budget), for resuming
    checkpoints/n_eval_<target>.pt     full state at the switch points 0, B/4, B/2, 3B/4 and B only,
                                       where conditions branch from the trunk (#24)
    logs/train.jsonl                   every training.log_every steps: losses, lr, samples/s
    logs/checkpoints.jsonl             every checkpoint: Budget.record(), validation, version

Full state is kept only at the switch points to save space (CLAUDE.md, Storage);
weights-only files (about 10 MB) are kept at every checkpoint. Targets in file
names are zero-padded so the files sort in order.
"""

import argparse
import json
import signal
import threading
import time
from pathlib import Path

import torch

from chesszero.budget import SUPERVISED, Budget
from chesszero.config import load_config
from chesszero.dataset import ParquetPositions, make_loader
from chesszero.model import count_parameters, policy_value_loss
from chesszero.storage import append_jsonl
from training.learner_common import Learner, RunDir, loader_kwargs, target_name  # noqa: F401  (re-exported for tests)


def train(cfg: dict, run_dir, rows_dir=None, device="cuda", tower: str = "residual",
          max_minutes: float | None = None, max_steps: int | None = None,
          stop: threading.Event | None = None, quiet: bool = False) -> dict:
    """Run (or resume) the supervised phase. Returns a summary dict (also printed unless quiet)."""
    t_start = time.time()
    tr = cfg["training"]
    stop = stop or threading.Event()
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    L = Learner(cfg, run_dir, device, tower, rows_dir)
    model, optimizer, run = L.model, L.optimizer, L.run

    ckpt = L.resume()
    if ckpt is not None:
        epoch = ckpt["epoch"] + 1  # a new pass on resume (#23)
        say(f"resumed from {run.latest} at n_eval {L.budget.n_eval:,} (step {L.step}), starting pass {epoch}")
        last_saved_n_eval = L.budget.n_eval
    else:
        L.budget = Budget.from_config(cfg)
        epoch = 0
        say(f"new run in {run.root}: {count_parameters(model):,} parameters, B = {L.budget.total:,}, "
            f"switch point {L.budget.supervised_target:,.0f}")
        L.save("start", 0, L.validate(), state={"epoch": epoch}, record={"epoch": epoch})
        last_saved_n_eval = L.budget.n_eval
    budget = L.budget

    data = ParquetPositions(L.rows_dir / "train", shuffle=True, shuffle_buffer=tr["shuffle_buffer"], seed=tr["seed"])
    model.train()
    next_log_step = L.step + tr["log_every"]
    rates, steps_this_session = [], 0
    window = {"t": time.time(), "samples": 0, "wait": 0.0, "policy": 0.0, "value": 0.0, "steps": 0}
    stopped = None

    while budget.phase() == SUPERVISED and stopped is None:
        data.set_epoch(epoch)
        loader = make_loader(data, tr["batch_size"], tr["loader_workers"], pin_memory=L.device.type == "cuda",
                             **loader_kwargs(tr["loader_workers"]))
        t_ready = time.time()
        finished_pass = True
        for planes, move, mask, z in loader:
            window["wait"] += time.time() - t_ready
            L.update_learning_rate()
            planes, move, mask, z = (t.to(L.device, non_blocking=True) for t in (planes, move, mask, z))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=L.bf16):
                logits, value = model(planes)
            loss, lp, lv = policy_value_loss(logits, value, move, z, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            L.step += 1
            steps_this_session += 1
            budget.add_training_samples(len(move))
            window["samples"] += len(move)
            window["policy"] += lp.detach()
            window["value"] += lv.detach()
            window["steps"] += 1

            if L.step >= next_log_step:
                next_log_step = L.step + tr["log_every"]
                elapsed = time.time() - window["t"]
                rate = window["samples"] / elapsed
                if steps_this_session > window["steps"]:   # skip the first window (start-up, worker spin-up)
                    rates.append(rate)
                line = {"step": L.step, "epoch": epoch, "n_eval": budget.n_eval, "fraction": budget.fraction(),
                        "lr": L.lr, "policy_loss": float(window["policy"]) / window["steps"],
                        "value_loss": float(window["value"]) / window["steps"],
                        "samples_per_s": rate, "data_wait_fraction": window["wait"] / elapsed,
                        "time": time.time()}
                append_jsonl(run.logs / "train.jsonl", line)
                say(f"step {L.step:>8,}  n_eval {budget.n_eval:>15,} ({budget.fraction():6.2%})  "
                    f"policy {line['policy_loss']:.3f}  value {line['value_loss']:.3f}  "
                    f"lr {line['lr']:.2e}  {rate:,.0f} samples/s  data wait {line['data_wait_fraction']:.0%}")
                window = {"t": time.time(), "samples": 0, "wait": 0.0, "policy": 0.0, "value": 0.0, "steps": 0}

            if budget.checkpoint_due():
                val = L.validate()
                L.save("checkpoint", budget.last_checkpoint_target, val, state={"epoch": epoch},
                       record={"epoch": epoch})
                last_saved_n_eval = budget.n_eval
                say(f"checkpoint at n_eval {budget.n_eval:,} (target {budget.last_checkpoint_target:,}): "
                    f"val policy {val['val_policy_loss']:.3f}, value {val['val_value_mse']:.3f}, "
                    f"top-1 {val['val_top1']:.1%}")
                window["t"] = time.time()   # validation time isn't training throughput
            if budget.phase() != SUPERVISED:
                finished_pass = False
                break
            if stop.is_set():
                stopped = "signal"
            elif max_minutes is not None and time.time() - t_start > max_minutes * 60:
                stopped = "time limit"
            elif max_steps is not None and steps_this_session >= max_steps:
                stopped = "step limit"
            if stopped:
                finished_pass = False
                break
            t_ready = time.time()
        if finished_pass:
            epoch += 1

    if last_saved_n_eval != budget.n_eval:
        L.save("stop" if stopped else "end", None, state={"epoch": epoch}, record={"epoch": epoch})
    summary = {"run_dir": str(run.root), "condition": budget.condition, "phase": budget.phase(),
               "n_eval": budget.n_eval, "fraction": budget.fraction(), "supervised_samples": budget.supervised_samples,
               "steps": L.step, "epoch": epoch, "version": L.version, "stopped": stopped,
               "samples_per_s": sum(rates) / len(rates) if rates else None,
               "minutes": (time.time() - t_start) / 60}
    say(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("config", help="condition config, e.g. configs/condition_100.yaml")
    p.add_argument("--run-dir")
    p.add_argument("--rows", help="rows directory with train/ and val/ (default: paths.rows)")
    p.add_argument("--budget", type=float, help="override budget.network_evaluations")
    p.add_argument("--checkpoint-every", type=float, help="override budget.checkpoint_every")
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--tower", default="residual", choices=["residual", "stand_in"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--loader-workers", type=int)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.budget is not None:
        cfg["budget"]["network_evaluations"] = int(args.budget)
    if args.checkpoint_every is not None:
        cfg["budget"]["checkpoint_every"] = int(args.checkpoint_every)
    if args.loader_workers is not None:
        cfg["training"]["loader_workers"] = args.loader_workers
    run_dir = args.run_dir or Path(cfg["paths"]["runs"]) / f"condition_{cfg['condition']}"

    torch.set_num_threads(2)  # the GPU does the work; don't spread CPU threads over a shared machine
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    train(cfg, run_dir, args.rows, args.device, args.tower, args.max_minutes, args.max_steps, stop)


if __name__ == "__main__":
    main()
