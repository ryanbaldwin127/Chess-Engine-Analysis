"""What the supervised and self-play learners share: run directory, checkpoints, weights, validation.

A run directory (CLAUDE.md, Architecture; docs/decisions.md #28):

    weights/latest.pt                  newest weights, what self-play workers load
    weights/n_eval_<target>.pt         weights at every checkpoint, for the Elo pool
    checkpoints/latest.pt              full learner state, for resuming
    checkpoints/n_eval_<target>.pt     full state at the switch points 0, B/4, B/2, 3B/4, B (#24)
    logs/*.jsonl                       train.jsonl, checkpoints.jsonl, and ingest.jsonl (self-play)
    inbox/                             self-play game files (workers write, the self-play learner reads)
    DONE                               written by the self-play learner when B is spent

Full learner state (checkpoints/*.pt) holds the model, optimizer, Budget, network
shape, step, weights version, config, kind, plus each learner's own fields
(the supervised learner's data pass, the self-play learner's ingested files).
"""

from pathlib import Path

import torch

from chesszero.budget import Budget
from chesszero.dataset import ParquetPositions, make_loader
from chesszero.model import ChessNet, masked_log_softmax, policy_value_loss
from chesszero.schedule import learning_rate_from_config
from chesszero.storage import append_jsonl, atomic_torch_save, save_weights


class RunDir:
    def __init__(self, root):
        self.root = Path(root)
        self.weights = self.root / "weights"
        self.checkpoints = self.root / "checkpoints"
        self.logs = self.root / "logs"
        self.inbox = self.root / "inbox"
        for d in (self.weights, self.checkpoints, self.logs):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def latest(self) -> Path:
        return self.checkpoints / "latest.pt"

    @property
    def done(self) -> Path:
        return self.root / "DONE"


# Seconds a DataLoader may wait for one batch from its worker processes before raising. Without it,
# a worker process that dies (seen once on blowfish, Nov 28) leaves the learner waiting forever; with
# it the learner fails loudly and can be restarted from its checkpoint.
LOADER_TIMEOUT = 600


def ignore_sigint(_worker_id: int) -> None:
    """DataLoader worker_init_fn: leave Ctrl-C to the main process.

    Ctrl-C in a terminal (or tmux) reaches every process in the foreground group.
    If the loader's workers die from it, the learner crashes with "DataLoader worker
    exited unexpectedly" before it can save (seen on the pilot, Nov 28); ignoring it
    here lets the main process handle the signal and save.
    """
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)


def loader_kwargs(workers: int) -> dict:
    return {"timeout": LOADER_TIMEOUT, "worker_init_fn": ignore_sigint} if workers > 0 else {}


def target_name(target: int) -> str:
    return f"n_eval_{target:015d}.pt"


def is_switch_point(target: int, total: int) -> bool:
    """0, B/4, B/2, 3B/4 or B (B is a multiple of 4 * checkpoint_every, so these are checkpoints)."""
    return target * 4 % total == 0


def make_optimizer(model, training: dict):
    if training["optimizer"] != "adamw":
        raise ValueError(f"unknown optimizer {training['optimizer']!r}")
    return torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])


@torch.no_grad()
def validate(model, val_dir, positions: int, batch_size: int, workers: int, device, bf16: bool) -> dict:
    """Policy loss, value MSE and move-match rate on the first `positions` rows of the human val split.

    The same fixed positions for every model and condition, outside the budget (#25).
    """
    model.eval()
    loader = make_loader(ParquetPositions(val_dir, shuffle=False), batch_size, workers, **loader_kwargs(workers))
    n, correct, policy_sum, value_sum = 0, 0, 0.0, 0.0
    for planes, move, mask, z in loader:
        take = min(len(move), positions - n)
        planes, move, mask, z = (t[:take].to(device) for t in (planes, move, mask, z))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits, value = model(planes)
        _, lp, lv = policy_value_loss(logits, value, move, z, mask)
        correct += (masked_log_softmax(logits, mask).argmax(1) == move).sum().item()
        policy_sum += lp.item() * take
        value_sum += lv.item() * take
        n += take
        if n >= positions:
            break
    model.train()
    return {"val_positions": n, "val_policy_loss": policy_sum / n, "val_value_mse": value_sum / n,
            "val_top1": correct / n}


class Learner:
    """Model, optimizer, budget and weights version of one run, and how they're saved.

    Build it, then either resume() from the run directory or set .budget for a new
    run. The model starts from training.seed, so every condition starts from the
    same weights (#24).
    """

    def __init__(self, cfg: dict, run_dir, device="cuda", tower: str = "residual", rows_dir=None):
        self.cfg, self.tr = cfg, cfg["training"]
        self.device = torch.device(device)
        self.bf16 = bool(self.tr["bf16"]) and self.device.type == "cuda"
        self.run = RunDir(run_dir)
        self.rows_dir = Path(rows_dir or cfg["paths"]["rows"])
        self.network = {"residual_blocks": cfg["network"]["residual_blocks"],
                        "filters": cfg["network"]["filters"], "tower": tower}
        torch.manual_seed(self.tr["seed"])
        self.model = ChessNet(self.network["residual_blocks"], self.network["filters"], tower=tower).to(self.device)
        self.optimizer = make_optimizer(self.model, self.tr)
        self.budget: Budget | None = None
        self.step = 0
        self.version = 0
        self.next_lr_step = 0

    # --- loading -------------------------------------------------------------------

    def load_state(self, ckpt: dict) -> None:
        if ckpt["network"] != self.network:
            raise ValueError(f"checkpoint network {ckpt['network']} differs from this run's {self.network}")
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.budget = Budget.from_state_dict(ckpt["budget"])
        self.step, self.version = ckpt["step"], ckpt["version"]
        self.next_lr_step = self.step

    def resume(self) -> dict | None:
        """Load checkpoints/latest.pt if it exists and belongs to this run. Returns the checkpoint, or None."""
        if not self.run.latest.exists():
            return None
        ckpt = torch.load(self.run.latest, map_location=self.device, weights_only=False)
        fresh = Budget.from_config(self.cfg)
        if ckpt["network"] != self.network or ckpt["budget"]["total"] != fresh.total \
                or ckpt["budget"]["condition"] != fresh.condition:
            raise ValueError(f"{self.run.latest} is from a different run (network, budget or condition differ)")
        self.load_state(ckpt)
        return ckpt

    # --- training --------------------------------------------------------------------

    def update_learning_rate(self) -> None:
        """Every lr_update_every steps, set the rate from the budget fraction (#19)."""
        if self.step >= self.next_lr_step:
            lr = learning_rate_from_config(self.budget.fraction(), self.tr)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.next_lr_step = self.step + self.tr["lr_update_every"]

    @property
    def lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def validate(self) -> dict:
        return validate(self.model, self.rows_dir / "val", self.tr["val_positions"], self.tr["batch_size"],
                        min(self.tr["loader_workers"], 8), self.device, self.bf16)

    # --- saving ------------------------------------------------------------------------

    def publish(self) -> None:
        """New weights version for the workers (weights/latest.pt only)."""
        self.version += 1
        save_weights(self.model, self.network, self.version, self.budget.n_eval, self.run.weights / "latest.pt")

    def save(self, kind: str, target: int | None, val: dict | None = None, state: dict | None = None,
             record: dict | None = None) -> None:
        """Publish weights and save the full state; log a line to checkpoints.jsonl.

        kind: start, branch, checkpoint, end or stop. target: the checkpoint's n_eval
        target, or None for a save between checkpoints (stop, end). state: the
        learner's own fields for the checkpoint; record: extra fields for the log.
        """
        self.version += 1
        full = {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "budget": self.budget.state_dict(), "network": self.network, "step": self.step,
                "version": self.version, "config": self.cfg, "kind": kind, **(state or {})}
        atomic_torch_save(full, self.run.latest)
        if target is not None:
            save_weights(self.model, self.network, self.version, self.budget.n_eval,
                         self.run.weights / target_name(target))
            if is_switch_point(target, self.budget.total):
                atomic_torch_save(full, self.run.checkpoints / target_name(target))
        save_weights(self.model, self.network, self.version, self.budget.n_eval, self.run.weights / "latest.pt")
        line = self.budget.record()
        if target is not None:
            line["checkpoint_target"] = target
        line.update({"kind": kind, "version": self.version, "step": self.step, **(record or {}), **(val or {})})
        append_jsonl(self.run.logs / "checkpoints.jsonl", line)
