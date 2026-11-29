"""Files on the shared folder: atomic writes, weights files, append-only logs.

Every hand-off between processes is a file on the shared folder (docs/decisions.md #7,
docs/distributed-system.md). A reader must never see a half-written file, so every
file another process may read is written under a temporary name in the same
directory and then renamed: a rename within one directory replaces the file in a
single step, also on NFS. Temporary names start with "." and contain ".tmp", so
directory listings can skip them.

Weights files are what self-play workers and evaluation load. They hold only the
network weights and what's needed to rebuild the network, never optimizer state,
so they stay small (CLAUDE.md, Architecture):

    {"model": state_dict, "network": {"residual_blocks", "filters", "tower"},
     "version": int, "n_eval": int}
"""

import errno
import io
import json
import os
import socket
import time
from pathlib import Path

import torch


def temp_path(path: Path) -> Path:
    """A temporary name next to path, unique to this host and process."""
    return path.with_name(f".{path.name}.tmp-{socket.gethostname()}-{os.getpid()}")


def is_temp(path: Path) -> bool:
    return path.name.startswith(".") and ".tmp" in path.name


def _replace_atomically(write, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = temp_path(path)
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_torch_save(obj, path) -> None:
    """torch.save to path, so readers see either the old file or the complete new one."""
    _replace_atomically(lambda f: torch.save(obj, f), path)


def atomic_write_text(path, text: str) -> None:
    _replace_atomically(lambda f: f.write(text.encode("utf-8")), path)


def atomic_write_parquet(table, path) -> None:
    import pyarrow.parquet as pq

    _replace_atomically(lambda f: pq.write_table(table, f), path)


def append_jsonl(path, record: dict) -> None:
    """Append one JSON line. For logs with a single writer (the learner); not atomic across writers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_weights(model: torch.nn.Module, network: dict, version: int, n_eval: int, path) -> None:
    """Write a weights-only file (see the module docstring) atomically, on the CPU."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    atomic_torch_save({"model": state, "network": dict(network), "version": int(version),
                       "n_eval": int(n_eval)}, path)


def read_bytes_nfs(path, attempts: int = 5, delay: float = 0.5) -> bytes:
    """Read a whole file that another machine may replace at any moment.

    On NFS, a file one machine has open can be replaced (renamed over) by another;
    the server then drops the old copy and the reader gets ESTALE ("Stale file
    handle"). Seen on the pilot, Nov 28: a worker reading weights/latest.pt while the
    learner published a new version. Reading the whole file at once keeps the window
    short, and reopening gets the new version. Other errors, or ESTALE that persists,
    are raised: never swallowed (CLAUDE.md, File hand-off rules).
    """
    for attempt in range(attempts):
        try:
            return Path(path).read_bytes()
        except OSError as e:
            if e.errno != errno.ESTALE or attempt == attempts - 1:
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")


def load_weights(path, device: str | torch.device = "cpu"):
    """Rebuild the network from a weights file. Returns (model in eval mode, the file's metadata)."""
    from chesszero.model import ChessNet

    blob = torch.load(io.BytesIO(read_bytes_nfs(path)), map_location="cpu", weights_only=True)
    net = blob["network"]
    model = ChessNet(net["residual_blocks"], net["filters"], tower=net.get("tower", "residual"))
    model.load_state_dict(blob["model"])
    meta = {k: v for k, v in blob.items() if k != "model"}
    return model.to(device).eval(), meta
