"""Train a small stand-in ChessNet on the human rows for a few minutes, for the MCTS figures only.

Not the real supervised learner: stand-in tower (2 conv layers), fixed wall-time budget, no budget accounting.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path.home() / "CS435/Chess-Engine-Analysis"))
from chesszero.dataset import ParquetPositions, make_loader
from chesszero.model import ChessNet, count_parameters, policy_value_loss, masked_log_softmax

ROWS = Path("/s/bach/a/class/cs435/cs435a/chess-zero/data/rows_2026-10")
OUT = Path(sys.argv[1])
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 10

if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    net = ChessNet(residual_blocks=2, filters=64, tower="stand_in").to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    train = ParquetPositions(ROWS / "train", shuffle=True, shuffle_buffer=50_000, seed=0)
    loader = make_loader(train, batch_size=512, num_workers=14, pin_memory=True, prefetch_factor=4)
    t0, step, seen = time.time(), 0, 0
    net.train()
    for planes, move, mask, z in loader:
        planes, move, mask, z = (t.to(dev, non_blocking=True) for t in (planes, move, mask, z))
        logits, v = net(planes)
        loss, lp, lv = policy_value_loss(logits, v, move, z, mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        seen += len(move)
        if step % 500 == 0:
            print(f"{time.time() - t0:6.0f}s step {step} samples {seen} policy {lp.item():.3f} value {lv.item():.3f}", flush=True)
        if time.time() - t0 > MINUTES * 60:
            break

    net.eval()
    val = ParquetPositions(ROWS / "val", shuffle=False)
    vloader = make_loader(val, batch_size=1024, num_workers=8)
    n = correct = 0
    pl = vl = 0.0
    with torch.no_grad():
        for i, (planes, move, mask, z) in enumerate(vloader):
            planes, move, mask, z = (t.to(dev) for t in (planes, move, mask, z))
            logits, v = net(planes)
            _, lp, lv = policy_value_loss(logits, v, move, z, mask)
            correct += (masked_log_softmax(logits, mask).argmax(1) == move).sum().item()
            pl += lp.item() * len(move)
            vl += lv.item() * len(move)
            n += len(move)
            if n >= 200_000:
                break
    meta = {"network": "ChessNet(residual_blocks=2, filters=64, tower='stand_in')",
            "parameters": count_parameters(net), "train_minutes": MINUTES, "train_samples": seen, "steps": step,
            "batch_size": 512, "optimizer": "AdamW lr 2e-3 wd 1e-4", "rows": str(ROWS),
            "val_positions": n, "val_top1": correct / n, "val_policy_loss": pl / n, "val_value_mse": vl / n}
    torch.save(net.cpu().state_dict(), OUT / "demo_net.pt")
    (OUT / "demo_net.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
