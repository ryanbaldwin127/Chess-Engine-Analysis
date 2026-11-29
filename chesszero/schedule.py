"""Learning-rate schedule, a function of the fraction of the budget spent (docs/decisions.md #19, #28).

    lr(f) = peak * f / warmup                                   for f < warmup
    lr(f) = peak * (final + (1 - final) * (1 + cos(pi * t)) / 2), t = (f - warmup) / (1 - warmup)

where f = n_eval / B. Linear warm-up, then cosine decay to final * peak at f = 1.

The schedule depends only on n_eval / B, never on the condition's switch point p,
so it's identical in every condition and continuous across the switch from
supervised training to self-play. Branching the conditions from one supervised
run (#24) relies on this: a 25% run and the trunk get the same learning rate at
every n_eval.

The learner changes the rate every `lr_update_every` gradient steps, not every
step (CLAUDE.md, Engineering gotchas). Because the rate is recomputed from the
budget, a resumed run gets the right rate without saving any schedule state.
"""

import math


def learning_rate(fraction: float, peak: float, warmup: float = 0.01, final: float = 0.05) -> float:
    """Learning rate at budget fraction `fraction` (clipped to [0, 1])."""
    if peak <= 0 or not 0 <= warmup < 1 or not 0 <= final <= 1:
        raise ValueError("need peak > 0, 0 <= warmup < 1 and 0 <= final <= 1")
    f = min(max(fraction, 0.0), 1.0)
    if f < warmup:
        return peak * f / warmup
    t = (f - warmup) / (1 - warmup)
    return peak * (final + (1 - final) * 0.5 * (1 + math.cos(math.pi * t)))


def learning_rate_from_config(fraction: float, training: dict) -> float:
    return learning_rate(fraction, training["lr"], training["warmup_fraction"], training["final_lr_fraction"])
