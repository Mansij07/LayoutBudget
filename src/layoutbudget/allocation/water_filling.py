"""Capacity-bounded proportional allocation with deterministic integer rounding."""

import numpy as np


def allocate(capacities, weights, budget: int) -> np.ndarray:
    cap = np.asarray(capacities)
    weight = np.asarray(weights, np.float64)
    if cap.ndim != 1 or cap.shape != weight.shape or (cap.size and cap.dtype.kind not in "iu"):
        raise ValueError("expected matching integer capacities and real weights")
    if np.any(cap < 0) or not np.isfinite(weight).all() or np.any(weight < 0):
        raise ValueError("invalid weights or capacities")
    if not isinstance(budget, (int, np.integer)) or isinstance(budget, bool) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if budget > sum(map(int, cap)):
        raise ValueError(
            f"insufficient content patch capacity: requested {budget}, available {sum(map(int, cap))}"
        )
    result = np.zeros(len(cap), dtype=np.int64)
    active = np.flatnonzero(cap)
    remaining = int(budget)
    while remaining:
        w = weight[active]
        if not w.any():
            w = cap[active].astype(float)
        w = w / w.max()
        shares = remaining * (w / w.sum())
        full = shares >= cap[active]
        if full.any():
            ids = active[full]
            result[ids] = cap[ids]
            remaining -= int(result[ids].sum())
            active = active[~full]
            continue
        floors = np.floor(shares).astype(np.int64)
        result[active] = floors
        residual = remaining - int(floors.sum())
        order = np.argsort(-(shares - floors), kind="stable")
        result[active[order[:residual]]] += 1
        break
    if result.sum() != budget or np.any(result > cap):
        raise ArithmeticError("integer allocation violated its postconditions")
    return result
