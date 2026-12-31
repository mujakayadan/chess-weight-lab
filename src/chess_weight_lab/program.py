"""Constrained numerical writes to the parent's rank-one attention terms."""

import numpy as np

from .capture import RANK
from .scenes import SKILLS

ARMS = ("self", "random_square", "random_write", "greedy", "reset")
STEPS = (-2, -1, 0, 1, 2)
SCALE = 0.10
BOUND = 6
NAMES = ("query 25", "value 25", "query 26", "value 26")


def validate_state(state: np.ndarray) -> None:
    if (
        state.shape != (len(NAMES), RANK)
        or state.dtype.kind != "i"
        or np.any((state > BOUND) | (state < -BOUND))
    ):
        raise ValueError("Invalid parent state")


def apply(state: np.ndarray, axes: list[int], steps: list[int]) -> np.ndarray:
    if any(type(x) is not int for x in [*axes, *steps]):
        raise ValueError("Expected integers")
    if len(axes) != len(NAMES) or len(steps) != len(NAMES) or any(s not in STEPS for s in steps):
        raise ValueError("Expected four bounded integer writes")
    validate_state(state)
    changed = state.copy()
    for row, (axis, step) in enumerate(zip(axes, steps, strict=True)):
        if not 0 <= axis < state.shape[1]:
            raise ValueError("Invalid axis")
        changed[row, axis] = np.clip(int(state[row, axis]) + step, -BOUND, BOUND)
    return changed


def bits(values: np.ndarray) -> str:
    return "".join("1" if v else "0" for v in values.flat)


def decode(value: str, n: int) -> np.ndarray:
    if len(value) != n * 2 or set(value) - {"0", "1"}:
        raise ValueError("Invalid board outcomes")
    return np.array([c == "1" for c in value]).reshape(n, 2)


def score(margins: np.ndarray, labels: np.ndarray) -> dict:
    hit = (margins < 0) == labels
    return {
        "hit": bits(hit),
        "pairs": int(hit.all(axis=1).sum()),
        "loss": float(np.logaddexp(0, (2 * labels - 1) * margins).mean()),
    }


def accept(reference: dict, candidate: dict) -> bool:
    for skill in SKILLS[1:]:
        before, after = reference[skill]["hit"], candidate[skill]["hit"]
        if any(a == "1" and b == "0" for a, b in zip(before, after, strict=True)):
            return False
    return objective(candidate) > objective(reference)


def objective(gate: dict) -> tuple[int, float]:
    task = gate["decoy"]
    return task["pairs"], -task["loss"]


def best_step(losses: list[float]) -> int:
    return min((-2, 0, 2), key=lambda s: (losses[s // 2 + 1], abs(s)))
