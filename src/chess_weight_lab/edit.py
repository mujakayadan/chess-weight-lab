"""One bounded output edit per round. The selector has no file or execution access."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import Boards

ROUNDS = 20
ACTIONS = ("all", "large errors", "missed captures", "bad captures")
STEPS = (0.25, 1.0)
MENU = tuple((group, step) for group in ACTIONS for step in STEPS)
LETTERS = "ABCDEFGH"
type Policy = Callable[[str, str], int]


@dataclass
class Result:
    weights: np.ndarray
    trace: list[dict]


def groups(fit: Boards, picks: np.ndarray) -> dict[str, np.ndarray]:
    bad = fit.loss[picks] > 0
    return dict(
        zip(
            ACTIONS,
            (
                bad,
                fit.loss[picks] >= 150,
                bad & fit.captures[fit.best] & ~fit.captures[picks],
                bad & ~fit.captures[fit.best] & fit.captures[picks],
            ),
            strict=True,
        )
    )


def rms(fit: Boards, w: np.ndarray) -> float:
    scores = fit.features @ w
    counts = np.bincount(fit.owners)
    center = np.add.reduceat(scores, fit.starts) / counts
    return float(np.sqrt(np.mean((scores - center[fit.owners]) ** 2)))


def proposal(
    fit: Boards,
    w: np.ndarray,
    base: np.ndarray,
    picks: np.ndarray,
    mask: np.ndarray,
    step: float,
    scale: float,
) -> np.ndarray:
    if not mask.any():
        return w.copy()
    difference = fit.features[fit.best[mask]] - fit.features[picks[mask]]
    direction = difference.mean(axis=0)
    magnitude = rms(fit, direction)
    if magnitude < 1e-8:
        return w.copy()
    delta = w - base + direction * (step * scale / magnitude)
    # Limit the entire patch, including inherited edits, to the base readout norm.
    factor = min(1.0, float(np.linalg.norm(base)) / max(float(np.linalg.norm(delta)), 1e-8))
    return base + delta * factor


def instruction(stats: dict[str, np.ndarray], history: list[dict], order: np.ndarray) -> str:
    menu = []
    for letter, i in zip(LETTERS, order, strict=True):
        group, step = MENU[i]
        menu.append(f"{letter} = {group}, {int(stats[group].sum())} examples, step {step}")
    past = [f"{row['group']} {row['step']} gain {row['gain']:.2f}" for row in history[-5:]]
    return (
        "Pick the next chess scoring weight edit. Reduce mean centipawn loss. "
        "Each action shifts scores toward engine choices over current errors. "
        "Larger steps change scores more. Positive gain means accepted. "
        "Try a different action after rejection.\nRecent trials:\n"
        + "\n".join(past)
        + "\nActions:\n"
        + "\n".join(menu)
        + "\nReturn one letter only."
    )


def search(
    fit: Boards,
    gate: Boards,
    base: np.ndarray,
    policy: Policy,
    seed: int,
    *,
    reset: bool = False,
    rounds: int = ROUNDS,
) -> Result:
    rng = np.random.default_rng(seed)
    scale = rms(fit, base)
    best = base.copy()
    cost = float(gate.losses(best).mean())
    trace = []
    for _ in range(rounds):
        w = base if reset else best
        picks = fit.choices(w)
        stats = groups(fit, picks)
        order = rng.permutation(len(MENU))
        action = policy(instruction(stats, trace, order), LETTERS)
        if action not in range(len(MENU)):
            raise ValueError("Invalid edit index")
        group, step = MENU[order[action]]
        candidate = proposal(fit, w, base, picks, stats[group], step, scale)
        loss = float(gate.losses(candidate).mean())
        gain = cost - loss
        if gain > 0:
            best = candidate
            cost = loss
        trace.append(
            {"action": int(action), "group": group, "step": step, "gain": gain, "gate": cost}
        )
    return Result(best, trace)


def gradient(fit: Boards, gate: Boards, base: np.ndarray) -> Result:
    """Rank-one supervised control: update the Yes-minus-No readout by softmax loss."""
    w = base.copy()
    best = base.copy()
    cost = float(gate.losses(best).mean())
    scale = rms(fit, base)
    trace = []
    for _ in range(ROUNDS):
        scores = fit.features @ w
        probs = np.exp(scores - np.maximum.reduceat(scores, fit.starts)[fit.owners])
        probs /= np.add.reduceat(probs, fit.starts)[fit.owners]
        probs[fit.best] -= 1
        direction = fit.features.T @ probs / len(fit.starts)
        w = w - direction * (0.25 * scale / max(rms(fit, direction), 1e-8))
        delta = w - base
        w = base + delta * min(
            1.0, float(np.linalg.norm(base)) / max(float(np.linalg.norm(delta)), 1e-8)
        )
        loss = float(gate.losses(w).mean())
        trace.append({"gain": cost - loss, "gate": min(cost, loss)})
        if loss < cost:
            best = w.copy()
            cost = loss
    return Result(best, trace)
