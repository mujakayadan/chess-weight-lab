"""Search on fit and gate only. Freeze patches before evaluating the test set."""

import json
from pathlib import Path

import numpy as np

from .data import Boards, Position
from .edit import MENU, ROUNDS, Policy, Result, gradient, search
from .model import FrozenModel, patch, validate_manifest

SEEDS = 10


def replay(actions: list[int]) -> Policy:
    stream = iter(actions)
    return lambda _prompt, _letters: next(stream)


def trial(
    fit: Boards, gate: Boards, base: np.ndarray, policy: Policy, seed: int
) -> dict[str, Result]:
    edited = search(fit, gate, base, policy, seed)
    actions = [r["action"] for r in edited.trace]
    rng = np.random.default_rng(600 + seed)
    random_actions = rng.integers(0, len(MENU), size=ROUNDS).tolist()
    return {
        "recursive": edited,
        "reset": search(fit, gate, base, replay(actions), seed, reset=True),
        "single": search(fit, gate, base, replay(actions), seed, rounds=1),
        "random": search(fit, gate, base, replay(random_actions), seed),
    }


def load_boards(directory: Path, name: str, items: list[Position]) -> Boards:
    return Boards.pack(items, np.load(directory / f"{name}.npy", allow_pickle=False))


def run_search(
    data: Path, splits: dict[str, list[Position]], directory: Path, model: FrozenModel
) -> None:
    validate_manifest(data, directory)
    rows = np.load(directory / "rows.npy", allow_pickle=False)
    np.testing.assert_array_equal(model.rows, rows)
    base = rows[0] - rows[1]
    fit = load_boards(directory, "fit", splits["fit"])
    gate = load_boards(directory, "gate", splits["gate"])
    results = {"frozen": [Result(base, [])], "gradient": [gradient(fit, gate, base)]}
    for seed in range(SEEDS):
        for arm, outcome in trial(fit, gate, base, model.select, seed).items():
            results.setdefault(arm, []).append(outcome)
    model.verify_patch(splits["fit"][0], results["recursive"][0].weights - base)
    patches = {
        arm: np.stack([patch(rows, result.weights - base) for result in runs])
        for arm, runs in results.items()
    }
    np.savez(directory / "patches.npz", allow_pickle=False, **patches)
    log = {arm: [r.trace for r in runs] for arm, runs in results.items()}
    (directory / "traces.json").write_text(json.dumps(log) + "\n", encoding="utf-8")


def evaluate(test: list[Position], directory: Path) -> dict:
    # Persist chosen move indices for independent CPU-only reanalysis.
    predictions = {}
    with np.load(directory / "patches.npz", allow_pickle=False) as patches:
        for split in ("test", "blind"):
            boards = load_boards(directory, split, test)
            predictions[split] = {
                arm: [
                    (boards.choices(rows[0] - rows[1]) - boards.starts).tolist()
                    for rows in patches[arm]
                ]
                for arm in patches.files
            }
    return predictions
