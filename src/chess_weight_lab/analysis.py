"""CPU-only analysis of the saved move indices. Bootstrap positions, not moves."""

import json
from pathlib import Path

import numpy as np

from .data import Position, read_data
from .experiment import SEEDS
from .model import validate_manifest

ARMS = ("frozen", "single", "reset", "random", "recursive", "gradient")


def losses(positions: list[Position], moves: list[list[int]], cap: int = 500) -> np.ndarray:
    rows = []
    for choices in moves:
        row = []
        for p, i in zip(positions, choices, strict=True):
            if type(i) is not int or i not in range(len(p.moves)):
                raise ValueError("Illegal move index")
            row.append(min(max(p.cp) - p.cp[i], cap))
        rows.append(row)
    return np.array(rows)


def interval(delta: np.ndarray, samples: np.ndarray) -> list[float]:
    bounds = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
    return [round(float(x), 2) for x in (delta.mean(), *bounds)]


def analyze(data: Path, directory: Path) -> dict:
    validate_manifest(data, directory)
    test = read_data(data)["test"]
    moves = json.loads((directory / "moves.json").read_text(encoding="utf-8"))
    samples = np.random.default_rng(83).integers(0, len(test), size=(10000, len(test)))
    result = {}
    gain = {}
    for mode in ("test", "blind"):
        means = {}
        metrics = {}
        for arm in ARMS:
            picks = moves[mode][arm]
            if len(picks) != (1 if arm in {"gradient", "frozen"} else SEEDS):
                raise ValueError(f"Incomplete {arm} predictions")
            cp = losses(test, picks)
            means[arm] = cp.mean(axis=0)
            metrics[arm] = {
                "mean_cp": round(float(cp.mean()), 2),
                "top_pct": round(float(100 * (cp == 0).mean()), 2),
                "blunder_pct": round(float(100 * (cp >= 200).mean()), 2),
            }
        comparisons = {
            arm: interval(means[arm] - means["recursive"], samples)
            for arm in ARMS
            if arm != "recursive"
        }
        gain[mode] = means["frozen"] - means["recursive"]
        result[mode] = {"metrics": metrics, "reduction_vs": comparisons}
    result["extra_gain_with_fen"] = interval(gain["test"] - gain["blind"], samples)
    return result
