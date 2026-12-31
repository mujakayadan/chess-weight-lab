"""Recompute capture outcomes with paired uncertainty from saved model margins."""

import argparse
import json
from pathlib import Path

import chess
import numpy as np

from .capture import ARMS, ROUNDS, SEEDS, STAGE_TWO, load_pairs, targets
from .model import MODEL, REVISION, fingerprint
from .pairs import BLOCKERS, DATA, Pair


def read_run(path: Path, data: Path, arms: tuple[str, ...]) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    if run["model"] != MODEL or run["revision"] != REVISION or run["sha256"] != fingerprint(data):
        raise ValueError("Different model or dataset")
    expected = [(a, s) for s in SEEDS for a in arms]
    if [(r["arm"], r["seed"]) for r in run["runs"]] != expected:
        raise ValueError("Missing or reordered runs")
    for r in run["runs"]:
        hist = r["history"]
        if [h["round"] for h in hist] != list(range(1, ROUNDS + 1)) or r["selected"] != min(
            hist, key=lambda h: h["loss"]
        )["round"]:
            raise ValueError("Invalid checkpoint selection")
    return run


def outcomes(run: dict, split: str, labels: np.ndarray) -> dict[str, np.ndarray]:
    rows = {"frozen": [run["frozen"][split]]}
    for r in run["runs"]:
        rows.setdefault(r["arm"], []).append(r["scores"][split])
        for key in ("one", "parent"):
            if key in r:
                rows.setdefault(key, []).append(r[key][split])
    results = {}
    for name, values in rows.items():
        scores = np.asarray(values, dtype=float)
        n = 1 if name == "frozen" else len(SEEDS)
        if scores.shape != (n, *labels.shape) or not np.isfinite(scores).all():
            raise ValueError("Invalid score matrix")
        results[name] = (scores < 0) == labels
    return results


def difference(a: np.ndarray, b: np.ndarray) -> list[float]:
    delta = (a.all(axis=2).astype(float) - b.all(axis=2)).mean(axis=0) * 100
    samples = np.random.default_rng(151).choice(delta, size=(10000, len(delta))).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return [round(float(v), 2) for v in (delta.mean(), low, high)]


def unambiguous(pair: Pair) -> bool:
    """Does matching one rook coordinate identify exactly one target on each board?"""
    for fen in pair.boards:
        board = chess.Board(fen)
        square = chess.square_name(next(iter(board.pieces(chess.ROOK, not board.turn))))
        matches = [m[2] == square[0] or m[3] == square[1] for m in pair.moves]
        if sum(matches) != 1:
            return False
    return True


def summarize(run: dict, path: Path, method: str) -> dict:
    summary = {}
    for split, pairs in load_pairs(path).items():
        if split in ("fit", "gate"):
            continue
        hit = outcomes(run, split, targets(pairs))
        summary[split] = {}
        for name, correct in hit.items():
            stats = {
                "solved": correct.all(axis=2).sum(axis=1).tolist(),
                "pair_pct": round(float(correct.all(axis=2).mean() * 100), 2),
                "board_pct": round(float(correct.mean() * 100), 2),
            }
            if name != method:
                stats["gain_pp"] = difference(hit[method], correct)
            summary[split][name] = stats
        if split == "test":
            easy = np.array([unambiguous(pair) for pair in pairs])
            summary["coordinate_check"] = {
                key: {
                    "pairs": int(mask.sum()),
                    "feedback_solved": hit[method][:, mask].all(axis=2).sum(axis=1).tolist(),
                }
                for key, mask in [("unique", easy), ("ambiguous", ~easy)]
            }
    return summary


def report(first: Path, second: Path) -> dict:
    study = read_run(first, DATA, ARMS)
    challenge = read_run(second, BLOCKERS, STAGE_TWO)
    if challenge["parent_sha256"] != fingerprint(first):
        raise ValueError("Mismatched parent run")
    return {**summarize(study, DATA, "feedback"), **summarize(challenge, BLOCKERS, "continue")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, default=Path("counterfactual/run.json"))
    parser.add_argument("--second", type=Path, default=Path("counterfactual/followup.json"))
    args = parser.parse_args()
    print(json.dumps(report(args.first, args.second), indent=2))


if __name__ == "__main__":
    main()
