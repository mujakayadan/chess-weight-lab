"""Replay every attacker decision and test all legal defenses without model weights."""

import argparse
import json
import math
from pathlib import Path

import chess
import numpy as np

from .capture import SEEDS
from .mate_control import descriptors, predict
from .mate_data import LESSONS, ROOT, TEST, Puzzle, expand, load, solutions
from .mate_table import orbit
from .model import MODEL, REVISION, fingerprint

ARMS = ("one", "joint", "feedback", "replay")


def check_data() -> list[Puzzle]:
    data = load(LESSONS, ("fit", "gate")) | load(TEST, ("test",))
    seen = set()
    for roots in data.values():
        keys = {(p.piece, orbit(p.state)) for p in roots}
        tree = {(p.piece, orbit(p.state)) for p in expand(roots)}
        if len(keys) != len(roots) or tree & seen:
            raise ValueError("Solution tree overlap")
        seen.update(tree)
    for p in data["test"]:
        if p.remaining == 3 and len(p.replies(p.best()[0])) < 2:
            raise ValueError("Missing branching defense")
    return data["test"]


def audit_training(trace: dict) -> dict:
    if (
        trace["model"] != MODEL
        or trace["revision"] != REVISION
        or trace["data"] != fingerprint(LESSONS)
    ):
        raise ValueError("Training source mismatch")
    summary = {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}-{seed}"
            run = trace["arms"][name]
            rows = run["history"]
            n, m = (128, 32) if arm == "one" else (288, 64)
            expected = 4 if arm == "replay" else 5
            if len(rows) != expected:
                raise ValueError("Unexpected epoch count")
            for row in rows:
                if (
                    len(row["train"]) != n
                    or len(row["gate"]) != m
                    or set(row["train"] + row["gate"]) - {"0", "1"}
                ):
                    raise ValueError("Invalid history")
                replay = row["replay"]
                if (
                    len(replay) != (5 if arm == "replay" else 0)
                    or len(set(replay)) != len(replay)
                    or any(i not in range(16) for i in replay)
                ):
                    raise ValueError("Invalid rehearsal")
            if arm in ("feedback", "replay"):
                parent = summary[f"one-{seed}"]
                first = trace["arms"][f"one-{seed}"]["history"][parent["epoch"] - 1]
                if run["memory"] != first["train"]:
                    raise ValueError("Wrong memory")
            score = [r["gate"].count("1") for r in rows]
            i = score.index(max(score))
            summary[name] = {
                "epoch": i + 1,
                "validation": score[i],
                "fit": rows[i]["train"].count("1"),
            }
    if set(trace["arms"]) != set(summary):
        raise ValueError("Unexpected arm")
    return summary


def branches(roots: list[Puzzle]) -> dict[Puzzle, dict[str, list[Puzzle]]]:
    return {p: {m.uci(): p.replies(m) for m in p.best()} for p in expand(roots)}


def conversion(tree: dict, choices: dict[Puzzle, str]) -> dict[Puzzle, bool]:
    """A single failed defense refutes the policy, even when another line mates."""
    solved = {}
    for p in sorted(tree, key=lambda q: q.remaining):
        replies = tree[p].get(choices[p])
        solved[p] = replies is not None and all(solved[r] for r in replies)
    return solved


def uniform(tree: dict, options: dict) -> dict[Puzzle, float]:
    probabilities = {}
    for p in sorted(tree, key=lambda q: q.remaining):
        probabilities[p] = sum(
            math.prod(probabilities[r] for r in children) for children in tree[p].values()
        ) / len(options[p])
    return probabilities


def compare(a: np.ndarray, b: np.ndarray) -> list[float]:
    diff = (a.astype(float) - b).mean(axis=0)
    sample = np.random.default_rng(804).choice(diff, (10000, len(diff))).mean(axis=1)
    return np.round(100 * np.array([diff.mean(), *np.quantile(sample, [0.025, 0.975])]), 2).tolist()


def summarize(roots: list[Puzzle], answers: dict) -> dict:
    tree = branches(roots)
    options = {p: p.options() for p in tree}
    solved = {}
    first = {}
    for name, row in {**answers, "consequences": predict(list(tree))}.items():
        if len(row) != len(tree) or any(
            type(i) is not int or not 0 <= i < len(options[p])
            for p, i in zip(tree, row, strict=True)
        ):
            raise ValueError("Invalid move index")
        choices = {p: options[p][i] for p, i in zip(tree, row, strict=True)}
        solved[name] = conversion(tree, choices)
        first[name] = {p: choices[p] in tree[p] for p in roots}
    seen = {x for p in load(LESSONS, ("fit", "gate"))["fit"] for x in descriptors(p, p.options())}
    chance = uniform(tree, options)
    result = {}
    for depth in (1, 2, 3):
        group = [p for p in roots if p.remaining == depth]
        key = [p.best()[0] for p in group]
        king = [m.from_square == p.state[0] for p, m in zip(group, key, strict=True)]
        known = np.array(
            [descriptors(p, [m.uci()])[0] in seen for p, m in zip(group, key, strict=True)]
        )
        counts = [
            sum(chess.Move.from_uci(u).from_square == p.state[0] for u in options[p]) for p in group
        ]
        rows: dict[str, dict] = {}
        masks = {}
        for arm in (
            "original",
            *ARMS,
            "consequences",
            "raw_facts",
            "raw_squares",
            "probe_facts",
            "probe_squares",
        ):
            runs = [f"{arm}-{s}" for s in SEEDS] if arm in ARMS else [arm]
            correct = np.array([[first[a][p] for p in group] for a in runs])
            complete = np.array([[solved[a][p] for p in group] for a in runs])
            continuation = np.array(
                [
                    [all(solved[a][r] for r in next(iter(tree[p].values()))) for p in group]
                    for a in runs
                ]
            )
            masks[arm] = correct
            rows[arm] = {
                "first": correct.sum(1).tolist(),
                "complete": complete.sum(1).tolist(),
                "first_pct": round(100 * float(correct.mean()), 2),
                "complete_pct": round(100 * float(complete.mean()), 2),
                "novel_first": correct[:, ~known].sum(1).tolist(),
                "novel_complete": complete[:, ~known].sum(1).tolist(),
                "king_correct": int(correct[:, king].sum()),
                "slider_correct": int(correct[:, np.logical_not(king)].sum()),
                "complete_given_key": continuation.sum(1).tolist() if depth > 1 else None,
                "by_piece": {
                    chess.piece_name(piece): correct[:, [p.piece == piece for p in group]]
                    .sum(1)
                    .tolist()
                    for piece in (chess.ROOK, chess.QUEEN)
                },
            }
        for arm, row in rows.items():
            row["vs_original_pp"] = compare(masks[arm], masks["original"])
            if arm not in ("feedback", "replay"):
                continue
            row["lost_from_one"] = int((masks["one"] & ~masks[arm]).sum())
            row["gained_from_one"] = int((~masks["one"] & masks[arm]).sum())
        result[depth] = {
            "puzzles": len(group),
            "unseen_key_features": int((~known).sum()),
            "king_keys": sum(king),
            "checking_keys": sum(p.board().gives_check(m) for p, m in zip(group, key, strict=True)),
            "uniform_first_pct": round(
                100 * sum(1 / len(options[p]) for p in group) / len(group), 3
            ),
            "uniform_complete_pct": 100 * sum(chance[p] for p in group) / len(group),
            "king_first_pct": round(
                100
                * sum(
                    int(k) / n if n else 1 / len(options[p])
                    for k, n, p in zip(king, counts, group, strict=True)
                )
                / len(group),
                3,
            ),
            "scores": rows,
            "replay_minus_joint_pp": compare(masks["replay"], masks["joint"]),
        }
    return result


def report(folder: Path = ROOT) -> dict:
    training = folder / "training.json"
    selected = audit_training(json.loads(training.read_text(encoding="utf-8")))
    record = json.loads((folder / "decisions.json").read_text(encoding="utf-8"))
    if (
        record["training"] != fingerprint(training)
        or record["test"] != fingerprint(TEST)
        or set(record["answers"]) != {"original", *selected}
    ):
        raise ValueError("Decision source mismatch")
    probes = json.loads((folder / "probes.json").read_text(encoding="utf-8"))
    if (
        probes["model"] != MODEL
        or probes["revision"] != REVISION
        or probes["lessons"] != fingerprint(LESSONS)
        or probes["test"] != fingerprint(TEST)
        or set(probes["views"]) != {"squares", "facts"}
    ):
        raise ValueError("Probe source mismatch")
    for view, row in probes["views"].items():
        masks = row["validation"]
        if len(masks) != 3 or any(len(mask) != 64 or set(mask) - {"0", "1"} for mask in masks):
            raise ValueError("Bad probe validation")
        i = int(np.argmax([m.count("1") for m in masks]))
        if row["selected"] != (1e-5, 1e-3, 1e-1)[i]:
            raise ValueError("Wrong probe selection")
        record["answers"]["raw_" + view] = row["original"]
        record["answers"]["probe_" + view] = row["answers"]
    roots = check_data()
    return {"selected": selected, "depths": summarize(roots, record["answers"])}


def proofs(folder: Path = ROOT) -> str:
    roots = check_data()
    rows = json.loads((folder / "probes.json").read_text(encoding="utf-8"))["views"]["facts"][
        "answers"
    ]
    choices = {p: p.options()[i] for p, i in zip(expand(roots), rows, strict=True)}
    return solutions(roots, choices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument(
        "--proofs",
        action="store_true",
        help="Export completed Qwen lines to proofs.pgn in the selected directory",
    )
    args = parser.parse_args()
    study = report(args.directory)
    if args.proofs:
        (args.directory / "proofs.pgn").write_text(
            proofs(args.directory), encoding="utf-8", newline="\n"
        )
    print(json.dumps(study, indent=2))
