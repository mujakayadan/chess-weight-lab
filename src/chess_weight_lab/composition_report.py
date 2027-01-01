"""Recompute validation selection, paired transfer and length holdouts on CPU."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .capture import ROUNDS, SEEDS
from .composition_data import (
    ARMS,
    CASES,
    DATA,
    PROBES,
    ROOT,
    SOURCES,
    VIEWS,
    PathCase,
    adjacent,
    balanced,
    decisions,
    lessons,
    load,
)
from .lengths import LENGTHS, fold
from .model import MODEL, REVISION, fingerprint


def read(path: Path) -> dict:
    trace = json.loads(path.read_text(encoding="utf-8"))
    if trace["model"] != MODEL or trace["revision"] != REVISION:
        raise ValueError("Model mismatch")
    return trace


def selection(
    runs: dict,
    train: list[PathCase],
    gate: list[PathCase],
    view: str,
    prefix: str,
    arms: tuple[str, ...],
) -> dict:
    result = {}
    for arm in arms:
        _, truth = lessons(gate, arm, view)
        _, fit = lessons(train, arm, view)
        fit = fit[np.random.default_rng(701).permutation(len(fit))]
        for seed in SEEDS:
            name = f"{prefix}-{arm}-{seed}"
            row = runs[name]
            if len(row["validation"]) != ROUNDS or not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
                raise ValueError("Invalid training record")
            history = [balanced(decisions(v, len(truth)), truth) for v in row["validation"]]
            target = np.random.default_rng(seed).permutation(fit) if arm == "shuffled" else fit
            result[name] = {
                "epoch": int(np.argmax(history)) + 1,
                "validation": max(history),
                "fit": balanced(decisions(row["fit"], len(target)), target),
            }
    if set(runs) != set(result):
        raise ValueError("Unexpected training arms")
    return result


def predict(test: dict, arms: tuple[str, ...], size: int) -> dict:
    expected = {"original"} | {f"{a}-{s}" for a in arms for s in SEEDS}
    if set(test) != expected or any(set(r) != set(PROBES) for r in test.values()):
        raise ValueError("Invalid test arms")
    predictions = {}
    for arm in ("original", *arms):
        rows = [test["original" if arm == "original" else f"{arm}-{seed}"] for seed in SEEDS]
        masks = {p: np.stack([decisions(r[p], size) for r in rows]) for p in PROBES}
        masks["external"] = masks["rook"] | masks["bishop"]
        predictions[arm] = masks
    return predictions


def hits(predictions: dict, cases: list[PathCase]) -> dict:
    labels = {p: np.array([c.reaches(p) for c in cases]) for p in (*SOURCES, "queen")}
    if not np.array_equal(labels["queen"], labels["rook"] | labels["bishop"]):
        raise ValueError("Inconsistent movement labels")
    return {
        arm: {k: v == labels[k if k in SOURCES else "queen"] for k, v in row.items()}
        for arm, row in predictions.items()
    }


def pct(values: np.ndarray) -> float:
    return round(float(values.mean() * 100), 2)


def paired(a: np.ndarray, b: np.ndarray) -> list[float]:
    diff = (a.astype(float) - b).mean(axis=0)
    sample = np.random.default_rng(703).choice(diff, (10000, len(diff))).mean(axis=1)
    return [pct(diff), *np.round(100 * np.quantile(sample, [0.025, 0.975]), 2).tolist()]


def standard(trace: dict, data: dict, view: str) -> dict:
    if trace["paths"] != fingerprint(DATA) or trace["view"] != view:
        raise ValueError("Study mismatch")
    chosen = selection(trace["runs"], data["fit"], data["validation"], view, view, ARMS)
    test = data["test"]
    pred = predict(trace["test"], (*ARMS, "sum"), len(test))
    correct = hits(pred, test)
    rows = {}
    exact = {}
    for arm, probes in correct.items():
        rows[arm] = {}
        exact[arm] = {}
        for key, hit in probes.items():
            cases = hit.reshape(len(SEEDS), -1, len(CASES))
            perfect = cases.all(axis=2)
            exact[arm][key] = perfect
            rows[arm][key] = {
                "accuracy": pct(hit),
                "complete": pct(perfect),
                "by_seed": perfect.sum(axis=1).tolist(),
                "by_case": {label: pct(cases[:, :, i]) for i, label in enumerate(CASES)},
            }
    joint = exact["joint"]["queen"]
    contrasts = {arm: paired(joint, row["queen"]) for arm, row in exact.items() if arm != "joint"}
    contrasts.update(
        {key: paired(joint, exact["joint"][key]) for key in ("dax", "union", "external")}
    )
    steps = adjacent()
    one = hits(predict(trace["adjacent"], ("joint",), len(steps)), steps)
    seen = {c.prompt(view, "rook") for c in data["fit"]}
    return {
        "selected": chosen,
        "adjacent": {
            a: {"queen": pct(h["queen"]), "all_three": pct(h["rook"] & h["bishop"] & h["queen"])}
            for a, h in one.items()
        },
        "repeated_descriptions": sum(c.prompt(view, "rook") in seen for c in test),
        "scores": rows,
        "joint_minus_pp": contrasts,
        "joint_all_pieces": (joint & exact["joint"]["rook"] & exact["joint"]["bishop"])
        .sum(axis=1)
        .tolist(),
        "joint_agreement_with_or": pct(pred["joint"]["queen"] == pred["joint"]["external"]),
    }


def extrapolation(trace: dict, matched: bool = False) -> dict:
    if set(trace["folds"]) != {str(d) for d in LENGTHS}:
        raise ValueError("Missing length")
    result = {}
    pool = {}
    targets = []
    blocked = []
    for d in LENGTHS:
        train, gate, cases = fold(d, matched)
        targets.extend(c.reaches("queen") for c in cases)
        blocked.extend(c.obstructed() for c in cases)
        row = trace["folds"][str(d)]
        chosen = selection(row["runs"], train, gate, "distances", str(d), ("joint",))
        correct = hits(predict(row["test"], ("joint",), len(cases)), cases)
        scores = {}
        for arm, probes in correct.items():
            for key, hit in probes.items():
                name = f"{arm}_{key}"
                scores[name] = {"accuracy": pct(hit), "perfect_seeds": int(hit.all(axis=1).sum())}
                pool.setdefault(name, []).append(hit)
        result[d] = {"selected": chosen, "scores": scores, "cases": len(cases)}
    pooled = {k: np.concatenate(v, axis=1) for k, v in pool.items()}
    queen = pooled["joint_queen"]
    positive = np.array(targets)
    obstruction = np.array(blocked)
    return {
        "queen_counts": {
            name: [int(queen[:, mask].sum()), int(queen[:, mask].size)]
            for name, mask in {
                "valid": positive,
                "blocked": obstruction,
                "off_axis": ~(positive | obstruction),
            }.items()
        },
        "folds": result,
        "pooled": {k: pct(v) for k, v in pooled.items()},
        "queen_positive": pct(queen[:, positive]),
        "queen_negative": pct(queen[:, ~positive]),
        "queen_balanced": round(
            50 * float(queen[:, positive].mean() + queen[:, ~positive].mean()), 2
        ),
        "always_no": pct(~positive),
    }


def report(directory: Path = ROOT) -> dict:
    data = load()
    return {
        **{view: standard(read(directory / f"{view}.json"), data, view) for view in VIEWS},
        "lengths": extrapolation(read(directory / "lengths.json")),
        "matched": extrapolation(read(directory / "matched.json"), matched=True),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    print(json.dumps(report(parser.parse_args().directory), indent=2))
