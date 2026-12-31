"""Replay gate decisions and compute paired outcomes without a GPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from .capture import RANK, SEEDS, targets
from .model import MODEL, REVISION, fingerprint
from .paired_report import difference
from .pairs import Pair
from .program import ARMS, NAMES, accept, apply, decode, objective
from .scenes import PER_ROUND, ROOT, ROUNDS, SCENES, SIZES, SKILLS, load


def hits(row: dict, skill: str, split: str = "test") -> np.ndarray:
    item = row[skill]
    value = decode(item["hit"], SIZES[f"{split}_{skill}"])
    if (
        value.all(axis=1).sum() != item["pairs"]
        or not np.isfinite(item["loss"])
        or item["loss"] < 0
    ):
        raise ValueError("Bad aggregate")
    return value


def audit(trace: dict, arm: str, source: list[Pair]) -> tuple[dict, dict]:
    item = trace["arms"][arm]
    gate = trace["gate"]
    test = trace["test"]
    state = np.zeros((len(NAMES), RANK), dtype=int)
    if len(item["history"]) != ROUNDS:
        raise ValueError("Incomplete history")
    for i, r in enumerate(item["history"]):
        before = decode(r["original"], PER_ROUND)
        after = decode(r["mutant"], PER_ROUND)
        labels = targets(source[i * PER_ROUND : (i + 1) * PER_ROUND])
        if int(((before == labels) & (after != before)).sum()) != r["failures"]:
            raise ValueError("Invalid counterexample count")
        for skill in SKILLS:
            hits(r["gate"], skill, "gate")
        reference = trace["gate"] if arm == "reset" else gate
        approved = accept(reference, r["gate"]) and objective(r["gate"]) > objective(gate)
        if approved != r["accepted"] or approved != ("test" in r):
            raise ValueError("Decision mismatch")
        candidate = apply(np.zeros_like(state) if arm == "reset" else state, r["axes"], r["steps"])
        if approved:
            state, gate, test = candidate, r["gate"], r["test"]
    if not np.array_equal(state, item["state"]):
        raise ValueError("Checkpoint mismatch")
    return gate, test


def read(directory: Path) -> list[dict]:
    traces = []
    for seed in SEEDS:
        t = json.loads((directory / f"seed-{seed}.json").read_text(encoding="utf-8"))
        if (
            t["seed"] != seed
            or t["model"] != MODEL
            or t["revision"] != REVISION
            or t["dataset"] != fingerprint(SCENES)
            or set(t["arms"]) != set(ARMS)
        ):
            raise ValueError("Experiment mismatch")
        traces.append(t)
    return traces


def repairs(log: list[dict], check: dict, source: list[Pair]) -> dict:
    original = decode("".join(r["original"] for r in log), len(source))
    mutant = decode("".join(r["mutant"] for r in log), len(source))
    right = original == targets(source)
    failed = right & (original != mutant)
    result = {"original_correct": int(right.sum()), "failures": int(failed.sum())}
    for when in ("immediate", "final"):
        current = decode(check[when], len(source))
        result[when] = int(((current == original) & failed).sum())
        result[when + "_new_errors"] = int(((current != original) & right & ~failed).sum())
    return result


def fixed_comparison(traces: list[dict], checks: dict, source: list[Pair]) -> dict:
    labels = targets(source)
    failures = {"reset": [], "random_square": []}
    correct = 0
    for t in traces:
        originals = "".join(r["original"] for r in t["arms"]["reset"]["history"])
        right = decode(originals, len(source)) == labels
        correct += int(right.sum())
        for arm, rows in failures.items():
            prediction = decode(checks[str(t["seed"])]["fixed"][arm], len(source))
            rows.append(right & (prediction != labels))
    model = np.stack(failures["reset"]).astype(float)
    random = np.stack(failures["random_square"]).astype(float)
    delta = (model - random).mean(axis=(0, 2)) * 100
    draws = np.random.default_rng(151).choice(delta, size=(10000, len(delta))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "original_correct": correct,
        "model": int(model.sum()),
        "random": int(random.sum()),
        "per_attempt_gain_pp": [round(float(x), 2) for x in (delta.mean(), low, high)],
    }


def report(directory: Path) -> dict:
    traces = read(directory)
    source = load()["source"]
    parent = [t["test"] for t in traces]
    final = {"parent": parent}
    summary: dict = {}
    for arm in ARMS:
        outcomes = [audit(t, arm, source) for t in traces]
        final[arm] = [test for _, test in outcomes]
        logs = [t["arms"][arm]["history"] for t in traces]
        summary[arm] = {
            "failures": [sum(r["failures"] for r in log) for log in logs],
            "accepted": [sum(r["accepted"] for r in log) for log in logs],
            "gate_decoy": [gate["decoy"]["pairs"] for gate, _ in outcomes],
        }
    for skill in SKILLS:
        result = {
            arm: np.stack([hits(test, skill) for test in tests]) for arm, tests in final.items()
        }
        base = result["parent"]
        for arm, values in result.items():
            solved = values.all(axis=2)
            lost = base.all(axis=2) & ~solved
            gained = ~base.all(axis=2) & solved
            summary.setdefault(arm, {})[skill] = {
                "solved": solved.sum(axis=1).tolist(),
                "pair_pct": round(float(solved.mean() * 100), 2),
                "board_pct": round(float(values.mean() * 100), 2),
                "lost_pairs": int(lost.sum()),
                "gained_pairs": int(gained.sum()),
                "lost_answers": int((base & ~values).sum()),
                "self_minus_arm_pp": difference(result["self"], values),
            }
    replay = json.loads((directory / "repairs.json").read_text(encoding="utf-8"))
    summary["self"]["repairs"] = [
        repairs(t["arms"]["self"]["history"], replay[str(t["seed"])], source) for t in traces
    ]
    for skill in SKILLS:
        seen = []
        for trace in traces:
            start = hits(trace["test"], skill)
            lost = np.zeros_like(start)
            for row in trace["arms"]["self"]["history"]:
                if row["accepted"]:
                    lost |= start & ~hits(row["test"], skill)
            seen.append(int(lost.sum()))
        summary["self"][skill]["ever_lost_answers"] = seen
    summary["fixed"] = fixed_comparison(traces, replay, source)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    print(json.dumps(report(parser.parse_args().directory), indent=2))
