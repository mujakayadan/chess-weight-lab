"""Replay the repair and retention conditions from recorded before/after answers."""

import argparse
import json
from pathlib import Path

import numpy as np

from .capture import SEEDS
from .model import MODEL, REVISION, fingerprint
from .paired_report import difference
from .program import decode
from .repair_data import ANCHORS, ARMS, DATA, ROOT, SIZES, TESTS
from .scenes import PER_ROUND, ROUNDS


def audit(log: dict, arm: str) -> tuple[dict, np.ndarray]:
    initial = decode(log["initial"], ANCHORS)
    memory = initial
    broken = 0
    admitted = 0
    fixed = 0
    triggered = []
    if len(log["rounds"]) != ROUNDS or len(log["squares"]) != ROUNDS:
        raise ValueError("Incomplete run")
    for row in log["rounds"]:
        source = decode(row["source"], PER_ROUND)
        mutant = decode(row["mutant"], PER_ROUND)
        faults = source & ~mutant
        broken += int(faults.sum())
        memory = np.concatenate((memory, source, mutant))
        trial = decode(row["candidate"], len(memory))
        scope = slice(-2 * PER_ROUND, None) if arm == "local" else slice(None)
        losses = memory[scope] & ~trial[scope]
        accept = bool(faults.any() and trial[-PER_ROUND:][faults].all() and not losses.any())
        if row["accepted"] != accept:
            raise ValueError("Invalid repair decision")
        triggered.append(faults)
        if accept:
            admitted += 1
            fixed += int(faults.sum())
            memory = trial
    end = memory[ANCHORS:].reshape(ROUNDS, 2, PER_ROUND, 2)
    final = int((end[:, 1] & np.stack(triggered)).sum())
    return {
        "initial": int(initial.sum()),
        "admitted": admitted,
        "triggers": broken,
        "repaired": fixed,
        "still_correct": final,
        "protected": int(memory.sum()),
        "lost_initial": int((initial & ~memory[:ANCHORS]).sum()),
    }, memory


def read(directory: Path) -> list[dict]:
    results = []
    for seed in SEEDS:
        trace = json.loads((directory / f"seed-{seed}.json").read_text(encoding="utf-8"))
        if (
            trace["seed"] != seed
            or trace["model"] != MODEL
            or trace["revision"] != REVISION
            or trace["sha256"] != fingerprint(DATA)
            or set(trace["arms"]) != set(ARMS)
        ):
            raise ValueError("Experiment mismatch")
        base = trace["arms"]["memory"]
        if any(
            log["squares"] != base["squares"] or log["initial"] != base["initial"]
            for log in trace["arms"].values()
        ):
            raise ValueError("Different input stream or starting policies")
        results.append(trace)
    return results


def restart_audit(directory: Path, traces: list[dict]) -> dict:
    restart = json.loads((directory / "recall.json").read_text(encoding="utf-8"))
    paths = []
    total = 0
    for trace in traces:
        info = restart[str(trace["seed"])]
        log = trace["arms"]["memory"]
        _, end = audit(log, "memory")
        path = info["trajectory"]
        if (
            info["replayed"] != end.size
            or info["protected"] != end.sum()
            or len(path) != ROUNDS + 1
            or path[0] != trace["tests"]["parent"]["test_mutant"]
            or path[-1] != trace["tests"]["memory"]["test_mutant"]
            or any(
                not r["accepted"] and path[j] != path[j + 1] for j, r in enumerate(log["rounds"])
            )
        ):
            raise ValueError("Invalid restart record")
        paths.append([decode(row, SIZES["test_source"]) for row in path])
        total += end.size
    rates = np.array(paths).all(axis=-1).mean(axis=(0, 2)) * 100
    return {"replayed": total, "mutant_pair_pct": rates.round(2).tolist()}


def report(directory: Path) -> dict:
    traces = read(directory)
    tests = {}
    sizes = {"single": 128, "test_mutant": SIZES["test_source"], **SIZES}
    for arm in ("parent", *ARMS):
        tests[arm] = {
            name: np.stack([decode(t["tests"][arm][name], sizes[name]) for t in traces])
            for name in TESTS
        }
    parent = tests["parent"]
    vulnerable = parent["test_source"] & ~parent["test_mutant"]
    summary = {}
    for arm, results in tests.items():
        row: dict = {}
        if arm != "parent":
            row["runs"] = [audit(t["arms"][arm], arm)[0] for t in traces]
        row["changed"] = {
            "vulnerable": int(vulnerable.sum()),
            "rescued": int((vulnerable & results["test_source"] & results["test_mutant"]).sum()),
            "new_errors": int((parent["test_mutant"] & ~results["test_mutant"]).sum()),
        }
        for name, hit in results.items():
            before = parent[name].all(axis=2)
            solved = hit.all(axis=2)
            row[name] = {
                "pairs": solved.sum(axis=1).tolist(),
                "pair_pct": round(float(solved.mean() * 100), 2),
                "board_pct": round(float(hit.mean() * 100), 2),
                "lost": int((before & ~solved).sum()),
                "gained": int((solved & ~before).sum()),
                "lost_answers": int((parent[name] & ~hit).sum()),
                "arm_minus_parent_pp": difference(hit, parent[name]),
                "memory_minus_arm_pp": difference(tests["memory"][name], hit),
            }
        summary[arm] = row
    summary["memory"]["restart"] = restart_audit(directory, traces)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    print(json.dumps(report(parser.parse_args().directory), indent=2))
