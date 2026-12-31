"""Audit retention and rule induction, then compute paired transfer intervals on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from .capture import SEEDS, targets
from .model import MODEL, REVISION, fingerprint
from .paired_report import difference
from .program import bits, decode
from .repair_data import PRIOR, history, seen_boards, study
from .repair_data import ROOT as REPAIRS
from .repair_report import audit, read
from .rule_data import DATA, ROOT, TESTS, N, load
from .rules import ARMS, describe, encode, induce, permutation_check, predict

FACTOR_BYTES = (6144 + 2048) * 4


def check(trace: dict, original: dict, parent: dict) -> np.ndarray:
    log = original["arms"]["memory"]
    _, mask = audit(log, "memory")
    terms = sum(2 * len(r["steps"]) for r in log["rounds"] if r["accepted"])
    if (
        trace["seed"] != original["seed"]
        or trace["model"] != MODEL
        or trace["revision"] != REVISION
        or trace["data"] != fingerprint(DATA)
        or trace["rank_terms"] != terms
        or trace["parent"] != parent["sha256"]
        or trace["initial"] != bits(mask)
        or trace["replay"]["teacher"] != bits(mask)
        or set(trace["arms"]) != set(ARMS)
    ):
        raise ValueError("Mismatched source")
    expected = {"teacher", "base"}
    decode(trace["replay"]["base"], len(mask))
    for arm, row in trace["arms"].items():
        if not 1 <= len(row["attempts"]) <= (1 if arm == "svd" else 3):
            raise ValueError("Invalid attempt count")
        attempts = [decode(s, len(mask)) for s in row["attempts"]]
        allow = not (mask & ~attempts[-1]).any()
        if row["admitted"] != allow or ("sha256" in row) != allow:
            raise ValueError("Incorrect retention decision")
        if allow:
            expected.add(arm)
            if trace["replay"].get(arm) != row["attempts"][-1]:
                raise ValueError("Restart mismatch")
    if (
        set(trace["replay"]) != expected
        or set(trace["tests"]) != set(TESTS)
        or any(set(v) != expected for v in trace["tests"].values())
    ):
        raise ValueError("Missing or unauthorized evaluation")
    return mask


def induction(
    trace: dict, mask: np.ndarray, pairs: list, features: dict, labels: dict
) -> tuple[dict, dict]:
    x = encode(pairs)
    y = targets(pairs).flatten()
    keep = mask.flatten()
    raw = np.where(keep, y, 1 - y)
    before = decode(trace["replay"]["base"], len(pairs)).flatten()
    rule = induce(x[keep], raw[keep])
    unfiltered = induce(x, raw)
    if describe(rule) != trace["rule"] or describe(unfiltered) != trace["unfiltered"]:
        raise ValueError("Rule mismatch")
    choices = {name: predict(features[name], rule) for name in TESTS}
    summary = {
        "protected": describe(rule),
        "unfiltered": describe(unfiltered),
        "before_repairs": describe(induce(x, np.where(before, y, 1 - y))),
        "permutations": permutation_check(x, raw, rule, trace["seed"]),
        "abstentions": {name: int((v < 0).sum()) for name, v in choices.items()},
    }
    return summary, {k: v.reshape(-1, 2) == labels[k] for k, v in choices.items()}


def outcomes(traces: list[dict], symbolic: list[dict]) -> dict:
    common = set.intersection(*(set(t["replay"]) for t in traces))
    results = {
        arm: {name: np.stack([decode(t["tests"][name][arm], N) for t in traces]) for name in TESTS}
        for arm in sorted(common)
    }
    results["symbolic"] = {k: np.stack([s[k] for s in symbolic]) for k in TESTS}
    for splits in results.values():
        splits["joint"] = splits["pawn"] & splits["altered"]
        splits["all_three"] = splits["joint"] & splits["knight"]
    summary = {}
    for arm, splits in results.items():
        row = {}
        for name, hit in splits.items():
            teacher = results["teacher"][name]
            now = hit.all(axis=2)
            start = teacher.all(axis=2)
            row[name] = {
                "solved": now.sum(axis=1).tolist(),
                "percent": round(float(now.mean() * 100), 2),
                "lost": int((start & ~now).sum()),
                "gained": int((now & ~start).sum()),
                "vs_teacher": difference(hit, teacher),
            }
            if "practice" in results:
                row[name]["practice_minus_arm"] = difference(results["practice"][name], hit)
        summary[arm] = row
    return summary


def report(directory: Path = ROOT, repairs: Path = REPAIRS, prior: Path = PRIOR) -> dict:
    originals = read(repairs)
    parents = history(prior)
    sets = study()
    tests = load()
    features = {k: encode(tests[k]) for k in TESTS}
    labels = {k: targets(tests[k]) for k in TESTS}
    traces = []
    symbolic = []
    runs = []
    for seed, original in zip(SEEDS, originals, strict=True):
        trace = json.loads((directory / f"seed-{seed}.json").read_text(encoding="utf-8"))
        mask = check(trace, original, parents[seed])
        pairs = seen_boards(sets, parents[seed], original["arms"]["memory"])
        rules, scores = induction(trace, mask, pairs, features, labels)
        symbolic.append(scores)
        traces.append(trace)
        retention = {}
        for arm, row in trace["arms"].items():
            hit = decode(row["attempts"][-1], len(mask))
            retention[arm] = {
                "lost": int((mask & ~hit).sum()),
                "gained": int((~mask & hit).sum()),
                "admitted": row["admitted"],
                "attempts": len(row["attempts"]),
            }
        runs.append(
            {
                "seed": seed,
                "rules": rules,
                "protected": int(mask.sum()),
                "seen": int(mask.size),
                "original_bytes": trace["rank_terms"] * FACTOR_BYTES,
                "compact_bytes": FACTOR_BYTES,
                "retention": retention,
            }
        )
    return {"runs": runs, "transfer": outcomes(traces, symbolic)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--repairs", type=Path, default=REPAIRS)
    parser.add_argument("--history", type=Path, default=PRIOR)
    args = parser.parse_args()
    print(json.dumps(report(args.directory, args.repairs, args.history), indent=2))
