"""Reinstall the self-written programs and retest the mistakes that led to them."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .capture import load_pairs, targets
from .internal import Tail
from .model import FrozenModel, fingerprint
from .pairs import BLOCKERS, Pair
from .program import apply, bits, decode
from .recursion_report import audit, read
from .recursive import ZERO, Writer
from .scenes import PER_ROUND, SKILLS, load, mutate


def mutations(source: list[Pair], history: list[dict]) -> list[Pair]:
    result = []
    for i, row in enumerate(history):
        chunk = source[i * PER_ROUND : (i + 1) * PER_ROUND]
        for j, pair in enumerate(chunk):
            result.append(mutate(pair, row["squares"][2 * j : 2 * j + 2]))
    return result


def corrections(writer: Writer, source: list[Pair], trace: dict) -> dict:
    fixed = {}
    # Reset always generates at the parent. Uniform square draws depend only on seed and round.
    for arm in ("reset", "random_square"):
        boards = mutations(source, trace["arms"][arm]["history"])
        fixed[arm] = bits(writer.tail.evaluate(writer.tail.cache(boards)) < 0)
    if fixed["reset"] != "".join(r["mutant"] for r in trace["arms"]["reset"]["history"]):
        raise ValueError("Parent prediction mismatch")
    history = trace["arms"]["self"]["history"]
    batches = writer.tail.cache(mutations(source, history))
    state = ZERO
    immediate = []
    for batch, row in zip(batches, history, strict=True):
        if bits(writer.tail.evaluate([batch]) < 0) != row["mutant"]:
            raise ValueError("Mutant replay mismatch")
        if row["accepted"]:
            state = apply(state, row["axes"], row["steps"])
            writer.install(state)
        immediate.append(bits(writer.tail.evaluate([batch]) < 0))
    return {
        "fixed": fixed,
        "immediate": "".join(immediate),
        "final": bits(writer.tail.evaluate(batches) < 0),
    }


@torch.no_grad()
def replay(parent: Path, directory: Path) -> None:
    traces = read(directory)
    pairs = load()
    old = load_pairs(BLOCKERS)
    evidence = json.loads((parent / "run.json").read_text(encoding="utf-8"))
    model = FrozenModel()
    tail = Tail(model)
    writer = Writer(model, tail)
    checks = {k: tail.cache(old[k]) for k in ("retention", "blocked", "decoy")}
    fresh = {k: tail.cache(pairs[f"test_{k}"]) for k in SKILLS}
    results = {}
    try:
        for t in traces:
            seed = t["seed"]
            path = parent / f"continue-{seed}.npz"
            if t["sha256"] != fingerprint(path):
                raise ValueError("Wrong starting checkpoint")
            writer.parent(path)
            ref = next(
                r["scores"]
                for r in evidence["runs"]
                if r["arm"] == "continue" and r["seed"] == seed
            )
            for k, batches in checks.items():
                np.testing.assert_array_equal(tail.evaluate(batches), ref[k])
            results[seed] = corrections(writer, pairs["source"], t)
            for arm, row in t["arms"].items():
                _, test = audit(t, arm, pairs["source"])
                writer.install(np.array(row["state"]))
                for skill, batches in fresh.items():
                    actual = tail.evaluate(batches)
                    hit = (actual < 0) == targets(pairs[f"test_{skill}"])
                    expected = decode(test[skill]["hit"], len(hit))
                    np.testing.assert_array_equal(hit, expected)
    finally:
        writer.restore()
    (directory / "repairs.json").write_text(
        json.dumps(results) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    replay(args.parent, args.directory)
