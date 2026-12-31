"""Cold-load the persistent memory and measure held-out behavior along its edit path."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .associative import Editor, Patch
from .capture import targets
from .internal import Tail
from .model import FrozenModel, fingerprint
from .pairs import Pair
from .program import bits
from .recursive import Writer
from .repair import restore
from .repair_data import PRIOR, alterations, history, inherited, study
from .repair_report import audit, read
from .scenes import PER_ROUND


def seen(sets: dict[str, list[Pair]], parent: dict, log: dict) -> list[Pair]:
    pairs = sets["anchors"] + inherited(parent)
    for i, squares in enumerate(log["squares"]):
        chunk = sets["source"][i * PER_ROUND : (i + 1) * PER_ROUND]
        pairs.extend(chunk)
        pairs.extend(alterations(chunk, squares))
    return pairs


def trajectory(editor: Editor, pairs: list[Pair], trace: dict) -> list[str]:
    tail = editor.tail
    batches = tail.cache(pairs)
    full = editor.patch
    count = 0
    answers = []
    for row in [None, *trace["arms"]["memory"]["rounds"]]:
        if row and row["accepted"]:
            count += 2 * len(row["steps"])
        editor.patch = Patch(full.keys[:count], full.values[:count])
        answers.append(bits((tail.evaluate(batches) < 0) == targets(pairs)))
    if (
        count != len(full.keys)
        or answers[0] != trace["tests"]["parent"]["test_mutant"]
        or answers[-1] != trace["tests"]["memory"]["test_mutant"]
    ):
        raise ValueError("Holdout replay mismatch")
    return answers


@torch.no_grad()
def recall(parents: Path, directory: Path, prior: Path = PRIOR) -> None:
    records = history(prior)
    model = FrozenModel()
    tail = Tail(model)
    writer = Writer(model, tail)
    sets = study()
    results = {}
    for trace in read(directory):
        seed = trace["seed"]
        path = parents / f"continue-{seed}.npz"
        if fingerprint(path) != records[seed]["sha256"]:
            raise ValueError("Wrong parent adapter")
        writer.parent(path)
        editor = Editor(tail)
        state, memory, log = restore(directory / f"memory-{seed}.npz", editor, writer)
        if log != trace["arms"]["memory"] or not np.array_equal(
            state, records[seed]["arms"]["self"]["state"]
        ):
            raise ValueError("Wrong repair checkpoint")
        _, expected = audit(log, "memory")
        np.testing.assert_array_equal(memory, expected)
        hook = editor.projection.register_forward_hook(editor.hook)
        try:
            pairs = seen(sets, records[seed], log)
            batches = tail.cache(pairs)
            hit = (tail.evaluate(batches) < 0) == targets(pairs)
            np.testing.assert_array_equal(hit, memory)
            del batches
            altered = alterations(sets["test_source"], trace["test_squares"])
            results[seed] = {
                "replayed": int(hit.size),
                "protected": int(hit.sum()),
                "trajectory": trajectory(editor, altered, trace),
            }
        finally:
            hook.remove()
            writer.restore()
    (directory / "recall.json").write_text(
        json.dumps(results) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--history", type=Path, default=PRIOR, help="Experiment 03 trace directory")
    args = parser.parse_args()
    recall(args.parents, args.directory, args.history)
