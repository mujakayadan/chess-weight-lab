"""Cold-load each compact candidate, check retention and measure transfer without a rule lookup."""

import json
from pathlib import Path

import numpy as np
import torch

from .associative import Editor, Patch
from .capture import SEEDS, targets
from .consolidate import arguments
from .internal import Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .program import bits
from .recursive import Writer
from .repair import restore
from .repair_data import history, seen_boards, study
from .rule_data import DATA, TESTS, load
from .rules import ARMS


def compact(path: Path, digest: str, editor: Editor) -> Patch:
    if fingerprint(path) != digest:
        raise ValueError("Patch digest mismatch")
    rows, cols = editor.projection.weight.shape
    with np.load(path, allow_pickle=False) as archive:
        k, v = archive["keys"], archive["values"]
    for a, width in ((k, cols), (v, rows)):
        if a.dtype != np.float32 or a.shape != (1, width) or not np.isfinite(a).all():
            raise ValueError("Invalid compact factors")
    return Patch(torch.from_numpy(k).cuda(), torch.from_numpy(v).cuda())


def evaluate(
    writer: Writer,
    editor: Editor,
    parent: dict,
    trace: dict,
    repairs: Path,
    output: Path,
    sets: dict,
    tests: dict,
) -> dict:
    seed = trace["seed"]
    teacher_path = repairs / f"memory-{seed}.npz"
    if fingerprint(teacher_path) != trace["teacher"]:
        raise ValueError("Teacher mismatch")
    tail = writer.tail
    empty = editor.patch
    state, mask, log = restore(teacher_path, editor, writer)
    if bits(mask) != trace["initial"] or not np.array_equal(state, parent["arms"]["self"]["state"]):
        raise ValueError("Inconsistent checkpoint")
    patches = {"teacher": editor.patch, "base": empty}
    for arm, row in trace["arms"].items():
        if row["admitted"]:
            patches[arm] = compact(output / f"{arm}-{seed}.npz", row["sha256"], editor)
    pairs = seen_boards(sets, parent, log)
    memories = tail.cache(pairs)
    replay = {}
    for arm, patch in patches.items():
        editor.patch = patch
        hit = bits((tail.evaluate(memories) < 0) == targets(pairs))
        if arm != "base":
            expected = trace["initial"] if arm == "teacher" else trace["arms"][arm]["attempts"][-1]
            if hit != expected:
                raise ValueError("Cold reload mismatch")
        replay[arm] = hit
    del memories
    results = {}
    for name in TESTS:
        batches = tail.cache(tests[name])
        results[name] = {}
        labels = targets(tests[name])
        for arm, patch in patches.items():
            editor.patch = patch
            margins = tail.evaluate(batches)
            torch.testing.assert_close(tail.score(batches[0]), tail.score(batches[0], full=True))
            results[name][arm] = bits((margins < 0) == labels)
    return {
        "replay": replay,
        "tests": results,
        "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
    }


@torch.no_grad()
def run(parents: Path, repairs: Path, output: Path, prior: Path) -> None:
    records = history(prior)
    sets = study()
    tests = load()
    traces = [
        json.loads((output / f"fit-{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS
    ]
    model = FrozenModel()
    writer = Writer(model, Tail(model))
    for seed, trace in zip(SEEDS, traces, strict=True):
        path = parents / f"continue-{seed}.npz"
        if (
            set(trace["arms"]) != set(ARMS)
            or trace["seed"] != seed
            or trace["model"] != MODEL
            or trace["revision"] != REVISION
            or trace["data"] != fingerprint(DATA)
            or trace["parent"] != fingerprint(path)
            or trace["parent"] != records[seed]["sha256"]
        ):
            raise ValueError("Experiment mismatch")
        writer.parent(path)
        editor = Editor(writer.tail)
        hook = editor.projection.register_forward_hook(editor.hook)
        try:
            test = evaluate(writer, editor, records[seed], trace, repairs, output, sets, tests)
            (output / f"seed-{seed}.json").write_text(
                json.dumps({**trace, **test}, allow_nan=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        finally:
            hook.remove()
            writer.restore()


if __name__ == "__main__":
    run(**vars(arguments(__doc__)))
