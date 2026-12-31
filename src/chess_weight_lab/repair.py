"""Require complete repair and audit every previously correct answer before admission."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .associative import Editor, Patch
from .capture import RANK, SEEDS, targets
from .internal import Batch, Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .pairs import Pair
from .program import apply, bits, validate_state
from .recursive import Writer, probe
from .repair_data import ANCHORS, ARMS, DATA, PRIOR, TESTS, alterations, history, inherited, study
from .scenes import PER_ROUND, ROUNDS

LOG = logging.getLogger(__name__)


def save(path: Path, editor: Editor, state: np.ndarray, memory: np.ndarray, log: dict) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        keys=editor.patch.keys.cpu().numpy(),
        values=editor.patch.values.cpu().numpy(),
        state=state,
        memory=memory,
        log=json.dumps(log, allow_nan=False),
    )
    temporary.replace(path)


def restore(path: Path, editor: Editor, writer: Writer) -> tuple[np.ndarray, np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as f:
        k, v, state, memory, log = (
            f["keys"],
            f["values"],
            f["state"],
            f["memory"],
            json.loads(str(f["log"])),
        )
    rows, cols = editor.projection.weight.shape
    if (
        not isinstance(log, dict)
        or not isinstance(log.get("rounds"), list)
        or not 1 <= len(log["rounds"]) <= ROUNDS
        or memory.shape != (ANCHORS + 2 * PER_ROUND * len(log["rounds"]), 2)
        or k.dtype != np.float32
        or v.dtype != np.float32
        or k.ndim != 2
        or len(k) > 4 * PER_ROUND * ROUNDS
        or k.shape[1] != cols
        or v.shape != (len(k), rows)
        or not np.isfinite(k).all()
        or not np.isfinite(v).all()
        or memory.dtype != bool
    ):
        raise ValueError("Invalid memory checkpoint")
    validate_state(state)
    writer.install(state)
    editor.patch = Patch(torch.from_numpy(k).cuda(), torch.from_numpy(v).cuda())
    return state, memory, log


def narrow(
    writer: Writer,
    state: np.ndarray,
    index: int,
    seed: int,
    mutant: Batch,
    expected: np.ndarray,
    fail: np.ndarray,
) -> tuple[np.ndarray, list]:
    axes = np.random.default_rng([seed, index]).integers(RANK, size=4).tolist()
    losses = probe(writer, state, axes, mutant, expected, fail)
    steps = writer.program(
        losses, axes, np.random.default_rng([seed, index, 1]), "Repair every failure."
    )
    new = apply(state, axes, steps)
    writer.install(new)
    return new, steps


def train(
    writer: Writer,
    editor: Editor,
    seed: int,
    arm: str,
    path: Path,
    anchors: list[Batch],
    old: list[Pair],
    source: list[Pair],
    sources: list[Batch],
    stream: list[list[str]],
    parent: dict,
) -> dict:
    tail = writer.tail
    state = np.array(parent["arms"]["self"]["state"])
    writer.install(state)
    batches = list(anchors)
    labels = targets(old)
    before, features, _ = editor.features(batches)
    memory = (before < 0) == labels
    log: dict = {"initial": bits(memory), "rounds": []}
    for i in range(ROUNDS):
        chunk = source[i * PER_ROUND : (i + 1) * PER_ROUND]
        if arm == "memory":
            stream.append(writer.generate(chunk, np.random.default_rng([seed, i]), False))
        variants = alterations(chunk, stream[i])
        (mutant,) = tail.cache(variants)
        current = [sources[i], mutant]
        scores, x, h = editor.features(current)
        y = targets(chunk)
        clean, altered = np.split((scores < 0) == np.tile(y, (2, 1)), 2)
        failed = clean & ~altered
        batches.extend(current)
        labels = np.concatenate((labels, y, y))
        memory = np.concatenate((memory, clean, altered))
        features = torch.cat((features, x))
        old_patch = editor.patch
        trial = state
        steps = []
        if failed.any():
            if arm == "narrow":
                trial, steps = narrow(writer, state, i, seed, mutant, y, failed)
            else:
                protected = (
                    features[torch.as_tensor(memory.flatten(), device="cuda")]
                    if arm != "local"
                    else x[memory[-2 * PER_ROUND :].flatten()]
                )
                base, target = h.chunk(2)
                mask = failed.flatten()
                keys = x.chunk(2)[1][mask]
                steps = editor.propose(
                    writer, mutant, keys, protected, (base - target)[mask], failed, y, arm == "copy"
                )
        outcomes = (tail.evaluate(batches) < 0) == labels
        fixed = outcomes[-PER_ROUND:][failed]
        lost = memory & ~outcomes
        protected_losses = lost[-2 * PER_ROUND :] if arm == "local" else lost
        keep = bool(failed.any() and fixed.all() and not protected_losses.any())
        log["rounds"].append(
            {
                "source": bits(clean),
                "mutant": bits(altered),
                "steps": steps,
                "candidate": bits(outcomes),
                "accepted": keep,
            }
        )
        if keep:
            memory = outcomes
            state = trial
        else:
            editor.patch = old_patch
            writer.install(state)
        log["squares"] = stream[: i + 1]
        save(path, editor, state, memory, log)
        state, memory, log = restore(path, editor, writer)
        if not np.array_equal((tail.evaluate(batches) < 0) == labels, memory):
            raise ValueError("Reload changed answers")
        LOG.info(
            "%s %d round %d: %d/%d repaired, %d lost, keep=%s, memory=%d",
            arm,
            seed,
            i + 1,
            fixed.sum(),
            failed.sum(),
            lost.sum(),
            keep,
            memory.sum(),
        )
    return log


def evaluate(
    writer: Writer,
    parents: Path,
    output: Path,
    sets: dict[str, list[Pair]],
    traces: list[dict],
    records: dict[int, dict],
) -> None:
    tail = writer.tail
    tests = {k: tail.cache(sets[k]) for k in TESTS if k != "test_mutant"}
    for trace in traces:
        seed = trace["seed"]
        writer.parent(parents / f"continue-{seed}.npz")
        writer.install(np.array(records[seed]["arms"]["self"]["state"]))
        squares = []
        for i in range(0, len(sets["test_source"]), PER_ROUND):
            squares.extend(
                writer.generate(
                    sets["test_source"][i : i + PER_ROUND], np.random.default_rng(seed), False
                )
            )
        trace["test_squares"] = squares
        sets["test_mutant"] = alterations(sets["test_source"], squares)
        tests["test_mutant"] = tail.cache(sets["test_mutant"])
        result = {}
        for arm in ("parent", *ARMS):
            editor = Editor(tail)
            if arm != "parent":
                restore(output / f"{arm}-{seed}.npz", editor, writer)
            hook = editor.projection.register_forward_hook(editor.hook)
            try:
                result[arm] = {}
                for name, batches in tests.items():
                    margins = tail.evaluate(batches)
                    result[arm][name] = bits((margins < 0) == targets(sets[name]))
                    torch.testing.assert_close(
                        tail.score(batches[0]), tail.score(batches[0], full=True)
                    )
            finally:
                hook.remove()
        trace["tests"] = result
        trace["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        (output / f"seed-{seed}.json").write_text(
            json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )


@torch.no_grad()
def run(parents: Path, output: Path, prior: Path = PRIOR) -> None:
    records = history(prior)
    output.mkdir(parents=True, exist_ok=False)
    sets = study()
    model = FrozenModel()
    tail = Tail(model)
    writer = Writer(model, tail)
    sources = tail.cache(sets["source"])
    traces = []
    try:
        for seed in SEEDS:
            path = parents / f"continue-{seed}.npz"
            if fingerprint(path) != records[seed]["sha256"]:
                raise ValueError("Wrong starting adapter")
            writer.parent(path)
            old = sets["anchors"] + inherited(records[seed])
            anchors = tail.cache(old)
            stream = []
            trace = {
                "seed": seed,
                "model": MODEL,
                "revision": REVISION,
                "sha256": fingerprint(DATA),
                "device": model.device,
                "torch": str(torch.__version__),
                "arms": {},
            }
            for arm in ARMS:
                editor = Editor(tail)
                hook = editor.projection.register_forward_hook(editor.hook)
                try:
                    log = train(
                        writer,
                        editor,
                        seed,
                        arm,
                        output / f"{arm}-{seed}.npz",
                        anchors,
                        old,
                        sets["source"],
                        sources,
                        stream,
                        records[seed],
                    )
                    trace["arms"][arm] = log
                finally:
                    hook.remove()
            traces.append(trace)
        writer.restore()
        evaluate(writer, parents, output, sets, traces, records)
    finally:
        writer.restore()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=Path, default=PRIOR, help="Experiment 03 trace directory")
    args = parser.parse_args()
    run(args.parents, args.output, args.history)
