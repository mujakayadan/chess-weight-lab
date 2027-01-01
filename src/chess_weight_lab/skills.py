"""Two supervised edits with a frozen memory and validation floors for earlier skills."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .associative import Editor, Patch
from .capture import targets
from .consolidate import design, save
from .internal import Batch, Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .pairs import Pair
from .program import bits
from .recursive import Writer
from .repair_data import PRIOR, history, seen_boards, study
from .repair_report import read
from .skill_data import DATA, GATES, TESTS, load
from .skill_policy import choose
from .transfer import compact

LOG = logging.getLogger(__name__)


def proposal(
    editor: Editor, train: list[Batch], labels: np.ndarray, anchors: list[Batch], mask: np.ndarray
) -> torch.Tensor:
    """A ridge fit on new decisions with zero response on both orders of protected prompts."""
    direction = editor.tail.direction * editor.tail.body.norm.weight.float()
    _, x, h = editor.features(train)
    rows, base = design(x, h, direction)
    signs = torch.as_tensor(1 - 2 * labels.flatten(), device=rows.device)
    delta = signs * (1 - signs * base).clamp_min(0)
    count = len(rows)
    if anchors:
        _, protected, _ = editor.features(anchors)
        selected = protected[torch.as_tensor(mask.flatten(), device=rows.device)].flatten(0, 1)
        rows = torch.cat((rows, selected))
    rows = rows.double()
    scales = rows.norm(dim=1).clamp_min(1e-10)
    rows = rows / scales[:, None]
    gram = rows @ rows.T
    gram.diagonal()[:count].add_(0.002)
    gram.diagonal()[count:].add_(1e-9)
    rhs = torch.zeros_like(scales)
    rhs[:count] = delta.double() / scales[:count]
    return (torch.linalg.solve(gram, rhs) @ rows).float()[None]


def hit(tail: Tail, batches: list[Batch], pairs: list[Pair]) -> np.ndarray:
    return (tail.evaluate(batches) < 0) == targets(pairs)


def stage(
    editor: Editor, cache: dict, sets: dict, which: str, seen: list[Pair], memory: list[Batch]
) -> tuple[dict, Patch]:
    tail = editor.tail
    reference = editor.patch

    def score() -> dict:
        return {k: bits(hit(tail, cache["gate_" + k], sets["gate_" + k])) for k in GATES}

    prefix = ["fit_bishop", "fit_knight"]
    names = prefix if which == "defense" else ["fit_check"]
    cases = [p for k in names for p in sets[k]]
    train = [b for k in names for b in cache[k]]
    old = seen.copy()
    anchors = memory.copy()
    if which == "check":
        for k in prefix:
            old.extend(sets[k])
            anchors.extend(cache[k])
    mask = hit(tail, anchors, old)
    baseline = {"gate": score(), "memory": bits(mask), "train": bits(hit(tail, train, cases))}
    change = proposal(editor, train, targets(cases), anchors, mask)
    candidates = []
    patches = [reference]
    for strength in (0.125, 0.25, 0.5, 1.0, 2.0):
        editor.patch = Patch(reference.keys + strength * change, reference.values)
        patches.append(editor.patch)
        candidates.append(
            {
                "strength": strength,
                "gate": score(),
                "memory": bits(hit(tail, anchors, old)),
                "train": bits(hit(tail, train, cases)),
            }
        )
    index = choose(baseline, candidates, which)
    editor.patch = patches[index]
    LOG.info("%s selected %d", which, index)
    return {"baseline": baseline, "candidates": candidates, "choice": index}, editor.patch


def control(editor: Editor, cache: dict, sets: dict) -> Patch:
    for names in (("fit_bishop", "fit_knight"), ("fit_check",)):
        cases = [p for k in names for p in sets[k]]
        train = [b for k in names for b in cache[k]]
        key = proposal(editor, train, targets(cases), [], np.array([]))
        editor.patch = Patch(editor.patch.keys + key, editor.patch.values)
    return editor.patch


def train(
    writer: Writer,
    editor: Editor,
    cache: dict,
    sets: dict,
    prior: dict,
    record: dict,
    folder: Path,
    output: Path,
    seen: list[Pair],
) -> dict:
    seed = record["seed"]
    source = json.loads((folder / f"seed-{seed}.json").read_text(encoding="utf-8"))
    if (
        source["parent"] != prior["sha256"]
        or source["seed"] != seed
        or source["model"] != MODEL
        or source["revision"] != REVISION
    ):
        raise ValueError("Wrong student source")
    writer.install(np.array(prior["arms"]["self"]["state"]))
    digest = source["arms"]["imitate"]["sha256"]
    start = compact(folder / f"imitate-{seed}.npz", digest, editor)
    editor.patch = start
    memory = writer.tail.cache(seen)
    if bits(hit(writer.tail, memory, seen)) != source["replay"]["imitate"]:
        raise ValueError("Parent memory mismatch")
    stages = {}
    paths = {}
    for name in ("defense", "check"):
        row, patch = stage(editor, cache, sets, name, seen, memory)
        stages[name] = row
        paths[name] = save(output / f"{name}-{seed}.npz", patch)
    editor.patch = start
    free = control(editor, cache, sets)
    paths["free"] = save(output / f"free-{seed}.npz", free)
    return {
        "seed": seed,
        "model": MODEL,
        "revision": REVISION,
        "data": fingerprint(DATA),
        "parent": prior["sha256"],
        "initial": digest,
        "stages": stages,
        "patches": paths,
        "device": writer.model.device,
        "torch": str(torch.__version__),
    }


def evaluate(
    writer: Writer,
    editor: Editor,
    trace: dict,
    sets: dict,
    prior: dict,
    seen: list[Pair],
    folder: Path,
    output: Path,
) -> dict:
    seed = trace["seed"]
    tail = writer.tail
    patches = {
        "original": editor.patch,
        "parent": compact(folder / f"imitate-{seed}.npz", trace["initial"], editor),
    }
    for name, digest in trace["patches"].items():
        patches[name] = compact(output / f"{name}-{seed}.npz", digest, editor)
    results = {}
    for name in ("memory", "fit_bishop", "fit_knight", "fit_check", *TESTS):
        writer.restore()
        pairs = (
            seen if name == "memory" else sets[name if name.startswith("fit_") else "test_" + name]
        )
        batches = tail.cache(pairs)
        results[name] = {}
        for arm, patch in patches.items():
            if arm == "parent":
                writer.install(np.array(prior["arms"]["self"]["state"]))
            editor.patch = patch
            results[name][arm] = bits(hit(tail, batches, pairs))
            torch.testing.assert_close(tail.score(batches[0]), tail.score(batches[0], full=True))
        del batches
    return results


@torch.no_grad()
def run(parents: Path, folder: Path, output: Path, prior: Path, repairs: Path) -> None:
    records = history(prior)
    sources = read(repairs)
    old = study()
    sets = load()
    model = FrozenModel()
    writer = Writer(model, Tail(model))
    output.mkdir(parents=True, exist_ok=False)
    cache = {k: writer.tail.cache(v) for k, v in sets.items() if not k.startswith("test_")}
    traces = []
    for record in sources:
        seed = record["seed"]
        LOG.info("fitting %s", seed)
        path = parents / f"continue-{seed}.npz"
        if fingerprint(path) != records[seed]["sha256"]:
            raise ValueError("Parent mismatch")
        writer.parent(path)
        seen = seen_boards(old, records[seed], record["arms"]["memory"])
        editor = Editor(writer.tail)
        hook = editor.projection.register_forward_hook(editor.hook)
        try:
            trace = train(writer, editor, cache, sets, records[seed], record, folder, output, seen)
            traces.append((trace, seen))
            (output / f"fit-{seed}.json").write_text(json.dumps(trace), encoding="utf-8")
        finally:
            writer.restore()
            hook.remove()
    del cache
    for trace, seen in traces:
        seed = trace["seed"]
        LOG.info("testing %s", seed)
        writer.parent(parents / f"continue-{seed}.npz")
        editor = Editor(writer.tail)
        hook = editor.projection.register_forward_hook(editor.hook)
        try:
            trace["tests"] = evaluate(
                writer, editor, trace, sets, records[seed], seen, folder, output
            )
            trace["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            (output / f"seed-{seed}.json").write_text(
                json.dumps(trace, allow_nan=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        finally:
            writer.restore()
            hook.remove()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parents", "folder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--history", dest="prior", type=Path, default=PRIOR)
    parser.add_argument("--repairs", type=Path, default=Path("repair"))
    run(**vars(parser.parse_args()))
