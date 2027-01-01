"""Rank-one replacements for the final projection. All fitting uses seen boards."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .associative import Editor, Patch
from .capture import targets
from .internal import Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .pairs import Pair
from .program import bits
from .recursive import Writer
from .repair import restore
from .repair_data import PRIOR, history, seen_boards, study
from .repair_report import audit, read
from .rule_data import DATA, load
from .rules import describe, encode, induce, predict

LOG = logging.getLogger(__name__)


def leading(patch: Patch) -> Patch:
    """Truncated SVD of the update via a small core between two orthonormal bases."""
    qk, rk = torch.linalg.qr(patch.keys.T.double())
    qv, rv = torch.linalg.qr(patch.values.T.double())
    left, s, right = torch.linalg.svd(rk @ rv.T)
    return Patch((qk @ left[:, :1] * s[0]).T.float(), (qv @ right[:1].T).T.float())


def design(keys: Any, hidden: Any, direction: Any) -> tuple[Any, Any]:
    # Freeze the RMS denominator for the linear fit. Verify on the actual model.
    rms = hidden.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    rows = keys / rms
    scores = (hidden / rms) @ direction
    return (rows[:, 0] - rows[:, 1]) / 2, (scores[:, 0] - scores[:, 1]) / 2


def fit(x: Any, base: Any, direction: Any, answers: np.ndarray, margin: float) -> Patch:
    signs = torch.as_tensor(1 - 2 * answers, device=x.device, dtype=base.dtype)
    correction = signs * torch.clamp(margin - signs * base, min=0)
    rows = x.double()
    scale = rows.norm(dim=1).clamp_min(1e-10)
    rows = rows / scale[:, None]
    gram = rows @ rows.T
    gram.diagonal().add_(1e-9)
    dual = torch.linalg.solve(gram, correction.double() / scale)
    key = (dual @ rows).float()
    value = direction / direction.square().sum()
    if not torch.isfinite(key).all() or not torch.isfinite(value).all():
        raise ValueError("Invalid solution")
    return Patch(key[None], value[None])


def save(path: Path, patch: Patch) -> str:
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, keys=patch.keys.cpu().numpy(), values=patch.values.cpu().numpy())
    temp.replace(path)
    return fingerprint(path)


def train(
    writer: Writer,
    editor: Editor,
    record: dict,
    parent: dict,
    repairs: Path,
    output: Path,
    sets: dict,
    practice: list[Pair],
) -> dict:
    seed = record["seed"]
    tail = writer.tail
    empty = editor.patch
    state, mask, log = restore(repairs / f"memory-{seed}.npz", editor, writer)
    teacher = editor.patch
    if log != record["arms"]["memory"] or not np.array_equal(
        state, parent["arms"]["self"]["state"]
    ):
        raise ValueError("Mismatched teacher")
    np.testing.assert_array_equal(mask, audit(log, "memory")[1])
    seen = seen_boards(sets, parent, log)
    batches = tail.cache(seen)
    labels = targets(seen)
    answers = tail.evaluate(batches) < 0
    np.testing.assert_array_equal(answers == labels, mask)
    selected = mask.flatten()
    choices = answers.flatten().astype(int)
    features = encode(seen)
    rule = induce(features[selected], choices[selected])
    raw_rule = induce(features, choices)
    pseudo = predict(features, rule)
    extra = predict(encode(practice), rule)
    if (
        (pseudo < 0).any()
        or (extra < 0).any()
        or not np.array_equal(pseudo[selected], choices[selected])
    ):
        raise ValueError("No complete consistent rule")
    editor.patch = empty
    direction = tail.direction * tail.body.norm.weight.float()
    _, keys, h = editor.features(batches + tail.cache(practice))
    x, base = design(keys, h, direction)
    entries = {}
    shuffled = np.random.default_rng(seed).permutation(extra.reshape(-1, 2)).flatten()
    for arm, y in {
        "svd": None,
        "imitate": choices,
        "rule": pseudo,
        "shuffled": np.concatenate((pseudo, shuffled)),
        "practice": np.concatenate((pseudo, extra)),
    }.items():
        attempts = []
        for margin in (1.0, 2.0, 4.0):
            patch = (
                leading(teacher)
                if y is None
                else fit(x[: len(y)], base[: len(y)], direction, y, margin)
            )
            editor.patch = patch
            hit = (tail.evaluate(batches) < 0) == labels
            attempts.append(bits(hit))
            if y is None or np.array_equal(
                hit, mask if arm == "imitate" else pseudo.reshape(labels.shape) == labels
            ):
                break
        admitted = not (mask & ~hit).any()
        entry = {"attempts": attempts, "admitted": admitted}
        if admitted:
            entry["sha256"] = save(output / f"{arm}-{seed}.npz", patch)
        entries[arm] = entry
        LOG.info(
            "seed %s %s lost=%d correct=%d attempts=%d",
            seed,
            arm,
            (mask & ~hit).sum(),
            hit.sum(),
            len(attempts),
        )
    return {
        "seed": seed,
        "model": MODEL,
        "revision": REVISION,
        "data": fingerprint(DATA),
        "parent": parent["sha256"],
        "teacher": fingerprint(repairs / f"memory-{seed}.npz"),
        "device": writer.model.device,
        "torch": str(torch.__version__),
        "rank_terms": len(teacher.keys),
        "initial": bits(mask),
        "rule": describe(rule),
        "unfiltered": describe(raw_rule),
        "arms": entries,
    }


@torch.no_grad()
def run(parents: Path, repairs: Path, output: Path, prior: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    records = history(prior)
    sets = study()
    practice = load()["practice"]
    model = FrozenModel()
    writer = Writer(model, Tail(model))
    for record in read(repairs):
        seed = record["seed"]
        parent = records[seed]
        path = parents / f"continue-{seed}.npz"
        if fingerprint(path) != parent["sha256"]:
            raise ValueError("Wrong parent")
        writer.parent(path)
        editor = Editor(writer.tail)
        hook = editor.projection.register_forward_hook(editor.hook)
        try:
            trace = train(writer, editor, record, parent, repairs, output, sets, practice)
            (output / f"fit-{seed}.json").write_text(
                json.dumps(trace, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
            )
        finally:
            hook.remove()
            writer.restore()


def arguments(description: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("parents", type=Path)
    parser.add_argument("repairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", dest="prior", type=Path, default=PRIOR)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    run(**vars(arguments(__doc__)))
