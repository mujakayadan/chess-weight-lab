"""Repeat frozen decoder blocks and score every candidate at four inference budgets."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .internal import Tail
from .mate_data import ROOT as MATES
from .mate_data import expand
from .mate_probe import VIEWS, fact_text, prompts, question
from .mate_report import check_data
from .mate_train import save
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .think_data import PASSES, ROOT, deeper, roots_text, vocabulary

LOG = logging.getLogger(__name__)


@torch.inference_mode()
def scores(tail: Tail, texts: list[str], weight: torch.Tensor) -> np.ndarray:
    chunks = []
    for start in range(0, len(texts), 64):
        (batch,) = tail.cache_texts(texts[start : start + 64], 64)
        hidden = batch.hidden
        rows = []
        for step in range(1, max(PASSES) + 1):
            for layer in tail.layers:
                hidden = layer(hidden, **batch.kwargs)
            if step in PASSES:
                # Feed the residual stream forward. Normalize only at the readout.
                last = tail.body.norm(hidden)[:, -1].float()
                if start == 0 and step == 1:
                    torch.testing.assert_close(last, tail.last_hidden(batch, full=True))
                rows.append(last.double() @ weight)
        chunks.append(torch.stack(rows).cpu().numpy())
        if start % 6400 == 0:
            LOG.info("Scored %d of %d prompts", min(start + 64, len(texts)), len(texts))
    values = np.hstack(chunks)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite recurrent score")
    return values


def run(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    previous = MATES / "probes.json"
    probes = json.loads(previous.read_text(encoding="utf-8"))
    roots = deeper()
    path = ROOT / "roots.json"
    if roots_text(roots) != path.read_text(encoding="utf-8"):
        raise ValueError("Puzzle manifest mismatch")
    old = expand(check_data())
    extra = sorted(set(expand(roots)) - set(old))
    tail = Tail(FrozenModel())
    if len(tail.layers) != 3:
        raise ValueError("Expected three decoder blocks")
    record = {
        "model": MODEL,
        "revision": REVISION,
        "roots": fingerprint(path),
        "probes": fingerprint(previous),
        "passes": PASSES,
        "views": {},
    }
    for view in VIEWS:
        probe = source / f"probe-{view}.npy"
        sha = fingerprint(probe)
        if sha != probes["views"][view]["sha256"]:
            raise ValueError("Probe mismatch")
        weight = torch.from_numpy(np.load(probe, allow_pickle=False)).cuda()
        index: dict[str, int] = {}
        groups = []
        for nodes in (old, extra):
            groups.append(
                [[index.setdefault(t, len(index)) for t in prompts(p, view)] for p in nodes]
            )
        # Keep the original batch boundaries to reproduce bfloat16 decisions.
        boundary = len({i for row in groups[0] for i in row})
        keys = []
        if view == "facts":
            keys = [index.setdefault(question(fact_text(v)), len(index)) for v in vocabulary()]
        texts = list(index)
        LOG.info("%s, %d unique prompts", view, len(texts))
        values = np.hstack(
            [scores(tail, part, weight) for part in (texts[:boundary], texts[boundary:]) if part]
        )
        if keys:
            save(output / "ranking.json", {"scores": values[0, keys].tolist()})
        answers = np.stack(
            [values[:, row].argmax(axis=1) for group in groups for row in group], axis=1
        )
        if answers[0, : len(old)].tolist() != probes["views"][view]["answers"]:
            raise ValueError("One pass did not reproduce Experiment 8")
        if fingerprint(probe) != sha:
            raise ValueError("Probe changed")
        LOG.info("Replicated %d decisions for %s", len(old), view)
        record["views"][view] = {"sha256": sha, "prompts": len(texts), "answers": answers.tolist()}
        save(output / "decisions.json", record)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
