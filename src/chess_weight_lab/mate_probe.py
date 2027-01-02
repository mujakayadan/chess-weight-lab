"""Fit a single move-scoring row on frozen Qwen states, with or without one-ply facts."""

import argparse
import logging
from pathlib import Path

import chess
import numpy as np
import torch

from .mate_control import descriptors
from .mate_data import LESSONS, TEST, Puzzle, expand, load
from .mate_train import labels, save
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .program import bits

VIEWS = ("facts", "squares")
PENALTIES = (1e-5, 1e-3, 1e-1)
LOG = logging.getLogger(__name__)


def fact_text(values: tuple[int, ...]) -> str:
    king, capture, enemy, own, dx, dy, check, replies = values
    return f"King moved {king}. Capture available {capture}. Slider distance to black king {enemy}, to white king {own}. King gaps {dx} and {dy}. Check {check}. Legal replies {replies}."


def question(text: str) -> str:
    return f"Chess. {text} Is this the fastest move to force checkmate? Yes or No?\nAnswer:"


def prompts(p: Puzzle, view: str) -> list[str]:
    moves = p.options()
    if view == "squares":
        a, s, k = map(chess.square_name, p.state)
        prefix = f"White king {a}, {chess.piece_name(p.piece)} {s}. Black king {k}."
        texts = [f"{prefix} White plays {move}." for move in moves]
    elif view == "facts":
        texts = [fact_text(v) for v in descriptors(p, moves)]
    else:
        raise ValueError("Wrong candidate representation")
    return [question(t) for t in texts]


class Candidates:
    def __init__(self, model: FrozenModel, rows: list[list[str]]) -> None:
        unique = {}
        index = [unique.setdefault(s, len(unique)) for row in rows for s in row]
        texts = list(unique)
        LOG.info("Encoding %d unique prompts", len(texts))
        h = np.vstack([model.hidden(texts[i : i + 64]) for i in range(0, len(texts), 64)])
        self.x = torch.from_numpy(h[index]).cuda().double()
        self.lengths = [len(row) for row in rows]
        offsets = np.cumsum([0, *self.lengths])
        mapping = np.full((len(rows), max(self.lengths)), len(index), dtype=int)
        for i, n in enumerate(self.lengths):
            mapping[i, :n] = np.arange(offsets[i], offsets[i + 1])
        self.mapping = torch.from_numpy(mapping).cuda()

    def choices(self, w: torch.Tensor) -> np.ndarray:
        scores = self.x @ w
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid scores")
        return (
            torch.cat([scores, scores.new_tensor([-torch.inf])])[self.mapping]
            .argmax(dim=1)
            .cpu()
            .numpy()
        )

    def fit(self, answers: np.ndarray) -> list[torch.Tensor]:
        # Center each choice set so the fit targets relative scores within a board.
        x = torch.cat([b - b.mean(dim=0) for b in self.x.split(self.lengths)])
        target = x[
            self.mapping[
                torch.arange(len(answers), device="cuda"), torch.tensor(answers, device="cuda")
            ]
        ].sum(dim=0)
        gram = x.T @ x
        eye = torch.eye(len(gram), device="cuda", dtype=gram.dtype)
        return [torch.linalg.solve(gram + c * gram.trace() * eye, target) for c in PENALTIES]


@torch.no_grad()
def run(folder: Path) -> None:
    data = load(LESSONS, ("fit", "gate"))
    model = FrozenModel()
    records = {}
    for view in VIEWS:
        rows = [prompts(p, view) for p in data["fit"]]
        unique = len({s for row in rows for s in row})
        train = Candidates(model, rows)
        valid = Candidates(model, [prompts(p, view) for p in data["gate"]])
        weights = train.fit(labels(data["fit"]))
        gate = labels(data["gate"])
        masks = [bits(valid.choices(w) == gate) for w in weights]
        best = int(np.argmax([s.count("1") for s in masks]))
        path = folder / f"probe-{view}.npy"
        np.save(path, weights[best].cpu().numpy(), allow_pickle=False)
        records[view] = {
            "validation": masks,
            "selected": PENALTIES[best],
            "sha256": fingerprint(path),
            "unique": unique,
        }
        LOG.info("Selected %s on %d/64", view, masks[best].count("1"))
        del train, valid
    roots = load(TEST, ("test",))["test"]
    nodes = expand(roots)
    raw = torch.tensor(model.rows[0] - model.rows[1], device="cuda", dtype=torch.float64)
    for view in VIEWS:
        path = folder / f"probe-{view}.npy"
        if fingerprint(path) != records[view]["sha256"]:
            raise ValueError("Probe mismatch")
        w = torch.from_numpy(np.load(path, allow_pickle=False)).cuda()
        rows = [prompts(p, view) for p in nodes]
        test = Candidates(model, rows)
        records[view]["answers"] = test.choices(w).tolist()
        records[view]["original"] = test.choices(raw).tolist()
        del test
    save(
        folder / "probes.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "lessons": fingerprint(LESSONS),
            "test": fingerprint(TEST),
            "views": records,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
