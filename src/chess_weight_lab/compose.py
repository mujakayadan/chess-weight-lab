"""Fit independent and joint attention updates on rook and bishop questions only."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .capture import RANK, ROUNDS, SEEDS
from .composition_data import (
    ARMS,
    DATA,
    PROBES,
    SOURCES,
    VIEWS,
    PathCase,
    adjacent,
    balanced,
    lessons,
    load,
)
from .internal import LR, Batch, Edit, Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .program import bits

LOG = logging.getLogger(__name__)
BATCH = 48


class Movement:
    def __init__(self, model: FrozenModel) -> None:
        self.tail = Tail(model)
        self.direction = torch.from_numpy(model.rows[0] - model.rows[1]).cuda()
        self.base = [p.weight.clone() for p in self.tail.projections]

    def margin(self, batch: Batch, full: bool = False) -> torch.Tensor:
        return self.tail.last_hidden(batch, full) @ self.direction

    @torch.no_grad()
    def predict(self, batches: list[Batch]) -> np.ndarray:
        scores = torch.cat([self.margin(b) for b in batches])
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite score")
        return (scores > 0).cpu().numpy()

    @torch.no_grad()
    def install(self, paths: list[Path], digests: dict[str, str]) -> None:
        weights = [w.float() for w in self.base]
        for path in paths:
            if fingerprint(path) != digests[path.stem]:
                raise ValueError("Adapter mismatch")
            with np.load(path, allow_pickle=False) as archive:
                for i, w in enumerate(weights):
                    left, right = (
                        torch.from_numpy(archive[f"{i}.{k}"]).cuda() for k in ("left", "right")
                    )
                    if left.shape != (w.shape[0], RANK) or right.shape != (RANK, w.shape[1]):
                        raise ValueError("Wrong movement adapter shape")
                    w.add_(left @ right)
        for p, w in zip(self.tail.projections, weights, strict=True):
            if not torch.isfinite(w).all():
                raise ValueError("Nonfinite weight")
            p.weight.copy_(w)


def fit(
    model: Movement,
    train: list[Batch],
    labels: np.ndarray,
    gate: list[Batch],
    truth: np.ndarray,
    output: Path,
    seed: int,
    shuffle: bool,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if shuffle:
        labels = np.random.default_rng(seed).permutation(labels)
    y = torch.tensor(labels, device="cuda", dtype=torch.float32)
    pos_weight = y.new_tensor(4.0)
    layers = model.tail.projections
    edits = nn.ModuleList([Edit(p.weight) for p in layers])
    optimizer = torch.optim.AdamW(edits.parameters(), lr=LR)
    history = []
    best = -1.0
    checkpoint = {}
    try:
        for p, e in zip(layers, edits, strict=True):
            nn.utils.parametrize.register_parametrization(p, "weight", e)
        for _ in range(ROUNDS):
            for i in rng.permutation(len(train)):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model.margin(train[i]), y[i * BATCH : (i + 1) * BATCH], pos_weight=pos_weight
                )
                loss.backward()
                nn.utils.clip_grad_norm_(edits.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            pred = model.predict(gate)
            score = balanced(pred, truth)
            history.append(bits(pred))
            if score > best:
                best = score
                checkpoint = {k: v.clone() for k, v in edits.state_dict().items()}
        edits.load_state_dict(checkpoint)
        fitted = bits(model.predict(train))
        np.savez(output, **{k: v.cpu().numpy() for k, v in checkpoint.items()})
        LOG.info("%s validation %.3f", output.stem, best)
        return {"validation": history, "fit": fitted, "sha256": fingerprint(output)}
    finally:
        for layer in layers:
            if nn.utils.parametrize.is_parametrized(layer, "weight"):
                nn.utils.parametrize.remove_parametrizations(
                    layer, "weight", leave_parametrized=False
                )


def teach(model: Movement, data: dict, view: str, folder: Path) -> dict:
    runs = {}
    for arm in (*SOURCES, "joint"):
        train, labels = lessons(data["fit"], arm, view)
        gate, truth = lessons(data["validation"], arm, view)
        order = np.random.default_rng(701).permutation(len(train))
        cache = model.tail.cache_texts([train[i] for i in order], BATCH)
        valid = model.tail.cache_texts(gate, BATCH)
        for name in ("joint", "shuffled") if arm == "joint" else (arm,):
            for seed in SEEDS:
                path = folder / f"{view}-{name}-{seed}.npz"
                runs[path.stem] = fit(
                    model, cache, labels[order], valid, truth, path, seed, name == "shuffled"
                )
        del cache, valid
    return runs


@torch.no_grad()
def evaluate(
    model: Movement,
    cases: list[PathCase],
    view: str,
    folder: Path,
    runs: dict,
    *,
    prefix: str,
    arms: tuple[str, ...],
) -> dict:
    model.install([], {})
    cache = {p: model.tail.cache_texts([c.prompt(view, p) for c in cases], BATCH) for p in PROBES}
    digests = {k: v["sha256"] for k, v in runs.items()}

    def scores() -> dict:
        first = cache["queen"][0]
        torch.testing.assert_close(model.margin(first), model.margin(first, full=True))
        return {p: bits(model.predict(batches)) for p, batches in cache.items()}

    results = {"original": scores()}
    for seed in SEEDS:
        for arm in arms:
            names = SOURCES if arm == "sum" else (arm,)
            model.install([folder / f"{prefix}-{name}-{seed}.npz" for name in names], digests)
            results[f"{arm}-{seed}"] = scores()
    return results


def run(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    data = load()
    base = FrozenModel()
    model = Movement(base)
    for view in VIEWS:
        runs = teach(model, data, view, folder)
        (folder / f"fit-{view}.json").write_text(json.dumps(runs), encoding="utf-8")
    for view in VIEWS:
        runs = json.loads((folder / f"fit-{view}.json").read_text(encoding="utf-8"))
        result = evaluate(model, data["test"], view, folder, runs, prefix=view, arms=(*ARMS, "sum"))
        trace = {
            "model": MODEL,
            "revision": REVISION,
            "device": base.device,
            "view": view,
            "torch": str(torch.__version__),
            "paths": fingerprint(DATA),
            "runs": runs,
            "test": result,
            "adjacent": evaluate(
                model, adjacent(), view, folder, runs, prefix=view, arms=("joint",)
            ),
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        }
        (folder / f"{view}.json").write_text(
            json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
