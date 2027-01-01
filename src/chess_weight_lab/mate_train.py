"""Train on shallow puzzles or separately evaluate frozen adapters on the test trees."""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .capture import SEEDS
from .internal import LR, Batch, Edit, Tail
from .mate_data import LESSONS, LETTERS, TEST, Puzzle, expand, load
from .model import MODEL, REVISION, FrozenModel, fingerprint, single_token
from .program import bits

LOG = logging.getLogger(__name__)
BATCH = 8


@dataclass
class Group:
    batch: Batch
    reverse: torch.Tensor
    valid: torch.Tensor


class Player:
    def __init__(self) -> None:
        base = FrozenModel()
        self.device = base.device
        self.tail = Tail(base)
        ids = [single_token(base.tokenizer, " " + c) for c in LETTERS]
        self.readout = base.net.get_output_embeddings().weight[ids].float()
        self.edits = nn.ModuleList([Edit(p.weight) for p in self.tail.projections])
        for p, e in zip(self.tail.projections, self.edits, strict=True):
            nn.utils.parametrize.register_parametrization(p, "weight", e)

    def cache(self, roots: list[Puzzle]) -> list[Group]:
        batches = self.tail.cache_texts([s for p in roots for s in p.prompts()], 2 * BATCH)
        sizes = torch.tensor([len(p.options()) for p in roots], device="cuda")
        indices = torch.arange(len(LETTERS), device="cuda")
        groups = []
        for i, batch in enumerate(batches):
            reverse = sizes[i * BATCH : (i + 1) * BATCH, None] - 1 - indices
            groups.append(Group(batch, reverse.clamp_min(0), reverse >= 0))
        return groups

    def logits(self, group: Group, full: bool = False) -> torch.Tensor:
        z = self.tail.last_hidden(group.batch, full) @ self.readout.T
        scores = (z[::2] + z[1::2].gather(1, group.reverse)) / 2
        return scores.masked_fill(~group.valid, -torch.inf)

    @torch.no_grad()
    def predict(self, cache: list[Group]) -> np.ndarray:
        scores = torch.cat([self.logits(g) for g in cache])
        if not torch.isfinite(scores.max(dim=1).values).all():
            raise ValueError("Invalid legal move scores")
        return scores.argmax(dim=1).cpu().numpy()

    def reset(self, seed: int) -> None:
        torch.manual_seed(seed)
        fresh = nn.ModuleList([Edit(p.weight) for p in self.tail.projections])
        self.edits.load_state_dict(fresh.state_dict())

    def restore(self, path: Path, digest: str) -> None:
        if fingerprint(path) != digest:
            raise ValueError("Adapter mismatch")
        with np.load(path, allow_pickle=False) as f:
            state = {k: torch.from_numpy(f[k]) for k in self.edits.state_dict()}
        if any(not torch.isfinite(w).all() for w in state.values()):
            raise ValueError("Invalid adapter")
        self.edits.load_state_dict(state)


def labels(roots: list[Puzzle]) -> np.ndarray:
    return np.array([p.options().index(p.best()[0].uci()) for p in roots])


def fit(
    player: Player,
    seed: int,
    arm: str,
    batches: list[Group],
    train: np.ndarray,
    validation: list[Group],
    gate: np.ndarray,
    path: Path,
) -> dict:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(player.edits.parameters(), lr=LR)
    targets = torch.tensor(train, device="cuda")
    history = []
    best = -1
    checkpoint = {}
    previous = player.predict(batches) == train
    memory = previous[:128].copy()
    for _ in range(4 if arm == "replay" else 5):
        indices = np.arange(len(batches))
        replay = []
        if arm in ("feedback", "replay"):
            indices = indices[128 // BATCH :]
            if arm == "replay":
                # Prioritize batches with forgotten mate-in-one answers.
                lost = (memory & ~previous[:128]).reshape(-1, BATCH).sum(axis=1)
                replay = np.argsort(-lost + rng.random(len(lost)))[:5].tolist()
                indices = np.concatenate((indices, replay))
        weights = np.ones(len(train)) if arm == "joint" else 1.0 + 2 * (~previous)
        importance = torch.tensor(weights, device="cuda", dtype=torch.float32)
        for i in rng.permutation(indices):
            section = slice(i * BATCH, (i + 1) * BATCH)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                player.logits(batches[i]), targets[section], reduction="none"
            )
            w = importance[section]
            ((loss * w).sum() / w.sum()).backward()
            nn.utils.clip_grad_norm_(player.edits.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        previous = player.predict(batches) == train
        passed = player.predict(validation) == gate
        history.append({"train": bits(previous), "gate": bits(passed), "replay": replay})
        if passed.sum() > best:
            best = int(passed.sum())
            checkpoint = {k: v.clone() for k, v in player.edits.state_dict().items()}
    player.edits.load_state_dict(checkpoint)
    np.savez(path, **{k: v.cpu().numpy() for k, v in checkpoint.items()})
    LOG.info("%s validation %d/%d", path.stem, best, len(gate))
    return {"history": history, "sha256": fingerprint(path), "memory": bits(memory)}


def train(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    data = load(LESSONS, ("fit", "gate"))
    player = Player()
    fit_set = sorted(data["fit"], key=lambda p: p.remaining)
    gate_set = sorted(data["gate"], key=lambda p: p.remaining)
    batches = player.cache(fit_set)
    validation = player.cache(gate_set)
    y, z = labels(fit_set), labels(gate_set)
    trace = {
        "model": MODEL,
        "revision": REVISION,
        "data": fingerprint(LESSONS),
        "device": player.device,
        "torch": str(torch.__version__),
        "arms": {},
    }
    runs = trace["arms"]
    for seed in SEEDS:
        for arm in ("one", "feedback", "replay", "joint"):
            if arm in ("feedback", "replay"):
                parent = f"one-{seed}"
                player.restore(folder / f"{parent}.npz", runs[parent]["sha256"])
            else:
                player.reset(seed)
            n, m = (128, 32) if arm == "one" else (len(y), len(z))
            name = f"{arm}-{seed}"
            runs[name] = fit(
                player,
                seed,
                arm,
                batches[: n // BATCH],
                y[:n],
                validation[: m // BATCH],
                z[:m],
                folder / f"{name}.npz",
            )
            trace["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            save(folder / "training.json", trace)


def save(path: Path, record: dict) -> None:
    path.write_text(
        json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def evaluate(folder: Path) -> None:
    path = folder / "training.json"
    trace = json.loads(path.read_text(encoding="utf-8"))
    if (
        trace["model"] != MODEL
        or trace["revision"] != REVISION
        or trace["data"] != fingerprint(LESSONS)
    ):
        raise ValueError("Wrong model or lessons")
    player = Player()
    valid = sorted(load(LESSONS, ("fit", "gate"))["gate"], key=lambda p: p.remaining)
    gate = player.cache(valid)
    truth = labels(valid)
    nodes = expand(load(TEST, ("test",))["test"])
    cache = player.cache(nodes)

    @torch.no_grad()
    def play() -> list[int]:
        torch.testing.assert_close(player.logits(cache[0]), player.logits(cache[0], full=True))
        return player.predict(cache).tolist()

    results = {"original": play()}
    for seed in SEEDS:
        for arm in ("one", "feedback", "replay", "joint"):
            name = f"{arm}-{seed}"
            run = trace["arms"][name]
            player.restore(folder / f"{name}.npz", run["sha256"])
            selected = max(run["history"], key=lambda s: s["gate"].count("1"))
            n = len(selected["gate"])
            if bits(player.predict(gate[: n // BATCH]) == truth[:n]) != selected["gate"]:
                raise ValueError("Reload mismatch")
            results[name] = play()
            LOG.info("Scored %s", name)
    save(
        folder / "decisions.json",
        {
            "training": fingerprint(path),
            "test": fingerprint(TEST),
            "answers": results,
            "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (train if args.action == "train" else evaluate)(args.folder)
