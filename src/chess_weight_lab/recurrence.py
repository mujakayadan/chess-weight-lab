"""Train one shared move update on short mates or replay sealed checkpoints on held-out trees."""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .mate_control import features
from .mate_data import LESSONS, Puzzle, expand, load
from .mate_data import ROOT as MATES
from .mate_probe import prompts
from .mate_report import check_data
from .mate_train import labels, save
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .program import bits
from .recurrence_data import ARMS, INTERVAL, MANIFEST, RUNS, UPDATES, evaluation
from .think_data import PASSES

LOG = logging.getLogger(__name__)
WIDTH = 64


@dataclass
class BoardSet:
    x: torch.Tensor
    anchor: torch.Tensor
    valid: torch.Tensor


def pack(rows: list[np.ndarray], weight: np.ndarray | None) -> BoardSet:
    lengths = np.array([len(row) for row in rows])
    offsets = np.cumsum(lengths) - lengths
    columns = np.arange(lengths.max())
    indices = np.where(columns < lengths[:, None], offsets[:, None] + columns, -1)
    idx = torch.as_tensor(indices, device="cuda")
    valid = idx >= 0
    flat = torch.from_numpy(np.concatenate(rows)).cuda().float()
    x = flat[idx]
    counts = valid.sum(1, keepdim=True)
    mean = (x * valid[:, :, None]).sum(1) / counts
    x = nn.functional.layer_norm(x - mean[:, None], (x.shape[-1],))
    anchor = torch.zeros_like(idx, dtype=torch.float32)
    if weight is not None:
        score = (flat.double() @ torch.from_numpy(weight).cuda())[idx]
        centered = score - (score * valid).sum(1, keepdim=True) / counts
        scale = ((centered.square() * valid).sum(1, keepdim=True) / counts).sqrt()
        anchor = (centered / scale.clamp_min(1e-6)).float()
    return BoardSet(x, anchor.masked_fill(~valid, -torch.inf), valid)


class Update(nn.Module):
    """Each candidate reads the current soft choice before updating its own state."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.project = nn.Sequential(nn.Linear(size, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.cell = nn.GRUCell(2 * WIDTH, WIDTH)
        self.read = nn.Linear(WIDTH, 1, bias=False)

    def forward(
        self, boards: BoardSet, steps: int, *, fixed_context: bool = False
    ) -> list[torch.Tensor]:
        x = self.project(boards.x)
        h = torch.zeros_like(x)
        scores = boards.anchor
        outputs = []
        context = None
        for _ in range(steps):
            if context is None or not fixed_context:
                context = scores.softmax(1).unsqueeze(1) @ (x + h)
            inputs = torch.cat((x, context.expand_as(x)), dim=-1)
            h = self.cell(inputs.flatten(0, 1), h.flatten(0, 1)).view_as(x)
            scores = boards.anchor + self.read(h).squeeze(-1)
            outputs.append(scores)
        return outputs


def encode(
    model: FrozenModel, roots: list[Puzzle], weight: np.ndarray, boundary: int = 0
) -> dict[str, BoardSet]:
    index: dict[str, int] = {}
    rows = [[index.setdefault(s, len(index)) for s in prompts(p, "facts")] for p in roots]
    texts = list(index)
    split = len({j for row in rows[:boundary] for j in row})
    # Match the original bfloat16 batch boundaries on the replication set.
    hidden = np.vstack(
        [
            model.hidden(group[i : i + 64])
            for group in (texts[:split], texts[split:])
            for i in range(0, len(group), 64)
        ]
    )
    LOG.info("Encoded %d prompts on %d boards", len(texts), len(rows))
    return {
        "qwen": pack([hidden[row] for row in rows], weight),
        "features": pack([features(p, p.options()) for p in roots], None),
    }


def view(data: dict[str, BoardSet], arm: str) -> BoardSet:
    return data["features" if arm == "features" else "qwen"]


def probe(path: Path) -> np.ndarray:
    expected = json.loads((MATES / "probes.json").read_text(encoding="utf-8"))["views"]["facts"][
        "sha256"
    ]
    if fingerprint(path) != expected:
        raise ValueError("Original probe mismatch")
    return np.load(path, allow_pickle=False)


@torch.no_grad()
def validation(net: Update, boards: BoardSet, depth: int, target: torch.Tensor) -> str:
    return bits((net(boards, depth)[-1].argmax(1) == target).cpu().numpy())


def fit(
    path: Path,
    seed: int,
    depth: int,
    train: BoardSet,
    gate: BoardSet,
    y: torch.Tensor,
    z: torch.Tensor,
) -> dict:
    torch.manual_seed(seed)
    net = Update(train.x.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = -1
    history = []
    for step in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = [nn.functional.cross_entropy(scores, y) for scores in net(train, depth)]
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % INTERVAL:
            continue
        mask = validation(net, gate, depth, z)
        history.append(mask)
        if mask.count("1") > best:
            best = mask.count("1")
            np.savez(path, **{k: v.cpu().numpy() for k, v in net.state_dict().items()})
    LOG.info("%s selected on %d/64", path.stem, best)
    return {"validation": history, "sha256": fingerprint(path)}


def train(folder: Path, source: Path) -> None:
    data = load(LESSONS, ("fit", "gate"))
    folder.mkdir(parents=True, exist_ok=False)
    weight = probe(source)
    model = FrozenModel()
    train_data = encode(model, data["fit"], weight)
    gate = encode(model, data["gate"], weight)
    y, z = [
        torch.as_tensor(labels(data[key]), device="cuda", dtype=torch.long)
        for key in ("fit", "gate")
    ]
    runs = {}
    for name, (arm, seed) in RUNS.items():
        runs[name] = fit(
            folder / f"{name}.npz", seed, ARMS[arm], view(train_data, arm), view(gate, arm), y, z
        )
    save(
        folder / "training.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "lessons": fingerprint(LESSONS),
            "probe": fingerprint(source),
            "runs": runs,
        },
    )


def match_scale(boards: BoardSet, early: torch.Tensor, late: torch.Tensor) -> torch.Tensor:
    """Give the early residual the late residual's spread without changing its direction."""

    def center(scores: torch.Tensor) -> torch.Tensor:
        diff = (scores - boards.anchor).masked_fill(~boards.valid, 0)
        mean = diff.sum(1, keepdim=True) / boards.valid.sum(1, keepdim=True)
        return (diff - mean).masked_fill(~boards.valid, 0)

    start = center(early)
    ratio = center(late).norm(dim=1, keepdim=True) / start.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return boards.anchor + start * ratio


@torch.no_grad()
def evaluate(folder: Path, source: Path) -> None:
    path = folder / "training.json"
    trace = json.loads(path.read_text(encoding="utf-8"))
    weight = probe(source)
    if trace["lessons"] != fingerprint(LESSONS) or trace["probe"] != fingerprint(source):
        raise ValueError("Training source mismatch")
    model = FrozenModel()
    gate = load(LESSONS, ("fit", "gate"))["gate"]
    valid = encode(model, gate, weight)
    z = torch.as_tensor(labels(gate), device="cuda")
    frozen = {}
    for name, (arm, _) in RUNS.items():
        checkpoint = folder / f"{name}.npz"
        record = trace["runs"][name]
        if fingerprint(checkpoint) != record["sha256"]:
            raise ValueError("Checkpoint mismatch")
        boards = view(valid, arm)
        net = Update(boards.x.shape[-1])
        with np.load(checkpoint, allow_pickle=False) as arrays:
            net.load_state_dict({k: torch.from_numpy(arrays[k]) for k in arrays.files})
        net.cuda().eval().requires_grad_(False)
        if validation(net, boards, ARMS[arm], z) != max(
            record["validation"], key=lambda s: s.count("1")
        ):
            raise ValueError("Validation mismatch")
        frozen[name] = net
    _, nodes = evaluation()
    test = encode(model, nodes, weight, len(expand(check_data())))
    answers = {}
    diagnostics = {}
    for name, net in frozen.items():
        boards = view(test, RUNS[name][0])
        rows = net(boards, max(PASSES))
        if not all(torch.isfinite(row[boards.valid]).all() for row in rows):
            raise ValueError("Nonfinite score")
        answers[name] = [rows[t - 1].argmax(1).tolist() for t in PASSES]
        if RUNS[name][0] == "shared":
            fixed = net(boards, 8, fixed_context=True)[-1]
            scaled = match_scale(boards, rows[1], rows[7])
            if not torch.isfinite(torch.stack([fixed, scaled])[:, boards.valid]).all():
                raise ValueError("Nonfinite diagnostic")
            diagnostics[name] = {
                "fixed": fixed.argmax(1).tolist(),
                "scaled": scaled.argmax(1).tolist(),
            }
        if fingerprint(folder / f"{name}.npz") != trace["runs"][name]["sha256"]:
            raise ValueError("Checkpoint changed")
    save(folder / "diagnostics.json", diagnostics)
    save(
        folder / "decisions.json",
        {
            "training": fingerprint(path),
            "roots": fingerprint(MANIFEST),
            "passes": PASSES,
            "anchor": test["qwen"].anchor.argmax(1).tolist(),
            "answers": answers,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    (train if args.mode == "train" else evaluate)(args.folder, args.probe)
