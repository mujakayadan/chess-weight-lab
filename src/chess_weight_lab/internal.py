"""Train low-rank attention edits. Run from the repository root with the GPU extra."""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .capture import ARMS, RANK, ROUNDS, SEEDS, STAGE_TWO, feedback, load_pairs, prompts, targets
from .model import MODEL, REVISION, FrozenModel, fingerprint, single_token
from .pairs import BLOCKERS, DATA, Pair

BATCH = 16
LR = 0.001
BLOCKS = (25, 26)
LOG = logging.getLogger(__name__)


@dataclass
class Batch:
    hidden: Any
    kwargs: dict[str, Any]
    inputs: Any


class Edit(nn.Module):
    def __init__(self, weight: Any) -> None:
        super().__init__()
        rows, cols = weight.shape
        self.left = nn.Parameter(torch.zeros(rows, RANK, device="cuda"))
        self.right = nn.Parameter(torch.randn(RANK, cols, device="cuda") / cols**0.5)

    def forward(self, weight: Any) -> Any:
        return (weight.float() + self.left @ self.right).to(weight.dtype)


class Tail:
    def __init__(self, model: FrozenModel) -> None:
        model.net.requires_grad_(False)
        self.body = model.net.model
        self.tokenizer = model.tokenizer
        ids = [single_token(self.tokenizer, x) for x in (" A", " B")]
        a, b = model.net.get_output_embeddings().weight[ids].float()
        self.direction = a - b
        self.layers = self.body.layers[BLOCKS[0] :]
        self.projections = [
            getattr(self.body.layers[i].self_attn, name)
            for i in BLOCKS
            for name in ("q_proj", "v_proj")
        ]

    def cache(self, pairs: list[Pair]) -> list[Batch]:
        return self.cache_texts([s for pair in pairs for s in prompts(pair)], 4 * BATCH)

    def cache_texts(self, texts: list[str], batch_size: int) -> list[Batch]:
        batches = []

        def capture(_layer: Any, args: tuple, kwargs: dict) -> None:
            batches.append(Batch(args[0], kwargs, inputs))

        hook = self.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            with torch.no_grad():
                for i in range(0, len(texts), batch_size):
                    inputs = self.tokenizer(
                        texts[i : i + batch_size], return_tensors="pt", padding=True
                    ).to("cuda")
                    self.body(**inputs, use_cache=False)
        finally:
            hook.remove()
        return batches

    def last_hidden(self, batch: Batch, full: bool = False) -> Any:
        if full:
            hidden = self.body(**batch.inputs, use_cache=False).last_hidden_state
        else:
            hidden = batch.hidden
            for layer in self.layers:
                hidden = layer(hidden, **batch.kwargs)
            hidden = self.body.norm(hidden)
        return hidden[:, -1].float()

    def score(self, batch: Batch, full: bool = False) -> Any:
        logits = (self.last_hidden(batch, full) @ self.direction).view(-1, 2, 2)
        return (logits[:, :, 0] - logits[:, :, 1]) / 2

    def evaluate(self, batches: list[Batch]) -> np.ndarray:
        with torch.no_grad():
            margins = torch.cat([self.score(b) for b in batches])
            if not torch.isfinite(margins).all():
                raise ValueError("Nonfinite logits")
            return margins.cpu().numpy()

    def test(self, splits: dict[str, list[Batch]]) -> dict[str, list]:
        with torch.no_grad():
            batch = next(iter(splits.values()))[0]
            torch.testing.assert_close(self.score(batch), self.score(batch, full=True))
        return {k: self.evaluate(splits[k]).tolist() for k in splits}


def optimize(
    tail: Tail,
    edits: nn.ModuleList,
    cache: dict[str, list[Batch]],
    pairs: dict[str, list[Pair]],
    arm: str,
    seed: int,
) -> tuple[list[dict], dict, dict]:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(edits.parameters(), lr=LR)
    labels = targets(pairs["fit"], seed if arm == "shuffled" else None)
    gate = targets(pairs["gate"])
    sign = torch.tensor(1 - 2 * labels, device="cuda")
    weights = np.ones(len(labels), dtype=np.float32)
    history = []
    first = {}
    checkpoint = {}
    best = float("inf")
    for epoch in range(1, ROUNDS + 1):
        importance = torch.as_tensor(weights, device="cuda")
        for idx in rng.permutation(len(cache["fit"])):
            batch = cache["fit"][idx]
            section = slice(idx * BATCH, (idx + 1) * BATCH)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.softplus(-sign[section] * tail.score(batch)).mean(dim=1)
            (loss * importance[section]).mean().backward()
            nn.utils.clip_grad_norm_(edits.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        train = tail.evaluate(cache["fit"])
        if arm != "uniform":
            weights = feedback(train, labels)
        scores = tail.evaluate(cache["gate"])
        criterion = float(np.logaddexp(0, (2 * gate - 1) * scores).mean())
        record = {
            "round": epoch,
            "fit": int(((train < 0) == labels).all(axis=1).sum()),
            "gate": int(((scores < 0) == gate).all(axis=1).sum()),
            "loss": criterion,
        }
        history.append(record)
        LOG.info("%s %d %s", arm, seed, record)
        if epoch == 1:
            first = {k: v.detach().clone() for k, v in edits.state_dict().items()}
        if criterion < best:
            best = criterion
            checkpoint = {k: v.detach().clone() for k, v in edits.state_dict().items()}
    return history, first, checkpoint


def load_edits(folder: Path, seed: int, edits: nn.ModuleList) -> None:
    with np.load(folder / f"feedback-{seed}.npz", allow_pickle=False) as archive:
        state = {k: torch.from_numpy(archive[k]) for k in edits.state_dict()}
    if any(not torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Invalid edit weights")
    edits.load_state_dict(state)


def fit(
    tail: Tail,
    cache: dict[str, list[Batch]],
    pairs: dict[str, list[Pair]],
    arm: str,
    seed: int,
    folder: Path,
    parent: Path | None,
) -> dict:
    torch.manual_seed(seed)
    edits = nn.ModuleList([Edit(layer.weight) for layer in tail.projections])
    tests = {name: b for name, b in cache.items() if name not in ("fit", "gate")}
    result = {}
    if parent and arm == "continue":
        load_edits(parent, seed, edits)
    try:
        for layer, edit in zip(tail.projections, edits, strict=True):
            nn.utils.parametrize.register_parametrization(layer, "weight", edit)
        if arm == "continue":
            result["parent"] = tail.test(tests)
        history, first, checkpoint = optimize(tail, edits, cache, pairs, arm, seed)
        result["history"] = history
        result["selected"] = min(history, key=lambda r: r["loss"])["round"]
        if arm == "feedback":
            edits.load_state_dict(first)
            result["one"] = tail.test(tests)
        edits.load_state_dict(checkpoint)
        np.savez(
            folder / f"{arm}-{seed}.npz", **{k: v.cpu().numpy() for k, v in checkpoint.items()}
        )
        result["scores"] = tail.test(tests)
        return result
    finally:
        for layer in tail.projections:
            if nn.utils.parametrize.is_parametrized(layer, "weight"):
                nn.utils.parametrize.remove_parametrizations(
                    layer, "weight", leave_parametrized=False
                )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--continue-from", type=Path, help="Stage one directory for the blocker study"
    )
    args = parser.parse_args()
    parent = args.continue_from
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    pairs = load_pairs()
    path = DATA
    if parent:
        manifest = json.loads((parent / "run.json").read_text(encoding="utf-8"))
        if manifest["sha256"] != fingerprint(DATA) or manifest["revision"] != REVISION:
            raise ValueError("Parent dataset or model mismatch")
        path = BLOCKERS
        extra = load_pairs(path)
        for split in ("fit", "gate"):
            extra[split].extend(pairs[split][: len(extra[split])])
        pairs = extra
    model = FrozenModel()
    tail = Tail(model)
    cache = {}
    for name, split in pairs.items():
        cache[name] = tail.cache(split)
        LOG.info("Cached %s", name)
    tests = {name: b for name, b in cache.items() if name not in ("fit", "gate")}
    frozen = tail.test(tests)
    runs = []
    for seed in SEEDS:
        for arm in STAGE_TWO if parent else ARMS:
            result = fit(tail, cache, pairs, arm, seed, folder, parent)
            runs.append({"arm": arm, "seed": seed, **result})
            if tail.test(tests) != frozen:
                raise ValueError("Failed to restore frozen model")
            data = {
                "model": MODEL,
                "revision": REVISION,
                "sha256": fingerprint(path),
                "torch": str(torch.__version__),
                "device": model.device,
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "blocks": BLOCKS,
                "rank": RANK,
                "lr": LR,
                "batch": BATCH,
                "frozen": frozen,
                "runs": runs,
            }
            if parent:
                data["parent_sha256"] = fingerprint(parent / "run.json")
            (folder / "run.json").write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
                newline="\n",
            )


if __name__ == "__main__":
    main()
