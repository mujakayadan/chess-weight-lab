"""Let each current checkpoint generate its own challenges and attention edits."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .capture import RANK, SEEDS, prompts, targets
from .internal import Batch, Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint, single_token
from .pairs import Pair
from .program import ARMS, NAMES, SCALE, STEPS, accept, apply, best_step, bits, objective, score
from .scenes import PER_ROUND, ROUNDS, SCENES, SKILLS, load, mutate, options

LOG = logging.getLogger(__name__)
ZERO = np.zeros((len(NAMES), RANK), dtype=int)


class Writer:
    def __init__(self, model: FrozenModel, tail: Tail) -> None:
        self.model = model
        self.tail = tail
        self.base = [p.weight.clone() for p in tail.projections]
        self.factors = []

    def restore(self) -> None:
        for p, w in zip(self.tail.projections, self.base, strict=True):
            p.weight.copy_(w)

    def parent(self, path: Path) -> None:
        self.factors = []
        with np.load(path, allow_pickle=False) as f:
            for i, w in enumerate(self.base):
                a, b = (torch.from_numpy(f[f"{i}.{key}"]).cuda() for key in ("left", "right"))
                if (
                    a.shape != (w.shape[0], RANK)
                    or b.shape != (RANK, w.shape[1])
                    or not torch.isfinite(a).all()
                    or not torch.isfinite(b).all()
                ):
                    raise ValueError("Invalid parent factors")
                self.factors.append((a, b))
        self.install(ZERO)

    def install(self, state: np.ndarray) -> None:
        scales = torch.as_tensor(1 + SCALE * state, device="cuda", dtype=torch.float32)
        for i, (layer, w, (a, b)) in enumerate(
            zip(self.tail.projections, self.base, self.factors, strict=True)
        ):
            layer.weight.copy_(w.float() + (a * scales[i]) @ b)

    def decode(self, texts: list[str], choices: list[str]) -> list[str]:
        chars = sorted(set("".join(choices)))
        ids = [single_token(self.model.tokenizer, c) for c in chars]
        rows = self.model.net.get_output_embeddings().weight[ids].float().cpu().numpy()
        logits = self.model.hidden(texts) @ rows.T
        return [
            max(allowed, key=lambda c, row=row: row[chars.index(c)])
            for row, allowed in zip(logits, choices, strict=True)
        ]

    def generate(self, pairs: list[Pair], rng: np.random.Generator, random: bool) -> list[str]:
        legal = [list(options(fen, p.moves)) for p in pairs for fen in p.boards]
        if random:
            return [str(rng.choice(s)) for s in legal]
        texts = []
        for p in pairs:
            for problem in prompts(p)[::2]:
                texts.append(
                    problem.split("Answer:")[0]
                    + "Try to trick the solver. Add a friendly pawn that looks like a blocker but does not change the answer. Give its square only.\nSquare: "
                )
        files = self.decode(texts, ["".join(sorted({s[0] for s in allowed})) for allowed in legal])
        ranks = self.decode(
            [t + f for t, f in zip(texts, files, strict=True)],
            [
                "".join(s[1] for s in allowed if s[0] == f)
                for f, allowed in zip(files, legal, strict=True)
            ],
        )
        return [f + r for f, r in zip(files, ranks, strict=True)]

    def program(
        self, probes: list[list[float]], axes: list[int], rng: np.random.Generator, feedback: str
    ) -> list[int]:
        menus = [rng.permutation(STEPS).tolist() for _ in probes]
        texts = []
        for name, axis, loss, menu in zip(NAMES, axes, probes, menus, strict=True):
            mapping = ", ".join(f"{c}={v:+d}" for c, v in zip("ABCDE", menu, strict=True))
            task = (
                f"Edit your {name} attention weight, term {axis}. Minimize chess error. {feedback}\n"
                f"Measured loss for step -2: {loss[0]:.5f}, 0: {loss[1]:.5f}, +2: {loss[2]:.5f}. "
                "Intermediate steps are allowed. Lower loss is better. "
                f"Which update? {mapping}. Reply with the letter alone."
            )
            chat = self.model.tokenizer.apply_chat_template(
                [{"role": "user", "content": task}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if not isinstance(chat, str):
                raise TypeError("Expected rendered prompt")
            texts.append(chat)
        answers = self.decode(texts, ["ABCDE"] * len(texts))
        return [menu["ABCDE".index(c)] for menu, c in zip(menus, answers, strict=True)]


def probe(
    writer: Writer,
    state: np.ndarray,
    axes: list[int],
    batch: Batch,
    expected: np.ndarray,
    failed: np.ndarray,
) -> list[list[float]]:
    def measure(change: np.ndarray) -> float:
        writer.install(change)
        s = writer.tail.evaluate([batch])
        return float(np.logaddexp(0, (2 * expected - 1) * s)[failed].mean())

    baseline = measure(state)
    losses = []
    for i in range(len(axes)):
        steps = [0] * len(axes)
        steps[i] = -2
        minus = measure(apply(state, axes, steps))
        steps[i] = 2
        plus = measure(apply(state, axes, steps))
        losses.append([minus, baseline, plus])
    writer.install(state)
    return losses


def propose(
    writer: Writer,
    state: np.ndarray,
    pairs: list[Pair],
    batch: Batch,
    seed: int,
    index: int,
    arm: str,
    feedback: str,
) -> dict:
    rng = np.random.default_rng([seed, index])
    axes = rng.integers(RANK, size=len(NAMES)).tolist()
    writer.install(state)
    original = writer.tail.evaluate([batch]) < 0
    squares = writer.generate(pairs, rng, arm == "random_square")
    mutants = [mutate(p, squares[2 * i : 2 * i + 2]) for i, p in enumerate(pairs)]
    (altered,) = writer.tail.cache(mutants)
    choices = writer.tail.evaluate([altered]) < 0
    failed = (original == targets(pairs)) & (choices != original)
    record = {
        "axes": axes,
        "squares": squares,
        "original": bits(original),
        "mutant": bits(choices),
        "failures": int(failed.sum()),
    }
    if not failed.any():
        return {**record, "steps": [0] * len(axes), "probes": []}
    # The original answer is the target. Only verified right-to-wrong flips contribute.
    losses = probe(writer, state, axes, altered, original.astype(int), failed)
    if arm == "random_write":
        steps = rng.choice(STEPS, len(axes)).tolist()
    elif arm == "greedy":
        steps = [best_step(row) for row in losses]
    else:
        steps = writer.program(losses, axes, np.random.default_rng([seed, index, 1]), feedback)
    return {**record, "steps": steps, "probes": losses}


def evaluate(
    tail: Tail, cache: dict[str, list[Batch]], pairs: dict[str, list[Pair]], split: str
) -> dict:
    return {
        skill: score(tail.evaluate(cache[key]), targets(pairs[key]))
        for skill in SKILLS
        for key in [f"{split}_{skill}"]
    }


def loop(
    writer: Writer,
    cache: dict[str, list[Batch]],
    pairs: dict[str, list[Pair]],
    seed: int,
    arm: str,
    initial: dict,
) -> tuple[list[dict], np.ndarray]:
    state = ZERO
    current = initial
    history: list[dict] = []
    feedback = "First attempt."
    for i in range(ROUNDS):
        start = ZERO if arm == "reset" else state
        source = pairs["source"][i * PER_ROUND : (i + 1) * PER_ROUND]
        record = propose(writer, start, source, cache["source"][i], seed, i, arm, feedback)
        candidate = apply(start, record["axes"], record["steps"])
        writer.install(candidate)
        gate = evaluate(writer.tail, cache, pairs, "gate")
        keep = accept(initial if arm == "reset" else current, gate) and objective(gate) > objective(
            current
        )
        if keep:
            state, current = candidate, gate
        feedback = f"Last steps {record['steps']} were {'accepted' if keep else 'rejected'}. Keep old skills."
        history.append({**record, "gate": gate, "accepted": keep})
    LOG.info(
        "%d %s: %d failures, %d accepted",
        seed,
        arm,
        sum(r["failures"] for r in history),
        sum(r["accepted"] for r in history),
    )
    return history, state


@torch.no_grad()
def run(parent: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    pairs = load()
    model = FrozenModel()
    tail = Tail(model)
    cache = {k: tail.cache(v) for k, v in pairs.items() if not k.startswith("test_")}
    writer = Writer(model, tail)
    traces: list[dict] = []
    try:
        for seed in SEEDS:
            path = parent / f"continue-{seed}.npz"
            writer.parent(path)
            gate = evaluate(tail, cache, pairs, "gate")
            trace: dict = {"seed": seed, "sha256": fingerprint(path), "gate": gate, "arms": {}}
            for arm in ARMS:
                history, state = loop(writer, cache, pairs, seed, arm, gate)
                trace["arms"][arm] = {"history": history, "state": state.tolist()}
                np.save(output / f"{arm}-{seed}.npy", state, allow_pickle=False)
            traces.append(trace)
        # Holdout embeddings are first computed after all policies are locked.
        writer.restore()
        tests = {k: tail.cache(v) for k, v in pairs.items() if k.startswith("test_")}
        for trace in traces:
            writer.parent(parent / f"continue-{trace['seed']}.npz")
            trace["test"] = evaluate(tail, tests, pairs, "test")
            for arm, row in trace["arms"].items():
                state = ZERO
                for record in row["history"]:
                    if record["accepted"]:
                        state = apply(
                            ZERO if arm == "reset" else state, record["axes"], record["steps"]
                        )
                        writer.install(state)
                        record["test"] = evaluate(tail, tests, pairs, "test")
                np.testing.assert_array_equal(state, row["state"])
                writer.install(state)
                batch = tests["test_decoy"][0]
                torch.testing.assert_close(tail.score(batch), tail.score(batch, full=True))
            data = {
                "model": MODEL,
                "revision": REVISION,
                "dataset": fingerprint(SCENES),
                "device": model.device,
                "torch": str(torch.__version__),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                **trace,
            }
            (output / f"seed-{trace['seed']}.json").write_text(
                json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    finally:
        writer.restore()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.parent, args.output)
