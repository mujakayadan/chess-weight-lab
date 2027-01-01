"""Hold out one entire displacement length at a time, including every blocker state."""

import argparse
import json
import logging
from pathlib import Path

import chess
import numpy as np

from .capture import SEEDS
from .composition_data import SIZES, PathCase, lessons
from .model import MODEL, REVISION

LENGTHS = tuple(range(2, 8))


def paths(length: int) -> list[PathCase]:
    if length not in LENGTHS:
        raise ValueError("Unknown length")
    rows = []
    for x in range(length + 1):
        for y in range(length + 1):
            if max(x, y) != length:
                continue
            end = chess.square(x, y)
            rows.append(PathCase(chess.A1, end, chess.H2 if end != chess.H2 else chess.G2))
            if chess.between(chess.A1, end):
                middle = chess.square(int(x > 0), int(y > 0))
                rows.append(PathCase(chess.A1, end, middle))
    return rows


def expand(lengths: list[int], count: int) -> list[PathCase]:
    """Match the primary task's five-case mix and number of optimizer steps."""
    rng = np.random.default_rng(704)
    rows = []
    for i in range(count):
        d = lengths[i % len(lengths)]
        straight = chess.square(d, 0) if i // len(lengths) % 2 else chess.square(0, d)
        diagonal = chess.square(d, d)
        short = int(rng.integers(1, d))
        off = chess.square(d, short) if rng.integers(2) else chess.square(short, d)
        rows.extend(
            [
                PathCase(chess.A1, straight, chess.B3),
                PathCase(chess.A1, diagonal, chess.B3),
                PathCase(
                    chess.A1, straight, chess.B1 if chess.square_rank(straight) == 0 else chess.A2
                ),
                PathCase(chess.A1, diagonal, chess.B2),
                PathCase(chess.A1, off, chess.B1),
            ]
        )
    return rows


def fold(
    length: int, matched: bool = False
) -> tuple[list[PathCase], list[PathCase], list[PathCase]]:
    gate = LENGTHS[(LENGTHS.index(length) + 1) % len(LENGTHS)]
    lengths = [d for d in LENGTHS if d not in (length, gate)]
    if matched:
        return expand(lengths, SIZES["fit"]), expand([gate], SIZES["validation"]), paths(length)
    train = [p for d in lengths for p in paths(d)]
    return train, paths(gate), paths(length)


def run(folder: Path, matched: bool) -> None:
    from .compose import BATCH, Movement, evaluate, fit
    from .model import FrozenModel

    name = "matched" if matched else "lengths"
    output = folder / name
    output.mkdir(parents=True, exist_ok=False)
    model = Movement(FrozenModel())
    records = {}
    for d in LENGTHS:
        train, gate, _ = fold(d, matched)
        texts, y = lessons(train, "joint", "distances")
        validation, truth = lessons(gate, "joint", "distances")
        order = np.random.default_rng(701).permutation(len(texts))
        batches = model.tail.cache_texts([texts[i] for i in order], BATCH)
        valid = model.tail.cache_texts(validation, BATCH)
        runs = {}
        for seed in SEEDS:
            path = output / f"{d}-joint-{seed}.npz"
            runs[path.stem] = fit(model, batches, y[order], valid, truth, path, seed, False)
        records[d] = {"runs": runs}
    for d in LENGTHS:
        records[d]["test"] = evaluate(
            model, paths(d), "distances", output, records[d]["runs"], prefix=str(d), arms=("joint",)
        )
    trace = {"model": MODEL, "revision": REVISION, "folds": records}
    (folder / f"{name}.json").write_text(
        json.dumps(trace, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--matched", action="store_true", help="Match the main study training and validation counts"
    )
    run(**vars(parser.parse_args()))
