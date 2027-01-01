"""Inputs and feedback for paired capture training."""

import json
from pathlib import Path

import chess
import numpy as np

from .pairs import BLOCKERS, DATA, FOLLOWUP, SIZES, Pair

RANK = 8
SEEDS = (31, 61, 97)
ROUNDS = 8
ARMS = ("feedback", "uniform", "shuffled")
STAGE_TWO = ("continue", "reset")


def load_pairs(path: Path = DATA) -> dict[str, list[Pair]]:
    sizes = FOLLOWUP if path == BLOCKERS else SIZES
    splits: dict[str, list[Pair]] = {name: [] for name in sizes}
    for row in json.loads(path.read_text(encoding="utf-8"))["pairs"]:
        pair = Pair(**row)
        splits[pair.split].append(pair)
    if {k: len(v) for k, v in splits.items()} != sizes:
        raise ValueError("Incomplete capture splits")
    return splits


def prompts(pair: Pair) -> list[str]:
    question = (
        "Which capture gives check?"
        if pair.split.endswith("_check")
        else "Which capture avoids immediate recapture?"
    )
    texts = []
    for fen in pair.boards:
        board = chess.Board(fen)
        sides = []
        for color in (chess.WHITE, chess.BLACK):
            pieces = [
                f"{chess.piece_name(kind)} {chess.square_name(sq)}"
                for kind in reversed(chess.PIECE_TYPES)
                for sq in board.pieces(kind, color)
            ]
            sides.append(chess.COLOR_NAMES[color].title() + ": " + ", ".join(pieces))
        turn = chess.COLOR_NAMES[board.turn].title()
        for a, b in (pair.moves, pair.moves[::-1]):
            texts.append(
                f"{sides[0]}\n{sides[1]}\n{turn} to move. {question}\nA: {a}\nB: {b}\nAnswer:"
            )
    return texts


def targets(pairs: list[Pair], shuffle_seed: int | None = None) -> np.ndarray:
    labels = np.array([p.labels() for p in pairs])
    if shuffle_seed is not None:
        labels = np.random.default_rng(shuffle_seed).permutation(labels)
    return labels


def feedback(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    failed = ((scores < 0) != labels).any(axis=1)
    weights = 1.0 + 2 * failed
    return (weights / weights.mean()).astype(np.float32)
