"""Select a short conjunction that predicts a recapture from board geometry."""

from collections.abc import Iterator
from itertools import combinations, product

import chess
import numpy as np

from .pairs import Pair
from .scenes import defender

ARMS = ("svd", "imitate", "rule", "shuffled", "practice")
FEATURES = ("axis", "rank", "file", "diagonal", "near", "between", "past", "lower", "white")
Rule = tuple[int, ...]


def features(fen: str, moves: list[str]) -> list[list[bool]]:
    board = chess.Board(fen)
    origin = defender(board)
    result = []
    for uci in moves:
        move = chess.Move.from_uci(uci)
        target = move.to_square
        dx = abs(chess.square_file(origin) - chess.square_file(target))
        dy = abs(chess.square_rank(origin) - chess.square_rank(target))
        occupied = board.occupied & ~chess.BB_SQUARES[move.from_square]
        beyond = any(
            chess.between(origin, s) & chess.BB_SQUARES[target]
            for s in chess.scan_forward(occupied)
        )
        result.append(
            [
                dx * dy == 0,
                dy == 0,
                dx == 0,
                dx == dy,
                max(dx, dy) <= 2,
                bool(chess.between(origin, target) & occupied),
                beyond,
                target < origin,
                board.turn,
            ]
        )
    return result


def encode(pairs: list[Pair]) -> np.ndarray:
    return np.array([features(f, p.moves) for p in pairs for f in p.boards])


def predict(x: np.ndarray, rule: Rule) -> np.ndarray:
    unsafe = np.ones(x.shape[:2], dtype=bool)
    for literal in rule:
        unsafe &= x[:, :, abs(literal) - 1] == (literal > 0)
    return np.where(unsafe[:, 0] == unsafe[:, 1], -1, unsafe[:, 0].astype(int))


def candidates() -> Iterator[Rule]:
    for length in (1, 2, 3):
        for ids in combinations(range(1, len(FEATURES) + 1), length):
            for signs in product((1, -1), repeat=length):
                yield tuple(i * s for i, s in zip(ids, signs, strict=True))


def induce(x: np.ndarray, choices: np.ndarray) -> Rule:
    if x.shape != (len(choices), 2, len(FEATURES)) or not len(choices):
        raise ValueError("Invalid training examples")
    best = ()
    score = -1
    for rule in candidates():
        correct = int((predict(x, rule) == choices).sum())
        if correct > score:
            best, score = rule, correct
        if score == len(choices):
            return best
    return best


def permutation_check(x: np.ndarray, raw: np.ndarray, rule: Rule, seed: int) -> dict:
    """Test how often the search selects this rule without informative decisions."""
    bank = list(candidates())
    votes = np.stack([predict(x, item) for item in bank])
    rng = np.random.default_rng(seed)
    labels = np.stack([rng.permutation(raw) for _ in range(1000)])
    # A tie between moves is an abstention and earns no credit.
    match = (votes == 0).astype(np.float32) @ (1 - labels).T.astype(np.float32)
    match += (votes == 1).astype(np.float32) @ labels.T.astype(np.float32)
    best = match.argmax(axis=0)
    score = int((predict(x, rule) == raw).sum())
    return {
        "draws": len(labels),
        "same_rule": int((best == bank.index(rule)).sum()),
        "at_least_observed": int((match.max(axis=0) >= score).sum()),
        "observed": score,
        "full_coverage": int((votes != -1).all(axis=1).sum()),
    }


def describe(rule: Rule) -> list[str]:
    return [("not " if i < 0 else "") + FEATURES[abs(i) - 1] for i in rule]
