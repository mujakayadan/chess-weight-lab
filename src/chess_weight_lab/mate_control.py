"""Diagnostic conditional logit model using only immediate move consequences."""

import chess
import numpy as np

from .mate_data import LESSONS, Puzzle, load


def outcome(
    board: chess.Board, piece: int, moved_king: bool, replies: list[chess.Move]
) -> tuple[int, ...]:
    king = board.king(chess.WHITE)
    enemy = board.king(chess.BLACK)
    if king is None or enemy is None:
        raise ValueError("Expected both kings")
    slider = next(chess.scan_forward(board.pieces_mask(piece, chess.WHITE)))
    dx, dy = sorted((abs(king % 8 - enemy % 8), abs(king // 8 - enemy // 8)))
    return (
        int(moved_king),
        int(any(board.is_capture(r) for r in replies)),
        chess.square_distance(slider, enemy),
        chess.square_distance(slider, king),
        dx,
        dy,
        int(board.is_check()),
        len(replies),
    )


def descriptors(p: Puzzle, moves: list[str]) -> list[tuple[int, ...]]:
    board = p.board()
    x = []
    for move in moves:
        played = board.push_uci(move)
        x.append(outcome(board, p.piece, played.from_square == p.state[0], list(board.legal_moves)))
        board.pop()
    return x


def features(p: Puzzle, moves: list[str]) -> np.ndarray:
    return np.array(
        [
            [
                king,
                capture,
                to_enemy / 7,
                to_king / 7,
                *[dx == i for i in range(8)],
                *[dy == i for i in range(8)],
                *[check * 9 + replies == i for i in range(18)],
            ]
            for king, capture, to_enemy, to_king, dx, dy, check, replies in descriptors(p, moves)
        ],
        dtype=float,
    )


def fit() -> np.ndarray:
    roots = load(LESSONS, ("fit", "gate"))["fit"]
    moves = [p.options() for p in roots]
    x = np.concatenate([features(p, m) for p, m in zip(roots, moves, strict=True)])
    counts = np.array([len(m) for m in moves])
    starts = np.cumsum(counts) - counts
    chosen = starts + np.array(
        [m.index(p.best()[0].uci()) for p, m in zip(roots, moves, strict=True)]
    )
    target = x[chosen].mean(0)
    w = np.zeros(x.shape[1])
    for _ in range(600):
        logits = np.einsum("ij,j->i", x, w)
        mass = np.exp(logits - np.repeat(np.maximum.reduceat(logits, starts), counts))
        prob = mass / np.repeat(np.add.reduceat(mass, starts), counts)
        mean = np.einsum("ij,i->j", x, prob) / len(roots)
        w += 1.5 * (target - mean - 0.001 * w)
    return w


def predict(nodes: list[Puzzle]) -> list[int]:
    weights = fit()
    return [int((features(p, p.options()) @ weights).argmax()) for p in nodes]
