"""Exact bounded retrograde search for KQK and KRK. White is the attacker."""

from dataclasses import dataclass
from functools import lru_cache

import chess
import numpy as np

State = tuple[int, int, int]
PIECES = (chess.ROOK, chess.QUEEN)
LIMIT = 5
OUTSIDE = LIMIT + 1


@dataclass(frozen=True)
class Table:
    attack: np.ndarray
    defense: np.ndarray


def position(piece: int, state: State) -> chess.Board:
    a, p, k = state
    board = chess.Board(None)
    board.set_piece_at(a, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(p, chess.Piece(piece, chess.WHITE))
    board.set_piece_at(k, chess.Piece(chess.KING, chess.BLACK))
    return board


@lru_cache(maxsize=2)
def table(piece: int) -> Table:
    """Index by attacking king, slider, defending king. Count remaining white moves."""
    if piece not in PIECES:
        raise ValueError("Expected a rook or queen")
    squares = np.arange(64)
    files = squares % 8
    ranks = squares // 8
    dx = np.abs(files[:, None] - files)
    dy = np.abs(ranks[:, None] - ranks)
    near = np.maximum(dx, dy) <= 1
    line = (dx == 0) | (dy == 0)
    if piece == chess.QUEEN:
        line |= dx == dy
    np.fill_diagonal(line, False)
    between = np.array(
        [[chess.between(a, b) for b in chess.SQUARES] for a in chess.SQUARES], dtype=np.uint64
    )
    clear = (np.array(chess.BB_SQUARES, dtype=np.uint64)[:, None, None] & between) == 0
    check = clear & line[None, :, :]
    # A king capture of an unprotected slider leads to a draw, even though
    # the resulting two-king position is outside the three-piece table.
    king_safe = ~near[:, None, :] & ~check
    valid = (
        ~near[:, None, :]
        & (squares[:, None, None] != squares[None, :, None])
        & (squares[None, :, None] != squares[None, None, :])
    )
    adjacent = [np.flatnonzero(near[k] & (squares != k)) for k in chess.SQUARES]
    attack = np.full(valid.shape, OUTSIDE, dtype=np.int8)
    defense = np.full_like(attack, OUTSIDE)
    for depth in range(1, OUTSIDE):
        # Defender must be mated now or have a reply with every escape covered.
        for k, dests in enumerate(adjacent):
            legal = king_safe[:, :, dests]
            escape = (legal & (attack[:, :, dests] >= depth)).any(axis=2)
            won = valid[:, :, k] & (check[:, :, k] | legal.any(axis=2)) & ~escape
            defense[:, :, k][won & (defense[:, :, k] == OUTSIDE)] = depth - 1
        # At least one legal king or slider move must reach a winning defense node.
        good = defense < depth
        possible = np.zeros_like(valid)
        for a, dests in enumerate(adjacent):
            possible[a] = good[dests].any(axis=0)
        for p in chess.SQUARES:
            for dest in np.flatnonzero(line[p]):
                free = clear[:, p, dest]
                possible[:, p, :] |= good[:, dest, :] & free[:, None] & free[None, :]
        attack[valid & ~check & possible & (attack == OUTSIDE)] = depth
    attack.setflags(write=False)
    defense.setflags(write=False)
    return Table(attack, defense)


def after(state: State, move: chess.Move) -> State:
    a, p, k = state
    return (move.to_square, p, k) if move.from_square == a else (a, move.to_square, k)


def wins(piece: int, state: State, remaining: int) -> list[chess.Move]:
    board = position(piece, state)
    defense = table(piece).defense
    return [m for m in board.legal_moves if defense[after(state, m)] < remaining]


def orbit(state: State) -> State:
    a, p, k = state
    return min((t[a], t[p], t[k]) for t in TRANSFORMS)


def symmetry(s: int, index: int) -> int:
    x, y = s % 8, s // 8
    if index & 1:
        x, y = y, x
    if index & 2:
        x = 7 - x
    if index & 4:
        y = 7 - y
    return chess.square(x, y)


TRANSFORMS = tuple(tuple(symmetry(s, i) for s in chess.SQUARES) for i in range(8))


def verify(piece: int) -> dict[str, int]:
    """Check the bounded recurrences independently with python-chess legal moves."""
    tb = table(piece)
    for t in TRANSFORMS:
        for distances in (tb.attack, tb.defense):
            if not np.array_equal(distances, distances[np.ix_(t, t, t)]):
                raise ValueError("Symmetry violation")
    counts = {"attacker": 0, "defender": 0}
    for a in chess.SQUARES:
        for p in chess.SQUARES:
            if p == a:
                continue
            for k in chess.SQUARES:
                state = (a, p, k)
                if k == p or chess.square_distance(k, a) < 2 or orbit(state) != state:
                    continue
                b = position(piece, state)
                b.turn = chess.BLACK
                replies = [
                    OUTSIDE if m.to_square == p else int(tb.attack[a, p, m.to_square])
                    for m in b.legal_moves
                ]
                expected = max(replies) if replies else (0 if b.is_check() else OUTSIDE)
                # The defender table follows an attacking move, consuming one step.
                if expected >= OUTSIDE - 1:
                    expected = OUTSIDE
                if tb.defense[state] != expected:
                    raise ValueError(f"Defender mismatch at {b.fen()}")
                counts["defender"] += 1
                b.turn = chess.WHITE
                if not b.is_valid():
                    continue
                best = OUTSIDE
                for m in b.legal_moves:
                    child = (
                        (m.to_square, p, k)
                        if b.piece_type_at(m.from_square) == chess.KING
                        else (a, m.to_square, k)
                    )
                    best = min(best, 1 + int(tb.defense[child]))
                if tb.attack[state] != best:
                    raise ValueError(f"Attacker mismatch at {b.fen()}")
                counts["attacker"] += 1
    return counts


if __name__ == "__main__":
    for kind in PIECES:
        print(chess.piece_name(kind), verify(kind))
