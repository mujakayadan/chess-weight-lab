"""External depth-first proof search. All orderings share the same chess rules and budget."""

from dataclasses import dataclass
from functools import lru_cache

import chess

from .mate_control import outcome
from .mate_data import Puzzle
from .mate_table import State, after
from .think_data import PASSES

BUDGETS = tuple(32 * t for t in PASSES)
ORDERS = ("hash", "heuristic", "facts")
type Ranking = dict[tuple[int, ...], float]


@dataclass(frozen=True, slots=True)
class Edge:
    move: str
    features: tuple[int, ...]
    replies: tuple[State, ...]


@lru_cache(maxsize=16384)
def edges(piece: int, state: State) -> tuple[Edge, ...]:
    """Cache only legal transitions and one-ply facts, independent of the deadline."""
    p = Puzzle(piece, state, 1)
    board = p.board()
    result = []
    for uci in p.options():
        move = chess.Move.from_uci(uci)
        a, s, _ = after(state, move)
        board.push(move)
        replies = sorted(board.legal_moves, key=chess.Move.uci)
        features = outcome(board, piece, move.from_square == state[0], replies)
        children = tuple((a, s, r.to_square) for r in replies if r.to_square != s)
        result.append(Edge(uci, features, children))
        board.pop()
    return tuple(result)


def priority(edge: Edge) -> tuple[bool, bool, int, int]:
    king, capture, _, _, _, _, check, count = edge.features
    return (not (check and not count), bool(capture or not count), count, -king)


class ExhaustedError(Exception):
    """An incomplete subtree is not a refutation."""


def prove(
    root: Puzzle, order: str, ranking: Ranking, limit: int
) -> tuple[int | None, dict[Puzzle, str]]:
    if order not in ORDERS or limit < 1 or root.remaining < 1:
        raise ValueError("Invalid search configuration")
    seen: dict[Puzzle, bool] = {}
    policy = {}
    visits = 0

    def solve(p: Puzzle) -> bool:
        nonlocal visits
        if p in seen:
            return seen[p]
        if visits >= limit:
            raise ExhaustedError
        visits += 1
        moves = edges(p.piece, p.state)
        if order == "facts":
            moves = sorted(moves, key=lambda e: ranking[e.features], reverse=True)
        elif order == "heuristic":
            moves = sorted(moves, key=priority)
        for edge in moves:
            _, capture, _, _, _, _, check, count = edge.features
            if capture or (not count and not check) or (count and p.remaining == 1):
                continue
            if all(solve(Puzzle(p.piece, child, p.remaining - 1)) for child in edge.replies):
                policy[p] = edge.move
                seen[p] = True
                return True
        seen[p] = False
        return False

    try:
        if solve(root):
            return visits, policy
    except ExhaustedError:
        return None, {}
    return None, {}
