"""Construct deeper exact mates and a finite vocabulary of one-ply inputs."""

from functools import lru_cache
from pathlib import Path

import chess
import numpy as np

from .mate_control import outcome
from .mate_data import LESSONS, Puzzle, candidates, expand, load, serialize
from .mate_table import PIECES, TRANSFORMS, orbit, position

ROOT = Path("thinking")
PASSES = (1, 2, 4, 8)


def sample_roots(seed: int, depths: tuple[int, ...], prior: list[Puzzle]) -> list[Puzzle]:
    used = {(p.piece, orbit(p.state)) for p in prior}
    data = load(LESSONS, ("fit", "gate"))
    excluded = {(p.piece, orbit(p.state)) for p in expand(data["fit"] + data["gate"])}

    @lru_cache(maxsize=8192)
    def clean(p: Puzzle) -> bool:
        return (p.piece, orbit(p.state)) not in excluded and all(
            clean(q) for m in p.best() for q in p.replies(m)
        )

    rng = np.random.default_rng(seed)
    roots = []
    for piece in PIECES:
        for depth in depths:
            pool = [
                p
                for p in candidates(piece, depth)
                if (piece, p.state) not in used
                and (depth != 3 or len(p.replies(p.best()[0])) >= 2)
                and clean(p)
            ]
            rng.shuffle(pool)
            for p in pool[:64]:
                t = TRANSFORMS[rng.integers(8)]
                a, s, k = p.state
                roots.append(Puzzle(piece, (t[a], t[s], t[k]), depth))
    rng.shuffle(roots)
    return roots


def deeper() -> list[Puzzle]:
    return sample_roots(901, (4, 5), [])


def vocabulary() -> list[tuple[int, ...]]:
    """Cover even losing moves in search without consulting distances or solutions."""
    rows = set()
    for king in chess.SQUARES:
        for slider in chess.SQUARES:
            if king == slider:
                continue
            for enemy in chess.SQUARES:
                state = (king, slider, enemy)
                if (
                    enemy == slider
                    or chess.square_distance(king, enemy) < 2
                    or orbit(state) != state
                ):
                    continue
                for piece in PIECES:
                    board = position(piece, state)
                    board.turn = chess.BLACK
                    row = outcome(board, piece, False, list(board.legal_moves))
                    rows.add(row)
                    rows.add((1, *row[1:]))
    return sorted(rows)


def roots_text(roots: list[Puzzle]) -> str:
    return serialize({"deep": roots}, ("deep",))


if __name__ == "__main__":
    (ROOT / "roots.json").write_text(roots_text(deeper()), encoding="utf-8", newline="\n")
