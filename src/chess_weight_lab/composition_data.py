"""Queen-free movement lessons and matched tests of both sliding rules."""

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import chess
import numpy as np

ROOT = Path("composition")
DATA = ROOT / "paths.json"
SIZES = {"fit": 96, "validation": 24, "test": 60}
CASES = ("straight", "diagonal", "straight_blocked", "diagonal_blocked", "off_axis")
VIEWS = ("squares", "distances")
SOURCES = ("rook", "bishop")
PROBES = (*SOURCES, "queen", "dax", "union")
ARMS = (*SOURCES, "joint", "shuffled")
KINDS = {"rook": chess.ROOK, "bishop": chess.BISHOP, "queen": chess.QUEEN}


@dataclass(frozen=True)
class PathCase:
    start: int
    end: int
    blocker: int

    def reaches(self, piece: str) -> bool:
        board = chess.Board(None)
        board.set_piece_at(self.start, chess.Piece(KINDS[piece], chess.WHITE))
        board.set_piece_at(self.blocker, chess.Piece(chess.PAWN, chess.WHITE))
        return self.end in board.attacks(self.start)

    def obstructed(self) -> bool:
        return bool(chess.between(self.start, self.end) & chess.BB_SQUARES[self.blocker])

    def prompt(self, view: str, piece: str) -> str:
        if view == "squares":
            a, b, c = map(chess.square_name, (self.start, self.end, self.blocker))
            context = f"From {a} to {b}. The only other piece is a friendly blocker on {c}."
        elif view == "distances":
            dx = abs(chess.square_file(self.start) - chess.square_file(self.end))
            dy = abs(chess.square_rank(self.start) - chess.square_rank(self.end))
            context = f"File distance: {dx}. Rank distance: {dy}. Pieces in the way: {int(self.obstructed())}."
        else:
            raise ValueError("Unknown representation")
        name = "dax (moves like a rook or a bishop)" if piece == "union" else piece
        return f"Chess. {context}\nCan a {name} reach the target in one move? Yes or No?\nAnswer:"


def generate() -> dict[str, list[list[PathCase]]]:
    rng = np.random.default_rng(701)
    groups: list[list[tuple[int, int]]] = [[], [], []]
    for a, b in combinations(chess.SQUARES, 2):
        if chess.square_distance(a, b) < 2:
            continue
        if chess.square_file(a) == chess.square_file(b) or chess.square_rank(
            a
        ) == chess.square_rank(b):
            axis = 0
        else:
            axis = 1 if chess.between(a, b) else 2
        groups[axis].append((a, b))
    for group in groups:
        rng.shuffle(group)

    data = {}
    for split, size in SIZES.items():
        rows = []
        for _ in range(size):
            clear, blocked = [], []
            for group in groups:
                a, b = group.pop()
                if rng.integers(2):
                    a, b = b, a
                middle = chess.between(a, b)
                free = [
                    s for s in chess.SQUARES if s not in (a, b) and not chess.BB_SQUARES[s] & middle
                ]
                clear.append(PathCase(a, b, int(rng.choice(free))))
                if middle:
                    blocked.append(
                        PathCase(a, b, int(rng.choice(list(chess.scan_forward(middle)))))
                    )
            rows.append([*clear[:2], *blocked, clear[2]])
        data[split] = rows
    return data


def adjacent() -> list[PathCase]:
    """Every directed one-square move, with an irrelevant blocker."""
    rng = np.random.default_rng(705)
    return [
        PathCase(a, b, int(rng.choice([c for c in chess.SQUARES if c not in (a, b)])))
        for a in chess.SQUARES
        for b in chess.SQUARES
        if chess.square_distance(a, b) == 1
    ]


def serialize(data: dict[str, list[list[PathCase]]]) -> str:
    return (
        json.dumps(
            {
                k: [[[c.start, c.end, c.blocker] for c in row] for row in rows]
                for k, rows in data.items()
            },
            separators=(",", ":"),
        )
        + "\n"
    )


def load() -> dict[str, list[PathCase]]:
    data = generate()
    if DATA.read_text(encoding="utf-8") != serialize(data):
        raise ValueError("Path set does not match the study design")
    return {k: [c for row in rows for c in row] for k, rows in data.items()}


def lessons(cases: list[PathCase], arm: str, view: str) -> tuple[list[str], np.ndarray]:
    if arm not in ARMS:
        raise ValueError("Unknown lesson")
    pieces = (arm,) if arm in SOURCES else SOURCES
    return (
        [c.prompt(view, p) for p in pieces for c in cases],
        np.array([c.reaches(p) for p in pieces for c in cases]),
    )


def decisions(value: str, size: int) -> np.ndarray:
    if len(value) != size or set(value) - {"0", "1"}:
        raise ValueError("Invalid answer vector")
    return np.array([v == "1" for v in value])


def balanced(pred: np.ndarray, target: np.ndarray) -> float:
    return float((pred[target].mean() + (~pred[~target]).mean()) / 2)


if __name__ == "__main__":
    DATA.write_text(serialize(generate()), encoding="utf-8", newline="\n")
