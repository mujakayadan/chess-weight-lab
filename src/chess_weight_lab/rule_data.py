"""Fresh recapture tests with matched changes to material and obstruction."""

import json
from pathlib import Path

import chess
import numpy as np

from .pairs import Pair, geometry, safe, sample
from .repair_data import existing, study, twin
from .scenes import capture, defender, options

ROOT = Path("consolidation")
DATA = ROOT / "boards.json"
SEED = 5102
N = 128
SIZES = {"practice": 384, "pawn": N, "rook": N, "bishop": N}
TESTS = ("pawn", "altered", "knight", "rook", "bishop")


def excluded() -> set[tuple[str, ...]]:
    return existing() | {geometry(p.moves) for split in study().values() for p in split}


def substitute(fen: str) -> chess.Board:
    board = chess.Board(fen)
    (square,) = board.pieces(chess.PAWN, board.turn)
    board.set_piece_at(square, chess.Piece(chess.KNIGHT, board.turn))
    return board


def generate() -> dict:
    rng = np.random.default_rng(SEED)
    used = excluded()
    data = {}
    for name, size in SIZES.items():
        rows = []
        for i in range(size):
            for _ in range(20000):
                result = (
                    sample(rng, chess.ROOK, bool(i % 2))
                    if name == "rook"
                    else twin(rng, bool(i % 2), False, diagonal=name == "bishop")
                )
                if result is None:
                    continue
                boards, moves = result
                key = geometry(moves)
                if key in used:
                    continue
                fens = [b.fen() for b in boards]
                if name in ("practice", "pawn"):
                    choices = [list(options(f, moves)) for f in fens]
                    if not all(choices):
                        continue
                    if name == "pawn" and any(
                        safe(substitute(b.fen()), moves, defender(b)) != safe(b, moves, defender(b))
                        for b in boards
                    ):
                        continue
                    rows.append([fens, moves, [str(rng.choice(c)) for c in choices]])
                else:
                    rows.append([fens, moves, []])
                used.add(key)
                break
            else:
                raise RuntimeError(f"Could not generate {name} {i}")
        data[name] = rows
    return data


def load() -> dict[str, list[Pair]]:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if {key: len(rows) for key, rows in data.items()} != SIZES:
        raise ValueError("Invalid split sizes")
    used = excluded()
    sets: dict[str, list[Pair]] = {name: [] for name in ("practice", *TESTS)}
    for name, rows in data.items():
        for fens, moves, squares in rows:
            key = geometry(moves)
            if key in used:
                raise ValueError("Capture overlap")
            used.add(key)
            pair = capture(fens, moves, name)
            if name in ("practice", "pawn"):
                altered = [options(f, moves)[sq] for f, sq in zip(fens, squares, strict=True)]
                split = "practice" if name == "practice" else "altered"
                sets[split].append(capture(altered, moves, split))
                if name == "practice":
                    continue
                knight = capture([substitute(f).fen() for f in fens], moves, "knight")
                if knight.labels() != pair.labels():
                    raise ValueError("Replacement changed the solution")
                sets["knight"].append(knight)
            sets[name].append(pair)
    return sets


if __name__ == "__main__":
    DATA.write_text(
        json.dumps(generate(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
