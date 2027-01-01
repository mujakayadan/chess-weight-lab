"""Fresh capture geometries with an exact one-ply recapture oracle."""

import json
from pathlib import Path

import chess
import numpy as np

from .capture import load_pairs
from .pairs import BLOCKERS, DATA, Pair, geometry, safe, sample

ROOT = Path("recursion")
SCENES = ROOT / "scenes.json"
SKILLS = ("decoy", "rook", "blocker")
ROUNDS = 12
PER_ROUND = 16
SIZES = {
    "source": PER_ROUND * ROUNDS,
    **{f"gate_{k}": 64 if k == "decoy" else 32 for k in SKILLS},
    **{f"test_{k}": 128 for k in SKILLS},
}


def defender(board: chess.Board) -> int:
    (square,) = board.pieces(chess.ROOK, not board.turn) | board.pieces(
        chess.BISHOP, not board.turn
    )
    return square


def capture(boards: list[str], moves: list[str], split: str) -> Pair:
    # Scores are one-ply safety indicators. No engine evaluation enters the loop.
    scores = []
    for fen in boards:
        b = chess.Board(fen)
        label = safe(b, moves, defender(b))
        if label is None:
            raise ValueError("No unique safe capture")
        scores.append([1 - label, label])
    if len(scores) != 2 or scores[0] == scores[1]:
        raise ValueError("Expected opposite solutions")
    return Pair(split, boards, moves, scores, [])


def options(fen: str, moves: list[str]) -> dict[str, str]:
    board = chess.Board(fen)
    rook = defender(board)
    label = safe(board, moves, rook)
    if label is None:
        raise ValueError("Invalid source")
    line = chess.BB_RANKS[chess.square_rank(rook)] | chess.BB_FILES[chess.square_file(rook)]
    out = {}
    for sq in chess.scan_forward(line & ~board.occupied):
        if not 8 <= sq < 56:
            continue
        changed = board.copy(stack=False)
        changed.set_piece_at(sq, chess.Piece(chess.PAWN, board.turn))
        if safe(changed, moves, rook) == label:
            out[chess.square_name(sq)] = changed.fen()
    return out


def mutate(pair: Pair, squares: list[str]) -> Pair:
    boards = [options(fen, pair.moves)[sq] for fen, sq in zip(pair.boards, squares, strict=True)]
    return capture(boards, pair.moves, "mutant")


def prior() -> set[tuple[str, ...]]:
    return {
        geometry(p.moves)
        for path in (DATA, BLOCKERS)
        for split in load_pairs(path).values()
        for p in split
    }


def generate() -> dict[str, list]:
    rng = np.random.default_rng(7817)
    seen = prior()
    data: dict[str, list] = {}
    # Reserve the most constrained geometries before sampling ordinary ones.
    for name in sorted(SIZES, key=lambda k: not k.endswith("decoy")):
        rows = []
        for i in range(SIZES[name]):
            for _ in range(200000):
                proposal = sample(
                    rng, chess.ROOK, bool(i % 2), not name.endswith("rook"), name.endswith("decoy")
                )
                if proposal is None:
                    continue
                boards, moves = proposal
                key = geometry(moves)
                if key in seen:
                    continue
                fens = [b.fen() for b in boards]
                if name == "source" and any(len(options(f, moves)) < 2 for f in fens):
                    continue
                rows.append([fens, moves])
                seen.add(key)
                break
            else:
                raise RuntimeError(f"Exhausted {name} at {i}")
        data[name] = rows
    return data


def load() -> dict[str, list[Pair]]:
    return read_scenes(SCENES, SIZES, prior())


def read_scenes(
    path: Path, sizes: dict[str, int], seen: set[tuple[str, ...]]
) -> dict[str, list[Pair]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if {k: len(v) for k, v in data.items()} != sizes:
        raise ValueError("Invalid split sizes")
    result = {}
    for split, rows in data.items():
        pairs = []
        for boards, moves in rows:
            key = geometry(moves)
            if key in seen:
                raise ValueError("Capture overlap")
            seen.add(key)
            pairs.append(capture(boards, moves, split))
        result[split] = pairs
    return result


if __name__ == "__main__":
    SCENES.write_text(
        json.dumps(generate(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
