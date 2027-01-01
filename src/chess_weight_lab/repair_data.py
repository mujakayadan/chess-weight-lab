"""Fresh geometry for testing associative chess repairs."""

import json
from pathlib import Path

import chess
import numpy as np

from .pairs import Pair, blockers, geometry, sample
from .program import validate_state
from .recursion_report import audit as audit_prior
from .recursion_report import read as read_prior
from .scenes import PER_ROUND, ROUNDS, load, mutate, options, prior, read_scenes
from .scenes import ROOT as PRIOR

ROOT = Path("repair")
DATA = ROOT / "boards.json"
SIZES = {"source": PER_ROUND * ROUNDS, "test_source": 128, "test_rook": 128, "test_rear": 96}
SEED = 4190
ANCHORS = 512
ARMS = ("memory", "local", "copy", "narrow")
TESTS = ("test_rook", "single", "test_source", "test_mutant", "test_rear")


def existing() -> set[tuple[str, ...]]:
    return prior() | {geometry(p.moves) for split in load().values() for p in split}


def attackers(board: chess.Board, kind: int, a: int, b: int, rng: np.random.Generator) -> list[str]:
    for sq in (a, b):
        board.set_piece_at(sq, chess.Piece(chess.PAWN, not board.turn))
    moves = []
    for target in (a, b):
        reverse = chess.Board(None)
        reverse.set_piece_at(target, chess.Piece(kind, board.turn))
        origins = [s for s in reverse.attacks(target) if not board.piece_at(s)]
        if not origins:
            return []
        origin = int(rng.choice(origins))
        board.set_piece_at(origin, chess.Piece(kind, board.turn))
        moves.append(chess.Move(origin, target).uci())
    return moves


def twin(
    rng: np.random.Generator, black: bool, rear: bool, diagonal: bool = False
) -> tuple[list[chess.Board], list[str]] | None:
    board = chess.Board(None)
    a, b = map(int, rng.choice(np.arange(8, 56), 2, replace=False))
    if (
        abs(chess.square_file(a) - chess.square_file(b)) < 2
        or abs(chess.square_rank(a) - chess.square_rank(b)) < 2
    ):
        return None
    if black:
        board.turn = chess.BLACK
    kind = int(rng.integers(2, 6))
    moves = attackers(board, kind, a, b, rng)
    if not moves:
        return None
    for color in (chess.WHITE, chess.BLACK):
        sq = int(rng.integers(64))
        if board.piece_at(sq):
            return None
        board.set_piece_at(sq, chess.Piece(chess.KING, color))
    return blockers(board, sorted(moves), a, b, rng, False, rear, diagonal)


def generate() -> dict:
    seen = existing()
    rng = np.random.default_rng(SEED)
    data = {}
    for name, size in SIZES.items():
        rows = []
        for i in range(size):
            for _ in range(20000):
                if name == "test_rook":
                    result = sample(rng, chess.ROOK, bool(i % 2))
                else:
                    result = twin(rng, bool(i % 2), name == "test_rear")
                if result is None:
                    continue
                boards, moves = result
                key = geometry(moves)
                if key in seen:
                    continue
                fens = [b.fen() for b in boards]
                if name.endswith("source") and any(len(options(f, moves)) < 2 for f in fens):
                    continue
                rows.append([fens, moves])
                seen.add(key)
                break
            else:
                raise RuntimeError(f"Exhausted {name} at {i}")
        data[name] = rows
    return data


def history(directory: Path = PRIOR) -> dict[int, dict]:
    records = {t["seed"]: t for t in read_prior(directory)}
    source = load()["source"]
    for t in records.values():
        audit_prior(t, "self", source)
        validate_state(np.array(t["arms"]["self"]["state"]))
    return records


def alterations(pairs: list[Pair], squares: list[str]) -> list[Pair]:
    if len(squares) != 2 * len(pairs):
        raise ValueError("Missing square")
    return [mutate(p, squares[2 * i : 2 * i + 2]) for i, p in enumerate(pairs)]


def inherited(parent: dict) -> list[Pair]:
    old = load()
    cases = old["source"]
    logs = parent["arms"]["self"]["history"]
    squares = [s for row in logs for s in row["squares"]]
    return cases + alterations(cases, squares)


def seen_boards(sets: dict[str, list[Pair]], parent: dict, log: dict) -> list[Pair]:
    pairs = sets["anchors"] + inherited(parent)
    for i, squares in enumerate(log["squares"]):
        chunk = sets["source"][i * PER_ROUND : (i + 1) * PER_ROUND]
        pairs.extend(chunk)
        pairs.extend(alterations(chunk, squares))
    return pairs


def study() -> dict[str, list[Pair]]:
    sets = read_scenes(DATA, SIZES, existing())
    old = load()
    sets["anchors"] = [p for name, split in old.items() if name.startswith("gate_") for p in split]
    sets["single"] = old["test_blocker"]
    return sets


if __name__ == "__main__":
    DATA.write_text(
        json.dumps(generate(), separators=(",", ":")) + "\n",
        encoding="utf-8",
        newline="\n",
    )
