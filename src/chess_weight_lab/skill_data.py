"""Distinct paired interventions for retention, acquisition and transfer."""

import json
from pathlib import Path

import chess
import numpy as np

from .pairs import Pair, geometry, safe, sample
from .repair_data import attackers, twin
from .rule_data import excluded
from .rule_data import load as previous

ROOT = Path("skills")
DATA = ROOT / "boards.json"
SEED = 6019
OLD = ("rook", "blocker")
DEFENSE = ("bishop", "knight")
CHECK = ("check",)
CHECK_PIECES = (chess.ROOK, chess.BISHOP, chess.KNIGHT)
TRANSFER = ("queen", "queen_check")
GATES = (*OLD, *DEFENSE, *CHECK)
TESTS = (*GATES, *TRANSFER)
PIECES = {
    "rook": chess.ROOK,
    "blocker": chess.ROOK,
    "bishop": chess.BISHOP,
    "knight": chess.KNIGHT,
    "queen": chess.QUEEN,
}
SIZES = {
    "fit_bishop": 128,
    "fit_knight": 128,
    "fit_check": 256,
    **{f"gate_{k}": 64 for k in GATES},
    **{f"test_{k}": 128 for k in TESTS},
}


def used_moves() -> set[tuple[str, ...]]:
    return excluded() | {geometry(p.moves) for split in previous().values() for p in split}


def checking(
    rng: np.random.Generator, kind: int, black: bool
) -> tuple[list[chess.Board], list[str]] | None:
    b = chess.Board(None)
    b.turn = not black
    a, c = map(int, rng.choice(np.arange(8, 56), 2, replace=False))
    moves = [chess.Move.from_uci(m) for m in sorted(attackers(b, kind, a, c, rng))]
    king = int(rng.integers(64))
    if not moves or b.piece_at(king):
        return None
    b.set_piece_at(king, chess.Piece(chess.KING, b.turn))
    choices = {}
    for sq in rng.permutation(64):
        if b.piece_at(int(sq)):
            continue
        trial = b.copy(stack=False)
        trial.set_piece_at(int(sq), chess.Piece(chess.KING, not b.turn))
        if not trial.is_valid() or trial.is_check() or not all(trial.is_legal(m) for m in moves):
            continue
        checks = [trial.gives_check(m) for m in moves]
        if sum(checks) == 1:
            choices[checks.index(True)] = trial
            if len(choices) == 2:
                order = int(rng.integers(2))
                return [choices[order], choices[1 - order]], [m.uci() for m in moves]
    return None


def generate() -> dict:
    rng = np.random.default_rng(SEED)
    used = used_moves()
    data = {}
    for split, size in SIZES.items():
        task = split.split("_", 1)[1]
        rows = []
        for i in range(size):
            for _ in range(10000):
                black = bool(i % 2)
                if task.endswith("check"):
                    piece = (
                        chess.QUEEN
                        if task == "queen_check"
                        else CHECK_PIECES[i % len(CHECK_PIECES)]
                    )
                    pair = checking(rng, piece, black)
                elif task == "blocker":
                    pair = twin(rng, black, False)
                else:
                    pair = sample(rng, PIECES[task], black)
                if pair is None:
                    continue
                boards, moves = pair
                key = geometry(moves)
                if key in used:
                    continue
                used.add(key)
                rows.append([[b.fen() for b in boards], moves])
                break
            else:
                raise ValueError(f"Exhausted {split} at {i}")
        data[split] = rows
    return data


def verify(fens: list[str], moves: list[str], split: str) -> Pair:
    task = split.split("_", 1)[1]
    scores = []
    for fen in fens:
        b = chess.Board(fen)
        if task.endswith("check"):
            parsed = [chess.Move.from_uci(m) for m in moves]
            if (
                not b.is_valid()
                or b.is_check()
                or not all(b.is_legal(m) and b.is_capture(m) for m in parsed)
            ):
                raise ValueError("Invalid checking exercise")
            hits = [int(b.gives_check(m)) for m in parsed]
            if sum(hits) != 1:
                raise ValueError("Expected exactly one check")
            scores.append(hits)
        else:
            (defender,) = b.pieces(PIECES[task], not b.turn)
            label = safe(b, moves, defender)
            if label is None:
                raise ValueError("Expected one safe capture")
            scores.append([1 - label, label])
    if len(moves) != 2 or len(scores) != 2 or scores[0] == scores[1]:
        raise ValueError("Invalid paired exercise")
    return Pair(split, fens, moves, scores, [])


def load() -> dict[str, list[Pair]]:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    if {k: len(v) for k, v in data.items()} != SIZES:
        raise ValueError("Split size mismatch")
    used = used_moves()
    result = {}
    for split, rows in data.items():
        result[split] = []
        for i, (fens, moves) in enumerate(rows):
            key = geometry(moves)
            if key in used:
                raise ValueError("Geometry overlap")
            used.add(key)
            p = verify(fens, moves, split)
            if split.endswith("_check"):
                expected = (
                    chess.QUEEN
                    if split == "test_queen_check"
                    else CHECK_PIECES[i % len(CHECK_PIECES)]
                )
                for fen in fens:
                    b = chess.Board(fen)
                    if any(
                        b.piece_type_at(chess.Move.from_uci(m).from_square) != expected
                        for m in moves
                    ):
                        raise ValueError("Wrong checking piece")
            result[split].append(p)
    return result


if __name__ == "__main__":
    DATA.write_text(
        json.dumps(generate(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
