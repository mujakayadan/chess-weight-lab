"""Controlled capture pairs. One defender moves between two otherwise identical boards."""

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine
import numpy as np

from .model import fingerprint

SIZES = {"fit": 512, "gate": 96, "test": 192, "transfer": 128}
BLOCKERS = Path("counterfactual/blockers.json")
FOLLOWUP = {"blocked": 128, "fit": 256, "gate": 64, "retention": 128, "decoy": 96}
SEED = 3051
MARGIN = 100
NODES = 8000
DEEP = 40000
DATA = Path("counterfactual/pairs.json")


@dataclass(frozen=True)
class Pair:
    split: str
    boards: list[str]
    moves: list[str]
    scores: list[list[int]]
    deep: list[list[int]]

    def labels(self) -> list[int]:
        return [int(b > a) for a, b in self.scores]


def geometry(moves: list[str]) -> tuple[str, ...]:
    mirrored = [
        chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square)).uci()
        for m in map(chess.Move.from_uci, moves)
    ]
    return min(tuple(sorted(moves)), tuple(sorted(mirrored)))


def safe(board: chess.Board, moves: list[str], defender: int) -> int | None:
    if not board.is_valid() or board.is_check():
        return None
    choices = []
    for i, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        if (
            not board.is_legal(move)
            or board.gives_check(move)
            or board.piece_type_at(move.to_square) != chess.PAWN
        ):
            return None
        after = board.copy(stack=False)
        after.push(move)
        replies = [m.from_square for m in after.legal_moves if m.to_square == move.to_square]
        if not replies:
            choices.append(i)
        elif replies != [defender]:
            return None
    return choices[0] if len(choices) == 1 else None


def sample(
    rng: np.random.Generator,
    piece: int,
    black: bool,
    blocked: bool = False,
    decoy: bool = False,
) -> tuple[list[chess.Board], list[str]] | None:
    board = chess.Board(None)
    source, white, enemy = map(int, rng.choice(64, 3, replace=False))
    board.set_piece_at(white, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(enemy, chess.Piece(chess.KING, chess.BLACK))
    board.set_piece_at(source, chess.Piece(int(rng.integers(2, 6)), chess.WHITE))
    targets = [s for s in board.attacks(source) if 8 <= s < 56 and not board.piece_at(s)]
    if len(targets) < 2:
        return None
    a, b = map(int, rng.choice(targets, 2, replace=False))
    for square in (a, b):
        board.set_piece_at(square, chess.Piece(chess.PAWN, chess.BLACK))
    if black:
        board = board.mirror()
        source, a, b = map(chess.square_mirror, (source, a, b))
    moves = sorted(chess.Move(source, s).uci() for s in (a, b))
    if blocked:
        return blockers(board, moves, a, b, rng, decoy)
    boards = []
    labels = []
    for target in (a, b):
        ray = chess.Board(None)
        ray.set_piece_at(target, chess.Piece(piece, chess.WHITE))
        places = [s for s in ray.attacks(target) if not board.piece_at(s)]
        if not places:
            return None
        defender = int(rng.choice(places))
        changed = board.copy(stack=False)
        changed.set_piece_at(defender, chess.Piece(piece, not board.turn))
        label = safe(changed, moves, defender)
        if label is None or label in labels:
            return None
        boards.append(changed)
        labels.append(label)
    return boards, moves


def blockers(
    board: chess.Board,
    moves: list[str],
    a: int,
    b: int,
    rng: np.random.Generator,
    decoy: bool,
    behind: bool = False,
    diagonal: bool = False,
) -> tuple[list[chess.Board], list[str]] | None:
    defender = chess.square(chess.square_file(a), chess.square_rank(b))
    if diagonal:
        intersections = [
            sq
            for sq in chess.SQUARES
            if all(
                abs(chess.square_file(sq) - chess.square_file(t))
                == abs(chess.square_rank(sq) - chess.square_rank(t))
                >= 2
                for t in (a, b)
            )
        ]
        if not intersections:
            return None
        defender = int(rng.choice(intersections))
    if board.piece_at(defender):
        return None
    board.set_piece_at(
        defender, chess.Piece(chess.BISHOP if diagonal else chess.ROOK, not board.turn)
    )
    boards = []
    labels = []
    for target in (a, b):
        choices = [
            s
            for s in chess.scan_forward(chess.between(target, defender))
            if 8 <= s < 56 and not board.piece_at(s)
        ]
        if not choices:
            return None
        changed = board.copy(stack=False)
        changed.set_piece_at(int(rng.choice(choices)), chess.Piece(chess.PAWN, board.turn))
        if decoy or behind:
            other = b if target == a else a
            start, middle = (other, defender) if behind else (defender, other)
            beyond = [
                s
                for s in chess.SQUARES
                if 8 <= s < 56
                and not changed.piece_at(s)
                and chess.between(start, s) & chess.BB_SQUARES[middle]
            ]
            if not beyond:
                return None
            changed.set_piece_at(int(rng.choice(beyond)), chess.Piece(chess.PAWN, board.turn))
        label = safe(changed, moves, defender)
        if label is None or label in labels:
            return None
        boards.append(changed)
        labels.append(label)
    return boards, moves


def confirm(
    engine: chess.engine.SimpleEngine,
    boards: list[chess.Board],
    moves: list[str],
    piece: int,
    nodes: int,
) -> list[list[int]]:
    scores = []
    for board in boards:
        defender = next(iter(board.pieces(piece, not board.turn)))
        label = safe(board, moves, defender)
        lines = engine.analyse(
            board,
            chess.engine.Limit(nodes=nodes),
            multipv=2,
            root_moves=list(map(chess.Move.from_uci, moves)),
            game=object(),
        )
        values = {line["pv"][0].uci(): line["score"].pov(board.turn).score() for line in lines}
        row = [value for m in moves if (value := values[m]) is not None]
        if label is None or len(row) != 2 or row[label] - row[1 - label] < MARGIN:
            return []
        scores.append(row)
    return scores


def generate(engine: chess.engine.SimpleEngine, seed: int, blocked: bool) -> list[Pair]:
    rng = np.random.default_rng(seed)
    seen = set()
    sizes = SIZES
    if blocked:
        sizes = FOLLOWUP
        seen = {geometry(p["moves"]) for p in json.loads(DATA.read_text(encoding="utf-8"))["pairs"]}
    pairs = []
    for split, size in sizes.items():
        piece = chess.BISHOP if split == "transfer" else chess.ROOK
        for i in range(size):
            for _ in range(100_000):
                proposal = sample(
                    rng, piece, bool(i % 2), blocked and split != "retention", split == "decoy"
                )
                if proposal is None:
                    continue
                boards, moves = proposal
                key = geometry(moves)
                if key in seen:
                    continue
                scores = confirm(engine, boards, moves, piece, NODES)
                if not scores:
                    continue
                deep = []
                if split not in ("fit", "gate"):
                    deep = confirm(engine, boards, moves, piece, DEEP)
                    if not deep:
                        continue
                seen.add(key)
                pairs.append(Pair(split, [b.fen() for b in boards], moves, scores, deep))
                break
            else:
                raise RuntimeError(f"Could not generate {split} pair {i}")
            if (i + 1) % 32 == 0:
                logging.getLogger(__name__).info("%s %d/%d", split, i + 1, size)
    return pairs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--blocked", action="store_true", help="Generate the separate pawn obstruction challenge"
    )
    args = parser.parse_args()
    seed = SEED + int(args.blocked)
    with chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve(strict=True))) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        data = {
            "engine": engine.id["name"],
            "sha256": fingerprint(args.engine),
            "seed": seed,
            "nodes": NODES,
            "deep": DEEP,
            "margin": MARGIN,
            "pairs": [asdict(p) for p in generate(engine, seed, args.blocked)],
        }
    args.output.write_text(
        json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
