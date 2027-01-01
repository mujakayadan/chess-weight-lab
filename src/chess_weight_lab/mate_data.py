"""Sample exact mates with disjoint solution trees under every board symmetry."""

import hashlib
import json
import string
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from .mate_table import PIECES, TRANSFORMS, State, after, orbit, position, table, wins

ROOT = Path("mates")
LESSONS = ROOT / "lessons.json"
TEST = ROOT / "test.json"
SIZES = {"fit": (64, 80), "gate": (16, 16), "test": (24, 24, 64)}
LETTERS = string.ascii_uppercase + string.ascii_lowercase


@dataclass(frozen=True, order=True)
class Puzzle:
    piece: int
    state: State
    remaining: int

    def board(self) -> chess.Board:
        return position(self.piece, self.state)

    def best(self) -> list[chess.Move]:
        return wins(self.piece, self.state, self.remaining)

    def replies(self, move: chess.Move) -> list[Puzzle]:
        board = self.board()
        board.push(move)
        a, p, _ = after(self.state, move)
        return [
            Puzzle(self.piece, (a, p, r.to_square), self.remaining - 1) for r in board.legal_moves
        ]

    def options(self) -> list[str]:
        prefix = self.board().board_fen() + " "
        return sorted(
            (m.uci() for m in self.board().legal_moves),
            key=lambda u: hashlib.sha256((prefix + u).encode()).digest(),
        )

    def prompts(self) -> list[str]:
        a, p, k = map(chess.square_name, self.state)
        stem = (
            f"White: king {a}, {chess.piece_name(self.piece)} {p}. Black: king {k}.\n"
            "White to move. Find the fastest forced checkmate.\n"
        )
        moves = self.options()
        return [
            stem + " ".join(f"{LETTERS[i]}:{m}" for i, m in enumerate(order)) + "\nAnswer:"
            for order in (moves, moves[::-1])
        ]


def expand(roots: list[Puzzle]) -> list[Puzzle]:
    pending = roots.copy()
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        if node.remaining < 1 or not (choices := node.best()):
            raise ValueError("Incomplete mating tree")
        seen.add(node)
        for move in choices:
            pending.extend(node.replies(move))
    return sorted(seen)


def family(p: Puzzle) -> set[State]:
    return {orbit(node.state) for node in expand([p])}


def candidates(piece: int, depth: int) -> list[Puzzle]:
    states = sorted(
        {orbit((a, p, k)) for a, p, k in np.argwhere(table(piece).attack == depth).tolist()}
    )
    return [p for state in states if len((p := Puzzle(piece, state, depth)).best()) == 1]


def sample(piece: int) -> dict[str, list[Puzzle]]:
    rng = np.random.default_rng(801)
    deep = candidates(piece, 3)
    deep = [p for p in deep if len(p.replies(p.best()[0])) >= 2]
    rng.shuffle(deep)
    available = {p: family(p) for p in candidates(piece, 2)}
    result = {k: [] for k in SIZES}
    used = {k: set() for k in SIZES}
    for p in deep:
        paths = family(p)
        overlap = [q for q, tree in available.items() if tree & paths]
        # Reserve enough distinct two-move roots to split by their mating continuations.
        if len(available) - len(overlap) < 160:
            continue
        for q in overlap:
            del available[q]
        used["test"].update(paths)
        result["test"].append(p)
        if len(result["test"]) == SIZES["test"][2]:
            break
    pool = list(available)
    rng.shuffle(pool)
    singles = candidates(piece, 1)
    rng.shuffle(singles)
    for split in ("test", "gate", "fit"):
        for _ in range(SIZES[split][1]):
            q = max(pool, key=lambda q: len(available[q] & used[split]))
            pool.remove(q)
            result[split].append(q)
            used[split].update(available[q])
        pool = [q for q in pool if not available[q] & used[split]]
    for split in ("fit", "gate", "test"):
        forbidden = set().union(*(v for k, v in used.items() if k != split))
        eligible = [q for q in singles if q.state not in forbidden]
        chosen = eligible[: SIZES[split][0]]
        result[split].extend(chosen)
        used[split].update(q.state for q in chosen)
    return result


def generate() -> dict[str, list[Puzzle]]:
    rng = np.random.default_rng(802)
    data = {k: [] for k in SIZES}
    for piece in PIECES:
        for split, roots in sample(piece).items():
            for p in roots:
                t = TRANSFORMS[rng.integers(8)]
                a, b, c = p.state
                data[split].append(Puzzle(piece, (t[a], t[b], t[c]), p.remaining))
    for roots in data.values():
        rng.shuffle(roots)
    return data


def serialize(data: dict[str, list[Puzzle]], keys: tuple[str, ...]) -> str:
    return (
        json.dumps(
            {k: [[p.board().fen(), p.remaining] for p in data[k]] for k in keys},
            separators=(",", ":"),
        )
        + "\n"
    )


def parse(fen: str, depth: int) -> Puzzle:
    b = chess.Board(fen)
    a = b.king(chess.WHITE)
    k = b.king(chess.BLACK)
    if not b.is_valid() or a is None or k is None or b.occupied.bit_count() != 3:
        raise ValueError("Invalid endgame")
    (s,) = chess.scan_forward(b.occupied & ~b.kings)
    piece = b.piece_type_at(s)
    if piece not in PIECES or piece is None:
        raise ValueError("Wrong material")
    p = Puzzle(piece, (a, s, k), depth)
    if p.board().fen() != fen or table(piece).attack[p.state] != depth or len(p.best()) != 1:
        raise ValueError("Incorrect depth or ambiguous key")
    return p


def load(path: Path, keys: tuple[str, ...]) -> dict[str, list[Puzzle]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if set(raw) != set(keys):
        raise ValueError("Wrong puzzle partitions")
    data = {}
    for key in keys:
        rows = raw[key]
        if any(type(d) is not int or not 1 <= d <= len(SIZES[key]) for _, d in rows):
            raise ValueError("Forbidden mate depth")
        roots = [parse(fen, d) for fen, d in rows]
        for piece in PIECES:
            for depth, size in enumerate(SIZES[key], 1):
                if sum(p.piece == piece and p.remaining == depth for p in roots) != size:
                    raise ValueError("Wrong puzzle count")
        data[key] = roots
    return data


def variation(p: Puzzle, node: chess.pgn.GameNode, choices: dict[Puzzle, str] | None) -> bool:
    if choices is None:
        move = min(p.best(), key=lambda m: (table(p.piece).defense[after(p.state, m)], m.uci()))
    else:
        move = chess.Move.from_uci(choices[p])
        if move not in p.best():
            return False
    white = node.add_variation(move)
    for child in p.replies(move):
        reply = chess.Move(p.state[2], child.state[2])
        if not variation(child, white.add_variation(reply), choices):
            return False
    return True


def solutions(roots: list[Puzzle], choices: dict[Puzzle, str] | None = None) -> str:
    games = []
    for i, p in enumerate((q for q in roots if q.remaining == 3), 1):
        game = chess.pgn.Game()
        game.setup(p.board())
        game.headers.update(
            Event="Chess Weight Lab 08",
            Round=str(i),
            White="Mate in three" if choices is None else "Qwen readout with one-ply inputs",
            Black="All replies",
            Result="1-0",
        )
        if variation(p, game, choices):
            games.append(str(game))
    return "\n\n".join(games) + "\n"


if __name__ == "__main__":
    study = generate()
    LESSONS.write_text(serialize(study, ("fit", "gate")), encoding="utf-8", newline="\n")
    TEST.write_text(serialize(study, ("test",)), encoding="utf-8", newline="\n")
    (ROOT / "solutions.pgn").write_text(solutions(study["test"]), encoding="utf-8", newline="\n")
