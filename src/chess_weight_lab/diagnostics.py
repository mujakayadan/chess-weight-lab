"""Exploratory checks after the pilot. No edits selected on these outcomes."""

import json
from pathlib import Path

import chess
import chess.engine
import numpy as np

from .analysis import losses
from .data import Position
from .edit import search
from .experiment import SEEDS, load_boards, replay
from .positions import NODES, label


def deeper(binary: Path, test: list[Position], out: Path) -> None:
    with chess.engine.SimpleEngine.popen_uci(str(binary.resolve(strict=True))) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        scores = [label(engine, chess.Board(p.fen), NODES * 5) for p in test]
    out.write_text(json.dumps(scores) + "\n", encoding="utf-8", newline="\n")


def material(p: Position) -> int:
    board = chess.Board(p.fen)
    values = (0, 1, 3, 3, 5, 9, 0)

    def priority(i: int) -> tuple[int, int]:
        move = chess.Move.from_uci(p.moves[i])
        target = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        return values[target or 0], -values[board.piece_type_at(move.from_square) or 0]

    return max(range(len(p.moves)), key=priority)


def control_moves(splits: dict[str, list[Position]], directory: Path) -> dict:
    fit = load_boards(directory, "fit", splits["fit"])
    gate = load_boards(directory, "gate", splits["gate"])
    rows = np.load(directory / "rows.npy", allow_pickle=False)
    base = rows[0] - rows[1]
    logs = json.loads((directory / "traces.json").read_text(encoding="utf-8"))["recursive"]
    controls = {"always_b": [], "shifted": []}
    test = load_boards(directory, "test", splits["test"])
    for seed in range(SEEDS):
        actions = [entry["action"] for entry in logs[(seed + 1) % SEEDS]]
        for name, policy in (("always_b", lambda _p, _l: 1), ("shifted", replay(actions))):
            result = search(fit, gate, base, policy, seed)
            controls[name].append((test.choices(result.weights) - test.starts).tolist())
    return controls


def crossed(delta: np.ndarray) -> list[float]:
    rng = np.random.default_rng(131)
    draws = []
    # Resample both axes, retaining each paired difference.
    for _ in range(100):
        seeds = rng.integers(delta.shape[0], size=(100, delta.shape[0]))
        boards = rng.integers(delta.shape[1], size=(100, delta.shape[1]))
        draws.extend(np.take_along_axis(delta[seeds].mean(axis=1), boards, axis=1).mean(axis=1))
    return np.quantile(draws, [0.025, 0.975]).round(2).tolist()


def diagnostics(test: list[Position], directory: Path) -> dict:
    def load(file: str) -> dict:
        return json.loads((directory / file).read_text(encoding="utf-8"))

    moves = load("moves.json")["test"] | load("controls.json")
    moves["material"] = [[material(p) for p in test]]
    deep = json.loads((directory / "deep.json").read_text(encoding="utf-8"))
    changed = [
        Position(p.fen, p.moves, tuple(row[m] for m in p.moves))
        for p, row in zip(test, deep, strict=True)
    ]
    report = {}
    for name, items in (("original", test), ("deep", changed)):
        scores = {a: losses(items, m) for a, m in moves.items()}
        report[name] = {
            "means": {k: round(float(v.mean()), 2) for k, v in scores.items()},
            "paired_seed_board_intervals": {
                k: crossed(v - scores["recursive"]) for k, v in scores.items() if k != "recursive"
            },
        }
    return report
