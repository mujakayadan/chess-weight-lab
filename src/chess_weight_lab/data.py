"""Validated engine labels. One choice among all legal moves per board."""

import json
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np


@dataclass(frozen=True)
class Position:
    fen: str
    moves: tuple[str, ...]
    cp: tuple[int, ...]

    def prompts(self) -> list[str]:
        board = chess.Board(self.fen)
        return [
            f"Chess position (FEN): {self.fen}\nCandidate: {board.san(chess.Move.from_uci(m))} ({m})"
            "\nIs this a strong move for the side to play? Answer Yes or No.\nAnswer:"
            for m in self.moves
        ]


def read_data(path: Path) -> dict[str, list[Position]]:
    splits: dict[str, list[Position]] = {"fit": [], "gate": [], "test": []}
    seen = set()
    for item in json.loads(path.read_text(encoding="utf-8"))["positions"]:
        board = chess.Board(item["fen"])
        if not board.is_valid() or board.is_game_over() or board.board_fen() in seen:
            raise ValueError("Invalid, terminal or repeated board")
        seen.update((board.board_fen(), board.mirror().board_fen()))
        moves = tuple(sorted(move.uci() for move in board.legal_moves))
        scores = item["scores"]
        if set(scores) != set(moves) or not all(
            type(s) is int and abs(s) <= 100_000 for s in scores.values()
        ):
            raise ValueError("Expected one integer score per legal move")
        splits[item["split"]].append(Position(board.fen(), moves, tuple(scores[m] for m in moves)))
    if not all(splits.values()):
        raise ValueError("Missing data split")
    return splits


@dataclass
class Boards:
    """Packed variable-length legal-move lists, one row per move."""

    features: np.ndarray
    starts: np.ndarray
    owners: np.ndarray
    loss: np.ndarray
    best: np.ndarray
    captures: np.ndarray

    @classmethod
    def pack(cls, positions: list[Position], features: np.ndarray) -> Boards:
        counts = np.array([len(p.moves) for p in positions])
        if features.ndim != 2 or len(features) != counts.sum() or not np.isfinite(features).all():
            raise ValueError("Expected finite hidden states aligned with legal moves")
        starts = counts.cumsum() - counts
        owners = np.repeat(np.arange(len(positions)), counts)
        best = starts + np.array([np.argmax(p.cp) for p in positions])
        cp = np.array([s for p in positions for s in p.cp])
        captures = []
        for p in positions:
            board = chess.Board(p.fen)
            captures.extend(board.is_capture(chess.Move.from_uci(m)) for m in p.moves)
        return cls(
            features,
            starts,
            owners,
            np.minimum(cp[best[owners]] - cp, 500),
            best,
            np.array(captures),
        )

    def choices(self, weights: np.ndarray) -> np.ndarray:
        scores = self.features @ weights
        maxima = np.maximum.reduceat(scores, self.starts)
        # The first maximum in canonical UCI order breaks exact policy ties.
        return np.minimum.reduceat(
            np.where(scores == maxima[self.owners], np.arange(len(scores)), len(scores)),
            self.starts,
        )

    def losses(self, weights: np.ndarray) -> np.ndarray:
        return self.loss[self.choices(weights)]
