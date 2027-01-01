"""Repeatable starts and independent legality/termination checks for the match."""

from collections import Counter
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from .capture import SEEDS

OPENINGS = 12
PLIES = 8
ORIGINAL = "Qwen3-1.7B"


def starts() -> list[chess.Board]:
    rng = np.random.default_rng(6131)
    boards = []
    while len(boards) < OPENINGS:
        b = chess.Board()
        for _ in range(PLIES):
            quiet = sorted(
                m.uci() for m in b.legal_moves if not b.is_capture(m) and not b.gives_check(m)
            )
            if not quiet:
                break
            b.push_uci(str(rng.choice(quiet)))
        if b.ply() == PLIES and not b.is_game_over() and all(b.fen() != s.fen() for s in boards):
            boards.append(b)
    return boards


def players(index: int) -> tuple[str, str]:
    edited = f"{ORIGINAL} edited {SEEDS[(index // 2) % len(SEEDS)]}"
    return (edited, ORIGINAL) if index % 2 == 0 else (ORIGINAL, edited)


def outcome(board: chess.Board) -> chess.Outcome | None:
    result = board.outcome()
    if result:
        return result
    if board.is_repetition(3):
        return chess.Outcome(chess.Termination.THREEFOLD_REPETITION, None)
    if board.is_fifty_moves():
        return chess.Outcome(chess.Termination.FIFTY_MOVES, None)
    return None


def assignments(games: list[chess.Board]) -> dict[int | None, list[int]]:
    """Freeze turn ownership for the entire batch before pushing any move."""
    batches: dict[int | None, list[int]] = {}
    for i, board in enumerate(games):
        if outcome(board) is None:
            owner = SEEDS[(i // 2) % len(SEEDS)] if board.turn == (i % 2 == 0) else None
            batches.setdefault(owner, []).append(i)
    return batches


def record(board: chess.Board, index: int) -> str:
    result = outcome(board)
    if result is None:
        raise ValueError("Unfinished game")
    game = chess.pgn.Game.from_board(board)
    white, black = players(index)
    game.headers.update(
        Event="Chess Weight Lab 06",
        Round=str(index + 1),
        White=white,
        Black=black,
        Result=result.result(),
        Termination=result.termination.name,
        OpeningPlies=str(PLIES),
    )
    return str(game)


def mate_count(board: chess.Board) -> int:
    count = 0
    for move in board.legal_moves:
        if board.gives_check(move):
            board.push(move)
            count += int(board.is_checkmate())
            board.pop()
    return count


def audit_games(path: Path) -> dict:
    starts_list = starts()
    score = []
    reasons = Counter()
    lengths = []
    tactics = {
        k: {"opportunities": 0, "taken": 0, "uniform_expected": 0.0} for k in ("edited", "original")
    }
    with path.open(encoding="utf-8") as stream:
        for i in range(2 * OPENINGS):
            game = chess.pgn.read_game(stream)
            if (
                game is None
                or game.errors
                or (game.headers["White"], game.headers["Black"]) != players(i)
            ):
                raise ValueError("Invalid pairing or moves")
            moves = list(game.mainline_moves())
            b = starts_list[i // 2].copy()
            if game.board().fen() != chess.STARTING_FEN or moves[:PLIES] != b.move_stack:
                raise ValueError("Wrong opening")
            for move in moves[PLIES:]:
                if not b.is_legal(move) or outcome(b) is not None:
                    raise ValueError("Illegal continuation")
                mates = mate_count(b)
                actor = "edited" if b.turn == (i % 2 == 0) else "original"
                if mates:
                    tactics[actor]["opportunities"] += 1
                    tactics[actor]["uniform_expected"] += mates / b.legal_moves.count()
                b.push(move)
                if b.is_checkmate():
                    tactics[actor]["taken"] += 1
            result = outcome(b)
            if (
                result is None
                or result.result() != game.headers["Result"]
                or result.termination.name != game.headers["Termination"]
            ):
                raise ValueError("Wrong result")
            reasons[result.termination.name] += 1
            lengths.append(len(moves) - PLIES)
            score.append(0.5 if result.winner is None else float(result.winner == (i % 2 == 0)))
        if chess.pgn.read_game(stream) is not None:
            raise ValueError("Unexpected extra games")
    pairs = np.array(score).reshape(-1, 2).mean(1)
    draws = np.random.default_rng(6100).choice(pairs, (10000, OPENINGS)).mean(1)
    return {
        "mate_in_one": tactics,
        "wins": score.count(1.0),
        "draws": score.count(0.5),
        "losses": score.count(0.0),
        "points": sum(score),
        "white_points": sum(score[::2]),
        "black_points": sum(score[1::2]),
        "seed_points": {s: float(2 * pairs[i :: len(SEEDS)].sum()) for i, s in enumerate(SEEDS)},
        "opening_points": (2 * pairs).tolist(),
        "score_interval": np.round(100 * np.quantile(draws, [0.025, 0.975]), 2).tolist(),
        "reasons": dict(reasons),
        "played_plies": lengths,
    }
