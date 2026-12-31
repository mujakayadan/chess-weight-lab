"""Generate one position per independent trajectory and label every legal action."""

import hashlib
import json
from pathlib import Path

import chess
import chess.engine
import numpy as np

SPLITS = {"fit": 160, "gate": 64, "test": 160}
SEED = 1823
NODES = 40_000


def sample(engine: chess.engine.SimpleEngine, rng: np.random.Generator) -> chess.Board | None:
    board = chess.Board()
    game = object()
    for _ in range(int(rng.integers(12, 43))):
        if board.is_game_over():
            return None
        if rng.random() < 0.32:
            moves = sorted(board.legal_moves, key=chess.Move.uci)
            board.push(moves[int(rng.integers(len(moves)))])
        else:
            choice = engine.play(board, chess.engine.Limit(nodes=1000), game=game)
            if choice.move is None:
                return None
            board.push(choice.move)
    if board.is_game_over() or board.legal_moves.count() < 5:
        return None
    # Use the same history-free state for the teacher and the policy.
    return chess.Board(board.fen())


def label(
    engine: chess.engine.SimpleEngine, board: chess.Board, nodes: int = NODES
) -> dict[str, int]:
    lines = engine.analyse(
        board, chess.engine.Limit(nodes=nodes), multipv=board.legal_moves.count(), game=object()
    )
    scores = {}
    for line in lines:
        score = line["score"].pov(board.turn).score(mate_score=100_000)
        if score is None:
            raise ValueError("Missing engine score")
        scores[line["pv"][0].uci()] = score
    if scores.keys() != {move.uci() for move in board.legal_moves}:
        raise ValueError("Incomplete MultiPV")
    return dict(sorted(scores.items()))


def generate(binary: Path, output: Path) -> None:
    rng = np.random.default_rng(SEED)
    seen = set()
    records = []
    with chess.engine.SimpleEngine.popen_uci(str(binary.resolve(strict=True))) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for split, count in SPLITS.items():
            for _ in range(count):
                while True:
                    board = sample(engine, rng)
                    if board is None or board.board_fen() in seen:
                        continue
                    seen.add(board.board_fen())
                    seen.add(board.mirror().board_fen())
                    break
                records.append({"split": split, "fen": board.fen(), "scores": label(engine, board)})
        data = {
            "engine": engine.id["name"],
            "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "nodes": NODES,
            "seed": SEED,
            "positions": records,
        }
    output.write_text(
        json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
