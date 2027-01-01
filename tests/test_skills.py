"""Exact paired labels, gate errors, and game records."""

import json
from copy import deepcopy
from pathlib import Path

import chess
import numpy as np
import pytest

from chess_weight_lab.capture import prompts
from chess_weight_lab.games import (
    PLIES,
    assignments,
    audit_games,
    mate_count,
    outcome,
    players,
    starts,
)
from chess_weight_lab.model import FrozenModel
from chess_weight_lab.rule_data import ROOT as STUDENTS
from chess_weight_lab.skill_data import ROOT, load
from chess_weight_lab.skill_policy import choose
from chess_weight_lab.skill_report import audit, report


def test_transfer_and_labels() -> None:
    data = load()
    for split, pairs in data.items():
        task = split.split("_", 1)[1]
        for i, p in enumerate(pairs):
            boards = [chess.Board(fen) for fen in p.boards]
            assert len(set(p.labels())) == 2
            assert all(b.turn == (i % 2 == 0) for b in boards)
            diff = boards[0].occupied ^ boards[1].occupied
            assert diff.bit_count() == 2
            moves = [chess.Move.from_uci(u) for u in p.moves]
            if task.endswith("check"):
                assert "gives check" in prompts(p)[0]
                assert moves[0].from_square != moves[1].from_square
                for b, answer in zip(boards, p.labels(), strict=True):
                    king = b.king(not b.turn)
                    assert king is not None and diff & chess.BB_SQUARES[king]
                    assert b.gives_check(moves[answer])
                    assert not b.gives_check(moves[1 - answer])
                    kinds = {b.piece_type_at(m.from_square) for m in moves}
                    assert len(kinds) == 1
                    assert (chess.QUEEN in kinds) == (task == "queen_check")
            else:
                assert "immediate recapture" in prompts(p)[0]
                for b, answer in zip(boards, p.labels(), strict=True):
                    for j, m in enumerate(moves):
                        after = b.copy()
                        after.push(m)
                        replies = [r for r in after.legal_moves if r.to_square == m.to_square]
                        assert bool(replies) == (j != answer)
                        if replies:
                            piece = after.piece_type_at(replies[0].from_square)
                            assert piece is not None
                            assert chess.piece_name(piece) == (
                                "rook" if task == "blocker" else task
                            )


def test_loss_veto_and_replay() -> None:
    trace = json.loads((ROOT / "seed-31.json").read_text(encoding="utf-8"))
    student = json.loads((STUDENTS / "seed-31.json").read_text(encoding="utf-8"))
    stage = trace["stages"]["defense"]
    before = stage["baseline"]
    candidate = deepcopy(stage["candidates"][0])
    assert choose(before, [candidate], "defense") == 1
    candidate["gate"]["rook"] = "0" * 128
    assert choose(before, [candidate], "defense") == 0
    candidate = deepcopy(stage["candidates"][0])
    index = before["memory"].index("1")
    mask = list(candidate["memory"])
    mask[index] = "0"
    candidate["memory"] = "".join(mask)
    assert choose(before, [candidate], "defense") == 0
    trace["stages"]["check"]["choice"] = 1
    with pytest.raises(ValueError, match="selection"):
        audit(trace, student, 31)


def test_games_and_draws(tmp_path: Path) -> None:
    openings = starts()
    assert len({b.fen() for b in openings}) == 12
    assert all(b.ply() == PLIES for b in openings)
    assert players(0) == players(1)[::-1]
    b = chess.Board()
    for move in ["Nf3", "Nf6", "Ng1", "Ng8"] * 2:
        b.push_san(move)
    result = outcome(b)
    assert result is not None and result.termination == chess.Termination.THREEFOLD_REPETITION
    attack = chess.Board()
    for san in ["f3", "e5", "g4"]:
        attack.push_san(san)
    position = attack.copy()
    assert mate_count(attack) == 1
    assert attack == position and attack.move_stack == position.move_stack
    partial = tmp_path / "partial.pgn"
    partial.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="pairing"):
        audit_games(partial)


def test_turn_snapshot() -> None:
    games = [chess.Board() for _ in range(4)]
    for san in ["f3", "e5", "g4"]:
        games[1].push_san(san)
    games[0].push_san("e4")
    groups = assignments(games)
    assert groups == {None: [0, 3], 31: [1], 61: [2]}
    games[1].push_san("Qh4#")
    games[0].push_san("e5")
    assert groups[None] == [0, 3]
    assert assignments(games) == {31: [0], 61: [2], None: [3]}


def test_rank_combines_opposite_orders() -> None:
    pytest.importorskip("torch")
    arena = pytest.importorskip("chess_weight_lab.arena")

    class Model(FrozenModel):
        def __init__(self) -> None:
            pass

        def hidden(self, prompts: list[str]) -> np.ndarray:
            assert "A: e2e4" in prompts[0] and "C: e2e4" in prompts[1]
            return np.array([[0, 3, 4], [1, 2, 7]])

    player = arena.Player.__new__(arena.Player)
    player.model = Model()
    player.letters = list("ABC")
    player.readout = np.eye(3)
    assert player.rank([("fen", ["e2e4", "d2d4", "g1f3"])]) == [["e2e4", "d2d4"]]


def test_legal_list_overflow_and_forced_reply() -> None:
    pytest.importorskip("torch")
    arena = pytest.importorskip("chess_weight_lab.arena")
    lengths = []

    class Player(arena.Player):
        def rank(self, groups: list[tuple[str, list[str]]]) -> list[list[str]]:
            lengths.append([len(moves) for _, moves in groups])
            return [moves[:2] for _, moves in groups]

    player = Player.__new__(Player)
    player.letters = list(arena.ALPHABET)
    boards = [
        chess.Board("7k/8/2Q5/8/1Q6/3Q4/5Q2/K7 w - - 0 1"),
        chess.Board("k7/8/2K5/8/8/8/8/1R6 b - - 0 1"),
    ]
    choices = player.choose(boards)
    assert lengths == [[52, 47, 1], [4], [2, 1]]
    for board, move in zip(boards, choices, strict=True):
        assert board.is_valid() and board.is_legal(chess.Move.from_uci(move))


def test_audit_rejects_changed_result(tmp_path: Path) -> None:
    pgn = (ROOT / "match.pgn").read_text(encoding="utf-8")
    altered = tmp_path / "altered.pgn"
    altered.write_text(pgn.replace('[Termination "', '[Termination "bad', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong result"):
        audit_games(altered)


def test_reference_study() -> None:
    study = report()
    assert [r["choices"]["defense"] for r in study["runs"]] == [1, 0, 0]
    assert all(r["choices"]["check"] == 0 for r in study["runs"])
    attempts = [d for r in study["runs"] for d in r["diagnostics"].values()]
    assert sum(d["attempts"] for d in attempts) == 30
    assert sum(d["rook_declines"] for d in attempts) == 23
    assert not any(d["replay_declines"] for d in attempts)
    for arm in ("check", "experts"):
        assert study["results"][arm]["memory"]["lost_answers"] == 0
    experts = study["results"]["experts"]
    assert all(experts["fit_" + key]["pct"] == 100 for key in ("bishop", "knight", "check"))
    assert experts["queen_straight"]["pair_count"] == 42
    assert sum(experts["queen_straight"]["pairs"]) == 4
    assert sum(study["results"]["parent"]["queen_straight"]["pairs"]) == 62
    assert sum(study["match"][k] for k in ("wins", "draws", "losses")) == 24
