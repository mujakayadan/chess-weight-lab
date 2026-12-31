"""Audit geometry, strict repair, retention, and independently reloaded predictions."""

import json
from copy import deepcopy

import chess
import numpy as np
import pytest

from chess_weight_lab.capture import SEEDS, targets
from chess_weight_lab.program import bits, decode
from chess_weight_lab.recursion_report import audit as audit_prior
from chess_weight_lab.repair_data import (
    ANCHORS,
    ARMS,
    PRIOR,
    ROOT,
    TESTS,
    alterations,
    history,
    inherited,
    study,
)
from chess_weight_lab.repair_report import audit, read, report
from chess_weight_lab.scenes import PER_ROUND, ROUNDS, defender, load


def test_new_geometries() -> None:
    pairs = study()
    assert len(pairs["anchors"]) + len(inherited(history()[SEEDS[0]])) == ANCHORS
    for name in ("source", "test_source", "test_rear"):
        for i, p in enumerate(pairs[name]):
            a, b = map(chess.Move.from_uci, p.moves)
            assert a.from_square != b.from_square
            for j, fen in enumerate(p.boards):
                board = chess.Board(fen)
                assert board.turn == (i % 2 == 0)
                assert board.piece_type_at(a.from_square) == board.piece_type_at(b.from_square)
                pawns = board.pieces(chess.PAWN, board.turn)
                rook = defender(board)
                safe = (a, b)[p.labels()[j]].to_square
                unsafe = (b, a)[p.labels()[j]].to_square
                assert chess.between(rook, safe) & pawns.mask
                if name == "test_rear":
                    assert len(pawns) == 2
                    assert any(chess.between(unsafe, sq) & chess.BB_SQUARES[rook] for sq in pawns)


def test_experiment_three_continuity() -> None:
    previous = history()
    old = load()
    checks = json.loads((PRIOR / "repairs.json").read_text(encoding="utf-8"))
    for trace in read(ROOT):
        seed = trace["seed"]
        gate, test = audit_prior(previous[seed], "self", old["source"])
        validation = "".join(gate[n[5:]]["hit"] for n in old if n.startswith("gate_"))
        final = decode(checks[str(seed)]["final"], len(old["source"]))
        altered = bits(final == targets(old["source"]))
        initial = trace["arms"]["memory"]["initial"]
        assert initial.startswith(validation)
        assert initial.endswith(altered)
        assert test["blocker"]["hit"] == trace["tests"]["parent"]["single"]


def test_log_replay() -> None:
    boards = study()
    for t in read(ROOT):
        primary = t["arms"]["memory"]
        for i, squares in enumerate(primary["squares"]):
            source = boards["source"][i * PER_ROUND : (i + 1) * PER_ROUND]
            changed = alterations(source, squares)
            assert [p.labels() for p in source] == [p.labels() for p in changed]
        alterations(boards["test_source"], t["test_squares"])
        for arm in ARMS:
            summary, memory = audit(t["arms"][arm], arm)
            if arm != "local":
                assert not summary["lost_initial"]
            assert memory.shape == (ANCHORS + 2 * PER_ROUND * ROUNDS, 2)
            assert set(t["tests"][arm]) == set(TESTS)


def test_reference_study() -> None:
    results = report(ROOT)
    primary = results["memory"]
    assert primary["restart"]["replayed"] == 5376
    assert primary["restart"]["mutant_pair_pct"][0] == results["parent"]["test_mutant"]["pair_pct"]
    assert primary["restart"]["mutant_pair_pct"][-1] == primary["test_mutant"]["pair_pct"]
    assert sum(r["triggers"] for r in primary["runs"]) == 120
    assert sum(r["repaired"] for r in primary["runs"]) == 114
    assert sum(r["still_correct"] for r in primary["runs"]) == 115
    assert sum(r["lost_initial"] for r in results["local"]["runs"]) == 549


def test_incomplete_repairs_and_forgetting_fail_closed() -> None:
    log = read(ROOT)[0]["arms"]["memory"]
    row = log["rounds"][0]
    assert row["accepted"]
    failures = decode(row["source"], PER_ROUND) & ~decode(row["mutant"], PER_ROUND)
    error = int(np.flatnonzero(failures)[0]) - 2 * PER_ROUND
    previous = log["initial"].index("1")
    for index in (error, previous):
        invalid = deepcopy(log)
        r = invalid["rounds"][0]
        answers = list(r["candidate"])
        assert answers[index] == "1"
        answers[index] = "0"
        r["candidate"] = "".join(answers)
        with pytest.raises(ValueError, match="decision"):
            audit(invalid, "memory")
