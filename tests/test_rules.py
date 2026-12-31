"""Cross-check the geometry, transfer controls, and strict memory contract."""

import json
from copy import deepcopy

import chess
import numpy as np
import pytest

from chess_weight_lab.capture import SEEDS, targets
from chess_weight_lab.repair_data import ROOT as REPAIRS
from chess_weight_lab.repair_data import history
from chess_weight_lab.repair_report import read
from chess_weight_lab.rule_data import ROOT, TESTS, N, load
from chess_weight_lab.rule_report import check, report
from chess_weight_lab.rules import describe, encode, induce, predict


@pytest.fixture(scope="module")
def boards() -> dict:
    return load()


def test_matched_families(boards: dict) -> None:
    for name in TESTS:
        assert len(boards[name]) == N
        for i, p in enumerate(boards[name]):
            for f in p.boards:
                board = chess.Board(f)
                assert board.turn == (i % 2 == 0)
                piece = chess.BISHOP if name == "bishop" else chess.ROOK
                assert len(board.pieces(piece, not board.turn)) == 1
    for p, a, k in zip(boards["pawn"], boards["altered"], boards["knight"], strict=True):
        assert p.moves == a.moves == k.moves
        assert p.labels() == a.labels() == k.labels()
        for f, g, h in zip(p.boards, a.boards, k.boards, strict=True):
            board, altered, knight = map(chess.Board, (f, g, h))
            (sq,) = board.pieces(chess.PAWN, board.turn)
            assert knight.piece_type_at(sq) == chess.KNIGHT
            assert len(altered.pieces(chess.PAWN, board.turn)) == 2
            assert all(altered.piece_at(s) == v for s, v in board.piece_map().items())


def test_rule_induction_uses_answers(boards: dict) -> None:
    pairs = boards["pawn"] + boards["rook"]
    x = encode(pairs)
    y = targets(pairs).flatten()
    r = induce(x, y)
    assert describe(r) == ["axis", "not between"]
    np.testing.assert_array_equal(predict(x, r), y)
    assert induce(x, 1 - y) != r
    assert (predict(encode(boards["bishop"]), r) == -1).all()


def test_retention_fails_closed() -> None:
    t = json.loads((ROOT / f"seed-{SEEDS[0]}.json").read_text(encoding="utf-8"))
    source = read(REPAIRS)[0]
    parent = history()[SEEDS[0]]
    corrupted = deepcopy(t)
    arm = corrupted["arms"]["practice"]
    idx = t["initial"].index("1")
    hit = list(arm["attempts"][-1])
    hit[idx] = "0"
    arm["attempts"][-1] = "".join(hit)
    with pytest.raises(ValueError, match="retention"):
        check(corrupted, source, parent)
    t["replay"]["imitate"] = ""
    with pytest.raises(ValueError, match="Restart"):
        check(t, source, parent)


def test_reference_replay() -> None:
    summary = report()
    assert sum(r["protected"] for r in summary["runs"]) == 3958
    assert sum(r["retention"]["svd"]["lost"] for r in summary["runs"]) == 247
    for row in summary["runs"]:
        assert row["compact_bytes"] == 32768
        assert row["rules"]["protected"] == ["axis", "not between"]
        assert not row["retention"]["imitate"]["gained"]
        assert row["retention"]["practice"]["gained"] + row["protected"] == row["seen"]
        assert row["retention"]["rule"]["admitted"]
        assert row["retention"]["practice"]["admitted"]
    results = summary["transfer"]
    assert results["rule"]["altered"]["solved"] == [43, 47, 52]
    assert results["rule"]["rook"]["lost"] == 106
    assert results["teacher"]["joint"]["solved"] == [27, 24, 26]
    assert results["symbolic"]["joint"]["percent"] == 100
    assert all(row["rules"]["abstentions"]["bishop"] == 2 * N for row in summary["runs"])
    assert sum(row["rules"]["permutations"]["same_rule"] for row in summary["runs"]) == 1407
