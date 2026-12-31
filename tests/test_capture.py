"""Audit the complete paired corpus and the published inference traces on CPU."""

import json
from pathlib import Path

import chess
import numpy as np
import pytest

from chess_weight_lab.capture import ARMS, feedback, load_pairs, prompts, targets
from chess_weight_lab.paired_report import difference, outcomes, read_run, report
from chess_weight_lab.pairs import BLOCKERS, DATA, MARGIN, Pair, geometry, safe

RUN = Path("counterfactual/run.json")
FOLLOW = Path("counterfactual/followup.json")


def audit_pair(pair: Pair, block: bool) -> None:
    assert sorted(pair.labels()) == [0, 1]
    assert pair.moves == sorted(pair.moves) and pair.moves[0][:2] == pair.moves[1][:2]
    assert len(pair.boards) == 2 and len(pair.scores) == 2
    assert len(pair.deep) == (0 if pair.split in ("fit", "gate") else 2)
    first, second = map(chess.Board, pair.boards)
    assert first.turn == second.turn
    piece = chess.BISHOP if pair.split == "transfer" else chess.ROOK
    for i, board in enumerate((first, second)):
        assert board.is_valid() and not board.is_check()
        (defender,) = board.pieces(piece, not board.turn)
        winner = pair.labels()[i]
        assert safe(board, pair.moves, defender) == winner
        for values in (pair.scores, pair.deep):
            if values:
                assert values[i][winner] - values[i][1 - winner] >= MARGIN
        for j, move in enumerate(map(chess.Move.from_uci, pair.moves)):
            assert board.is_legal(move) and board.is_capture(move) and not board.gives_check(move)
            board.push(move)
            replies = [m.from_square for m in board.legal_moves if m.to_square == move.to_square]
            assert replies == ([] if j == winner else [defender])
            board.pop()
        if block:
            assert len(board.pieces(chess.PAWN, board.turn)) == (2 if pair.split == "decoy" else 1)
            for j, uci in enumerate(pair.moves):
                target = chess.Move.from_uci(uci).to_square
                assert chess.square_file(defender) == chess.square_file(
                    target
                ) or chess.square_rank(defender) == chess.square_rank(target)
                assert bool(
                    chess.between(defender, target) & board.pieces_mask(chess.PAWN, board.turn)
                ) == (j == winner)
            board.remove_piece_at(next(iter(board.pieces(chess.PAWN, board.turn))))
            if pair.split == "decoy":
                board.remove_piece_at(next(iter(board.pieces(chess.PAWN, board.turn))))
        else:
            board.remove_piece_at(defender)
    assert first.fen() == second.fen()


def test_all_pairs_are_counterfactual_and_geometry_disjoint() -> None:
    seen = set()
    for path in (DATA, BLOCKERS):
        for name, pairs in load_pairs(path).items():
            for i, pair in enumerate(pairs):
                assert chess.Board(pair.boards[0]).turn == (i % 2 == 0)
                key = geometry(pair.moves)
                assert key not in seen
                seen.add(key)
                audit_pair(pair, path == BLOCKERS and name != "retention")
    assert len(seen) == 1600


def test_prompt_order_and_labels() -> None:
    pairs = load_pairs()["fit"]
    pair = pairs[0]
    texts = prompts(pair)
    a, b = pair.moves
    assert len(set(texts)) == 4
    for i, text in enumerate(texts):
        left, right = (a, b) if i % 2 == 0 else (b, a)
        assert text.endswith(f"A: {left}\nB: {right}\nAnswer:")
        assert "score" not in text and "fit" not in text
    shuffled = targets(pairs, 31)
    np.testing.assert_array_equal(shuffled.sum(0), targets(pairs).sum(0))
    assert np.all(shuffled.sum(1) == 1) and np.any(shuffled != targets(pairs))


def test_feedback_upweights_both_boards_when_either_fails() -> None:
    labels = np.array([[0, 1], [1, 0], [1, 0]])
    scores = np.array([[0, -1], [1, 1], [1, -2]])
    weights = feedback(scores, labels)
    assert weights.mean() == pytest.approx(1)
    np.testing.assert_allclose(weights / weights[0], [1, 3, 3])
    hits = ((scores < 0) == labels)[None, ...]
    assert difference(hits, hits) == [0, 0, 0]


def test_invalid_runs_are_rejected(tmp_path: Path) -> None:
    run = read_run(RUN, DATA, ARMS)
    run["frozen"]["test"][0][0] = float("nan")
    with pytest.raises(ValueError, match="score matrix"):
        outcomes(run, "test", targets(load_pairs()["test"]))
    run["runs"].pop()
    bad = tmp_path / "invalid.json"
    bad.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing"):
        read_run(bad, DATA, ARMS)


def test_results() -> None:
    study = report(RUN, FOLLOW)
    assert study["test"]["feedback"]["solved"] == [172, 165, 165]
    assert study["test"]["uniform"]["gain_pp"] == [-0.52, -2.95, 1.91]
    assert study["test"]["one"]["gain_pp"] == [18.4, 12.85, 23.78]
    assert study["transfer"]["feedback"]["solved"] == [11, 9, 10]
    assert study["coordinate_check"]["unique"]["pairs"] == 169
    assert study["blocked"]["continue"]["solved"] == [74, 52, 82]
    assert study["blocked"]["reset"]["gain_pp"] == [-1.3, -7.29, 4.69]
    assert study["retention"]["parent"]["gain_pp"] == [-8.33, -13.54, -3.39]
    assert study["retention"]["reset"]["gain_pp"] == [9.64, 5.21, 14.06]
    assert study["decoy"]["continue"]["solved"] == [4, 8, 7]
