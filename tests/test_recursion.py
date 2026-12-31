"""Check the self-edit experiment from its public traces, without CUDA."""

from copy import deepcopy

import chess
import numpy as np
import pytest

from chess_weight_lab.capture import RANK
from chess_weight_lab.program import (
    ARMS,
    BOUND,
    NAMES,
    accept,
    apply,
    best_step,
    bits,
    decode,
    score,
)
from chess_weight_lab.recursion_report import audit, read, report
from chess_weight_lab.scenes import PER_ROUND, ROOT, SKILLS, defender, load, options


def test_admission_protects_answers_even_when_the_pair_total_holds() -> None:
    labels = np.array([[0, 1], [0, 1]])
    gate = {k: score(np.array([[1, -1], [-1, 1]]), labels) for k in SKILLS}
    candidate = deepcopy(gate)
    assert not accept(gate, candidate)
    candidate["decoy"] = score(np.array([[2, -2], [-1, 1]]), labels)
    assert accept(gate, candidate)
    candidate["blocker"] = score(np.array([[-1, 1], [1, -1]]), labels)
    assert not accept(gate, candidate)
    candidate["blocker"] = gate["blocker"]
    candidate["decoy"] = score(np.array([[0, 0], [0, 0]]), labels)
    assert not accept(gate, candidate)


def test_program_is_bounded_and_reversible() -> None:
    parent = np.zeros((len(NAMES), RANK), dtype=int)
    state = parent
    for _ in range(6):
        state = apply(state, [0, 2, 4, 6], [-2, 2, 0, 1])
    assert not parent.any()
    assert (state[0, 0], state[1, 2], state[2, 4], state[3, 6]) == (-BOUND, BOUND, 0, BOUND)
    with pytest.raises(ValueError):
        apply(state, [0, 0, 0, RANK], [0, 0, 0, 1])
    with pytest.raises(ValueError):
        apply(state, [0] * 4, [3] * 4)
    assert best_step([1, 1, 1]) == 0
    assert best_step([1, 3, 2]) == -2
    with pytest.raises(ValueError):
        decode("0021", 2)
    assert bits(decode("1001", 2)) == "1001"


def test_mutations_and_control_programs() -> None:
    scenes = load()
    traces = read(ROOT)
    source = scenes["source"]
    legal = [options(fen, p.moves) for p in source for fen in p.boards]
    assert min(map(len, legal)) >= 2
    for t in traces:
        for arm in ARMS:
            audit(t, arm, source)
            for i, row in enumerate(t["arms"][arm]["history"]):
                assert len(row["squares"]) == 2 * PER_ROUND
                for j, square in enumerate(row["squares"]):
                    assert square in legal[2 * i * PER_ROUND + j]
                if arm == "greedy" and row["failures"]:
                    assert row["steps"] == [best_step(v) for v in row["probes"]]
                if arm != "random_square" and i == 0:
                    assert row["squares"] == t["arms"]["self"]["history"][0]["squares"]
    bad = deepcopy(traces[0])
    bad["arms"]["self"]["history"][0]["failures"] += 1
    with pytest.raises(ValueError, match="counterexample"):
        audit(bad, "self", source)


def test_decoys_have_one_pawn_beyond_the_attacked_target() -> None:
    for p in load()["test_decoy"]:
        for fen, answer in zip(p.boards, p.labels(), strict=True):
            board = chess.Board(fen)
            attacker = defender(board)
            pawns = board.pieces(chess.PAWN, board.turn)
            safe, unsafe = [chess.Move.from_uci(p.moves[i]).to_square for i in (answer, 1 - answer)]
            assert len(pawns) == 2
            assert chess.between(attacker, safe) & pawns.mask
            assert any(chess.between(attacker, sq) & chess.BB_SQUARES[unsafe] for sq in pawns)


def test_published_results_and_forgetting() -> None:
    result = report(ROOT)
    assert result["fixed"] == {
        "original_correct": 894,
        "model": 179,
        "random": 152,
        "per_attempt_gain_pp": [2.34, 0.43, 4.25],
    }
    model = result["self"]
    assert model["accepted"] == [2, 1, 6]
    assert model["failures"] == [68, 54, 55]
    assert model["decoy"]["solved"] == [7, 7, 7]
    assert result["parent"]["decoy"]["self_minus_arm_pp"] == [-1.82, -3.65, -0.26]
    assert sum(x["final"] for x in model["repairs"]) == 7
    assert sum(x["final_new_errors"] for x in model["repairs"]) == 6
    assert model["rook"]["lost_pairs"] == model["rook"]["gained_pairs"] == 6
    assert model["blocker"]["lost_pairs"] == 10
    for t in read(ROOT):
        for row in t["arms"]["self"]["history"]:
            if row["accepted"]:
                assert any(
                    a == "1" and b == "0"
                    for skill in ("rook", "blocker")
                    for a, b in zip(t["test"][skill]["hit"], row["test"][skill]["hit"], strict=True)
                )
