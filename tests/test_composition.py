"""Check movement labels, held-out geometry and selection without model downloads."""

from copy import deepcopy
from itertools import combinations

import chess
import numpy as np
import pytest

from chess_weight_lab.composition_data import (
    ARMS,
    CASES,
    ROOT,
    SIZES,
    VIEWS,
    adjacent,
    decisions,
    lessons,
    load,
)
from chess_weight_lab.composition_report import read, report, standard
from chess_weight_lab.lengths import LENGTHS, fold


def test_geometries_and_queen_identity() -> None:
    used = set()
    for split, cases in load().items():
        assert len(cases) == SIZES[split] * len(CASES)
        for i, c in enumerate(cases):
            assert len({c.start, c.end, c.blocker}) == 3
            assert chess.square_distance(c.start, c.end) >= 2
            role = i % len(CASES)
            if role in (2, 3):
                p = cases[i - 2]
                assert (c.start, c.end) == (p.start, p.end) and c.blocker != p.blocker
            else:
                key = frozenset((c.start, c.end))
                assert key not in used
                used.add(key)
            assert c.reaches("rook") == (role == 0)
            assert c.reaches("bishop") == (role == 1)
            assert c.reaches("queen") == (role in (0, 1))


def test_adjacent_transfer() -> None:
    cases = adjacent()
    assert len({(p.start, p.end) for p in cases}) == len(cases) == 420
    assert all(chess.square_distance(p.start, p.end) == 1 and p.reaches("queen") for p in cases)
    assert all(p.reaches("bishop") != p.reaches("rook") for p in cases)


def test_training_boundary() -> None:
    data = load()
    for view in VIEWS:
        for part in ("fit", "validation"):
            for arm in ARMS:
                prompts, y = lessons(data[part], arm, view)
                assert len(prompts) == len(y) and y.mean() == 0.2
                for t in prompts:
                    assert "queen" not in t and "dax" not in t
                    assert ("rook" in t) != ("bishop" in t)
    with pytest.raises(ValueError, match="Unknown lesson"):
        lessons(data["fit"], "queen", "squares")


def test_unseen_lengths() -> None:
    for d in LENGTHS:
        groups = fold(d)
        signatures = [{p.prompt("distances", "rook") for p in group} for group in groups]
        assert all(not a & b for a, b in combinations(signatures, 2))
        assert len(signatures[-1]) == 2 * d + 4
        for c in groups[-1]:
            assert len({c.start, c.end, c.blocker}) == 3
            assert chess.square_distance(c.start, c.end) == d
            assert c.reaches("queen") == (c.reaches("rook") or c.reaches("bishop"))


def test_matched_folds() -> None:
    for d in LENGTHS:
        train, gate, test = fold(d, True)
        assert test == fold(d)[2]
        assert (len(train), len(gate)) == (480, 120)
        seen = set()
        for cases in (train, gate, test):
            signatures = {c.prompt("distances", "rook") for c in cases}
            assert not seen & signatures
            seen.update(signatures)
        for i, p in enumerate(train + gate):
            assert p.reaches("rook") == (i % 5 == 0)
            assert p.reaches("bishop") == (i % 5 == 1)


def test_reject_malformed_decisions() -> None:
    with pytest.raises(ValueError, match="answer vector"):
        decisions("01x", 3)
    with pytest.raises(ValueError, match="answer vector"):
        decisions("01", 1)
    data = load()
    trace = read(ROOT / "squares.json")
    altered = deepcopy(trace)
    altered["runs"]["squares-joint-31"]["validation"].pop()
    with pytest.raises(ValueError, match="training record"):
        standard(altered, data, "squares")
    trace["paths"] = "0" * 64
    with pytest.raises(ValueError, match="Study mismatch"):
        standard(trace, data, "squares")


def test_reference_composition() -> None:
    study = report()
    assert study["squares"]["repeated_descriptions"] == 0
    assert study["distances"]["repeated_descriptions"] == 295
    assert study["distances"]["scores"]["joint"]["queen"]["by_seed"] == [56, 55, 4]
    assert study["distances"]["joint_all_pieces"] == [0, 23, 2]
    assert study["squares"]["scores"]["joint"]["queen"]["by_seed"] == [1, 0, 0]
    assert sum(s["cases"] for s in study["lengths"]["folds"].values()) == 78
    assert study["matched"]["queen_counts"] == {
        "valid": [52, 54],
        "blocked": [54, 54],
        "off_axis": [63, 126],
    }
    for v in VIEWS:
        for row in study[v]["scores"].values():
            for details in row.values():
                assert np.isclose(
                    details["accuracy"], np.mean(list(details["by_case"].values())), atol=0.01
                )
