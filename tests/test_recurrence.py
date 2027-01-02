"""Check depth isolation, retention accounting and the shared update."""

from collections import Counter
from dataclasses import replace

import chess
import pytest

from chess_weight_lab.mate_data import LESSONS, Puzzle, expand, load
from chess_weight_lab.mate_table import orbit, table
from chess_weight_lab.recurrence_data import ROOT, evaluation
from chess_weight_lab.recurrence_report import Result, compare, replay, report


def test_root_and_tree_exclusions() -> None:
    groups, nodes = evaluation()
    fresh = groups["fresh"]
    assert Counter((p.piece, p.remaining) for p in fresh) == {
        (4, 3): 64,
        (5, 3): 64,
        (5, 4): 64,
        (5, 5): 64,
    }
    assert all(table(p.piece).attack[p.state] == p.remaining and len(p.best()) == 1 for p in fresh)
    assert all(len(p.replies(p.best()[0])) >= 2 for p in fresh if p.remaining == 3)
    roots = groups["shallow"] + groups["prior"] + fresh
    assert len({(p.piece, orbit(p.state)) for p in roots}) == len(roots)
    assert len(nodes) == len(set(nodes)) and set(nodes) == set(expand(roots))
    lessons = load(LESSONS, ("fit", "gate"))
    excluded = {(p.piece, orbit(p.state)) for p in expand(lessons["fit"] + lessons["gate"])}
    assert not excluded.intersection((p.piece, orbit(p.state)) for p in nodes)


def test_full_replay() -> None:
    summary = report(ROOT)
    assert summary["anchor"]["shallow"]["depths"] == [48, 38]
    for seed, two, eight in ((31, 29, 33), (61, 32, 37), (97, 32, 39)):
        run = summary[f"shared-{seed}"]
        assert run["2"]["fresh"]["solved"] == two
        assert run["8"]["fresh"]["solved"] == eight
        assert run["8"]["shallow"]["lost"] == 0
        assert run["8"]["shallow"]["lost_anchor"] == 0


def test_gains_do_not_cancel_forgetting() -> None:
    a, b = load(LESSONS, ("fit", "gate"))["fit"][:2]
    first = Result({a: "A", b: "B"}, {a}, {a})
    last = Result({a: "B", b: "A"}, {b}, {b})
    row = compare({"pair": [a, b]}, last, first, first)["pair"]
    assert row["solved"] == row["gained"] == row["lost"] == row["lost_anchor"] == 1
    assert row["changed"] == 2


def test_invalid_decisions() -> None:
    p = Puzzle(chess.ROOK, (2, 25, 0), 3)
    opts = {p: p.options(), replace(p, remaining=4): p.options()}
    with pytest.raises(ValueError, match="deadline"):
        replay({}, opts, [0, 1])
    with pytest.raises(ValueError, match="index"):
        replay({}, opts, [-1, 0])


def test_update_and_scale() -> None:
    torch = pytest.importorskip("torch")
    from chess_weight_lab.recurrence import BoardSet, Update, match_scale

    torch.manual_seed(77)
    x = torch.randn(2, 4, 5)
    anchor = torch.tensor([[1.0, -1.0, -torch.inf, -torch.inf], [0.0, 1.0, 2.0, 3.0]])
    boards = BoardSet(x, anchor, torch.isfinite(anchor))
    net = Update(5).eval().requires_grad_(False)
    rows = net(boards, 8)
    assert all(torch.isneginf(row[~boards.valid]).all() for row in rows)
    torch.testing.assert_close(net(boards, 2)[1], rows[1])
    torch.testing.assert_close(net(boards, 8, fixed_context=True)[0], rows[0])
    perm = torch.tensor([3, 1, 2, 0])
    shuffled = BoardSet(x[:, perm], anchor[:, perm], boards.valid[:, perm])
    torch.testing.assert_close(net(shuffled, 8)[-1], rows[-1][:, perm])
    early = anchor + torch.tensor([1.0, 3.0, 1.0, 3.0])
    matched = match_scale(boards, early, anchor + 2 * (early - anchor).nan_to_num())
    torch.testing.assert_close(matched, anchor + torch.tensor([-2.0, 2.0, -2.0, 2.0]))
