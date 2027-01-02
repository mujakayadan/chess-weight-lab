"""Independent replay checks for Experiment 9."""

import json

import chess
import chess.pgn
import pytest

from chess_weight_lab.mate_data import LESSONS, expand, load
from chess_weight_lab.mate_table import orbit, table
from chess_weight_lab.think_data import ROOT
from chess_weight_lab.think_report import ranking, recurrent, study, summarize
from chess_weight_lab.think_search import BUDGETS, ORDERS, prove


def check_line(board: chess.Board, node: chess.pgn.GameNode, plies: int) -> None:
    if not node.variations:
        assert board.is_checkmate()
        return
    assert plies > 0
    if board.turn == chess.WHITE:
        assert len(node.variations) == 1
    else:
        assert sorted(n.move.uci() for n in node.variations) == sorted(
            m.uci() for m in board.legal_moves
        )
    for child in node.variations:
        assert child.move in board.legal_moves
        board.push(child.move)
        check_line(board, child, plies - 1)
        board.pop()


def test_fresh_roots() -> None:
    roots, _ = study()
    fresh = roots[128:]
    assert len({(p.piece, orbit(p.state)) for p in fresh}) == 158
    assert all(table(p.piece).attack[p.state] == p.remaining and len(p.best()) == 1 for p in fresh)
    lessons = load(LESSONS, ("fit", "gate"))
    excluded = {(p.piece, orbit(p.state)) for p in expand(lessons["fit"] + lessons["gate"])}
    assert not excluded.intersection((p.piece, orbit(p.state)) for p in expand(fresh))


def test_saved_traces() -> None:
    roots, nodes = study()
    scores = ranking(ROOT)
    runs = recurrent(ROOT, roots, nodes, scores)
    costs = json.loads((ROOT / "visits.json").read_text(encoding="utf-8"))
    assert set(costs) == set(ORDERS)
    summary = summarize(roots, runs, costs)
    assert summary == json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    assert summary["3"]["facts"][0]["mate"] == 13
    expected = set()
    for order, counts in costs.items():
        for i, (_, cost) in enumerate(zip(roots, counts, strict=True)):
            if cost is not None:
                assert 1 <= cost <= max(BUDGETS)
                expected.add((i, f"{order} search in {cost} nodes"))
    with (ROOT / "proofs.pgn").open(encoding="utf-8") as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            assert not game.errors
            i = int(game.headers["Round"]) - 1
            expected.remove((i, game.headers["White"]))
            p = roots[i]
            assert game.board().fen() == p.board().fen()
            check_line(game.board(), game, 2 * p.remaining - 1)
    assert not expected


def test_budget_and_oracle_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    roots, _ = study()
    scores = ranking(ROOT)
    costs = json.loads((ROOT / "visits.json").read_text(encoding="utf-8"))

    def forbidden(*args: object) -> None:
        pytest.fail("Search used the answer key")

    monkeypatch.setattr("chess_weight_lab.mate_table.table", forbidden)
    for order in ORDERS:
        for depth in (3, 4, 5):
            ids = [i for i, p in enumerate(roots) if p.remaining == depth]
            i = next((i for i in ids if costs[order][i]), ids[0])
            cost = costs[order][i]
            assert prove(roots[i], order, scores, max(BUDGETS))[0] == cost
            if cost:
                assert prove(roots[i], order, scores, cost - 1) == (None, {})
                assert prove(roots[i], order, scores, cost)[0] == cost
    with pytest.raises(ValueError, match="configuration"):
        prove(roots[0], "facts", scores, 0)
