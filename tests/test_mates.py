"""Verify mate distances, disjoint solution families and adversarial score accounting."""

import json
from pathlib import Path

import chess
import chess.pgn
import pytest

from chess_weight_lab.mate_data import (
    LESSONS,
    ROOT,
    TEST,
    generate,
    load,
    serialize,
    solutions,
)
from chess_weight_lab.mate_report import branches, check_data, conversion, proofs, report
from chess_weight_lab.mate_table import PIECES, orbit, table, verify


def test_table_recurrences() -> None:
    for piece in PIECES:
        result = verify(piece)
        assert result["defender"] == 28056
        assert result["attacker"] == (21959 if piece == chess.ROOK else 18081)
    assert table(chess.ROOK).defense[2, 25, 0] == 4


def test_published_splits() -> None:
    data = generate()
    assert serialize(data, ("fit", "gate")) == LESSONS.read_text(encoding="utf-8")
    assert serialize(data, ("test",)) == TEST.read_text(encoding="utf-8")
    assert data["test"] == check_data()
    for roots in data.values():
        for p in roots:
            moves = p.options()
            assert set(moves) == {m.uci() for m in p.board().legal_moves}
            front, back = p.prompts()
            assert f"A:{moves[0]} " in front and f"A:{moves[-1]} " in back
            assert orbit(orbit(p.state)) == orbit(p.state)
            assert len(p.best()) == 1


def test_forbid_hidden_deeper_lessons(tmp_path: Path) -> None:
    data = json.loads(LESSONS.read_text(encoding="utf-8"))
    mate = next(p for p in check_data() if p.remaining == 3)
    path = tmp_path / "puzzles.json"
    for key in ("fit", "gate"):
        previous = data[key][0]
        for depth, error in ((3, "Forbidden mate depth"), (2, "Incorrect depth")):
            data[key][0] = [mate.board().fen(), depth]
            path.write_text(json.dumps(data), encoding="utf-8")
            with pytest.raises(ValueError, match=error):
                load(path, ("fit", "gate"))
        data[key][0] = previous


def test_one_refutation_is_enough() -> None:
    root = next(p for p in check_data() if p.remaining == 3)
    tree = branches([root])
    policy = {p: next(iter(options)) for p, options in tree.items()}
    assert conversion(tree, policy)[root]
    replies = tree[root][policy[root]]
    assert len(replies) >= 2
    refutation = replies[-1]
    policy[refutation] = next(u for u in refutation.options() if u not in tree[refutation])
    solved = conversion(tree, policy)
    assert solved[replies[0]] and not solved[root]


def verify_line(node: chess.pgn.GameNode, remaining: int) -> None:
    b = node.board()
    if node.is_end():
        assert b.is_checkmate()
        return
    assert remaining > 0
    if b.turn:
        assert len(node.variations) == 1
    else:
        assert {n.move for n in node.variations} == set(b.legal_moves)
    for child in node.variations:
        verify_line(child, remaining - 1)


def test_all_defenses_in_pgn() -> None:
    roots = check_data()
    path = ROOT / "solutions.pgn"
    assert path.read_text(encoding="utf-8") == solutions(roots)
    with path.open(encoding="utf-8") as stream:
        for p in roots:
            if p.remaining != 3:
                continue
            game = chess.pgn.read_game(stream)
            assert game is not None and not game.errors and game.board() == p.board()
            verify_line(game, 5)
        assert chess.pgn.read_game(stream) is None


def test_reference_mates() -> None:
    scores = report()["depths"]
    assert [scores[d]["puzzles"] for d in (1, 2, 3)] == [48, 48, 128]
    final = scores[3]["scores"]
    assert final["replay"]["first"] == [4, 7, 2]
    assert final["replay"]["complete"] == [0, 0, 0]
    assert final["consequences"]["complete"] == [42]
    assert final["probe_facts"]["complete"] == [13]
    assert final["probe_facts"]["novel_complete"] == [1]
    assert scores[3]["unseen_key_features"] == 34


def test_model_proofs() -> None:
    path = ROOT / "proofs.pgn"
    assert path.read_text(encoding="utf-8") == proofs()
    roots = [p for p in check_data() if p.remaining == 3]
    games = set()
    with path.open(encoding="utf-8") as stream:
        while (game := chess.pgn.read_game(stream)) is not None:
            index = int(game.headers["Round"])
            assert 1 <= index <= len(roots) and index not in games
            assert not game.errors and game.board() == roots[index - 1].board()
            assert roots[index - 1].piece == chess.ROOK
            games.add(index)
            verify_line(game, 5)
    assert len(games) == 13 and 104 in games
