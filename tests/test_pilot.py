"""Code and evidence checks that require neither a GPU nor an engine."""

import json
from pathlib import Path
from unittest.mock import Mock

import chess
import numpy as np
import pytest

from chess_weight_lab.analysis import analyze, losses
from chess_weight_lab.data import Boards, Position, read_data
from chess_weight_lab.diagnostics import crossed, diagnostics
from chess_weight_lab.edit import MENU, ROUNDS, gradient, search
from chess_weight_lab.experiment import SEEDS, evaluate, run_search, trial
from chess_weight_lab.model import FrozenModel, encode, metadata, patch
from chess_weight_lab.positions import SPLITS

DATA = Path("positions.json")
PILOT = Path("pilot")


def toy() -> Boards:
    return Boards(
        features=np.array([[0.2, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]]),
        starts=np.array([0, 2]),
        owners=np.array([0, 0, 1, 1]),
        best=np.array([1, 3]),
        loss=np.array([300, 0, 200, 0]),
        captures=np.array([False, True] * 2),
    )


def test_tie_and_rollback() -> None:
    b = toy()
    base = np.array([1.0, 0.0])
    np.testing.assert_array_equal(b.choices(np.zeros(2)), [0, 2])
    gate = toy()
    gate.loss = gate.loss[::-1]
    result = search(b, gate, base, lambda *_: 0, 7)
    np.testing.assert_array_equal(result.weights, base)
    assert all(r["gain"] <= 0 and r["gate"] == 0 for r in result.trace)


def test_trials_and_control() -> None:
    b = toy()
    w = np.array([1.0, 0.0])
    runs = trial(
        b,
        b,
        w,
        lambda p, _: next(
            i
            for i, line in enumerate(p.split("Actions:\n")[1].splitlines())
            if "all," in line and "step 1.0" in line
        ),
        0,
    )
    assert runs["recursive"].trace[0]["gain"] > 0
    assert runs["recursive"].trace[0] == runs["single"].trace[0]
    assert runs["reset"].trace[0] == runs["recursive"].trace[0]
    for result in [*runs.values(), gradient(b, b, w)]:
        assert np.linalg.norm(result.weights - w) <= np.linalg.norm(w) + 1e-6
        assert np.all(np.diff([r["gate"] for r in result.trace]) <= 0)
    with pytest.raises(ValueError, match="Invalid edit"):
        search(b, b, w, lambda *_: -1, 4)


def test_untied_patch() -> None:
    rows = np.eye(2)
    delta = np.array([0.1, -0.3])
    edited = patch(rows, delta)
    np.testing.assert_allclose(edited[0] - edited[1], rows[0] - rows[1] + delta)
    np.testing.assert_array_equal(rows, np.eye(2))


def test_all_legal_and_disjoint() -> None:
    splits = read_data(DATA)
    assert {k: len(v) for k, v in splits.items()} == SPLITS
    assert sum(len(p.moves) for v in splits.values() for p in v) == 13043
    p = splits["test"][0]
    assert p.prompts() == Position(p.fen, p.moves, tuple(reversed(p.cp))).prompts()
    with pytest.raises(ValueError, match="Illegal"):
        losses([p], [[-1]])


@pytest.mark.parametrize("error", ["duplicate", "omitted"])
def test_corrupt_dataset(tmp_path: Path, error: str) -> None:
    sample = json.loads(DATA.read_text(encoding="utf-8"))["positions"][0]
    if error == "omitted":
        sample["scores"].popitem()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"positions": [sample, sample]}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"repeated|legal"):
        read_data(bad)


def test_saved_actions_match_menu() -> None:
    logs = json.loads((PILOT / "traces.json").read_text(encoding="utf-8"))
    assert len(logs["recursive"]) == SEEDS
    for arm in ["recursive", "reset", "random"]:
        for seed, trace in enumerate(logs[arm]):
            assert len(trace) == ROUNDS
            rng = np.random.default_rng(seed)
            for entry in trace:
                option = rng.permutation(len(MENU))[entry["action"]]
                assert MENU[option] == (entry["group"], entry["step"])
            assert np.all(np.diff([r["gate"] for r in trace]) <= 0)


def test_published_findings() -> None:
    main = analyze(DATA, PILOT)
    assert main["test"]["metrics"]["recursive"]["mean_cp"] == 233.4
    assert main["extra_gain_with_fen"] == [-3.8, -39.31, 31.91]
    followup = diagnostics(read_data(DATA)["test"], PILOT)
    assert followup["deep"]["means"]["material"] == 156.35
    assert followup["original"]["paired_seed_board_intervals"]["random"] == [-2.31, 28.32]
    assert crossed(np.zeros((3, 4))) == [0.0, 0.0]


def test_score_cap() -> None:
    row = Position(chess.STARTING_FEN, ("a2a3", "b2b3"), (-100000, 0))
    assert losses([row], [[0], [1]]).tolist() == [[500], [0]]


def test_offline_pipeline_and_holdout_isolation(tmp_path: Path) -> None:
    data = {k: v[:3] for k, v in read_data(DATA).items()}
    model = Mock(spec=FrozenModel)
    model.device = "cpu"
    model.tokens = [1, 2]
    model.rows = np.eye(2, dtype=np.float32)
    model.torch = Mock()
    model.torch.__version__ = "test"
    model.torch.version.cuda = None
    model.torch.cuda.max_memory_allocated.return_value = 0
    model.select.return_value = 0
    model.hidden.side_effect = lambda prompts: np.array(
        [[len(s) % 7, len(s) % 11] for s in prompts], dtype=np.float32
    )
    encode(model, data, tmp_path, 32)
    (tmp_path / "run.json").write_text(metadata(model, DATA, 32), encoding="utf-8")
    # No test features or test positions exist in the search interface used here.
    holdout = data.pop("test")
    cached = tmp_path / "test.npy"
    pending = tmp_path / "pending.npy"
    cached.rename(pending)
    run_search(DATA, data, tmp_path, model)
    assert model.select.call_count == SEEDS * ROUNDS
    pending.rename(cached)
    moves = evaluate(holdout, tmp_path)
    for branch in moves.values():
        for choices in branch.values():
            assert losses(holdout, choices).shape[1] == len(holdout)
    tampered = tmp_path / "mismatch.json"
    tampered.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        run_search(tampered, data, tmp_path, model)
