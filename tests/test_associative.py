"""Check the linear algebra on CPU when the torch extra is available."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

module = pytest.importorskip("chess_weight_lab.associative")


def test_associative_write_and_protection() -> None:
    x = torch.tensor(
        [
            [2.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, -2.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 3.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0],
        ]
    )
    keys = module.dual(x[:2], x[2:])
    torch.testing.assert_close(x @ keys.T, torch.eye(4, 2))
    values = torch.tensor([[1.0, 0.0, -1.0], [1.0, 2.0, 3.0]])
    edit = module.Patch(keys, values)
    result = edit.write(None, (x,), torch.zeros(4, 3))
    torch.testing.assert_close(result[:2], values)
    torch.testing.assert_close(result[2:], torch.zeros(2, 3))
    with pytest.raises(ValueError, match="exceeds"):
        module.dual(x[:2, :2], x[2:, :2])


def test_compression_and_margin_fit() -> None:
    student = pytest.importorskip("chess_weight_lab.consolidate")
    patch = module.Patch(torch.eye(2), torch.diag(torch.tensor([0.5, 2.0])))
    rank_one = student.leading(patch)
    torch.testing.assert_close(
        rank_one.keys.T @ rank_one.values, torch.diag(torch.tensor([0.0, 2.0]))
    )
    x = torch.eye(3)
    base = torch.tensor([-1.0, 2.0, 1.5])
    direction = torch.tensor([1.0, -2.0])
    update = student.fit(x, base, direction, np.array([0, 1, 0]), 1.0)
    scores = update.write(None, (x,), torch.zeros(3, 2)) @ direction
    torch.testing.assert_close(base + scores, torch.tensor([1.0, -1.0, 1.5]))
