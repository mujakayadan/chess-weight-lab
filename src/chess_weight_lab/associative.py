"""Additive writes at the final MLP's down projection, without backpropagation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .internal import Batch, Tail
from .recursive import Writer

STRENGTHS = (0.5, 0.75, 1.0, 1.25, 1.5)


def dual(keys: Any, protected: Any) -> Any:
    """Minimum-norm keys for unit response on errors and zero on protected inputs."""
    count = len(keys)
    x = torch.cat((keys, protected)).double()
    if len(x) > x.shape[1]:
        raise ValueError("Memory exceeds input dimension")
    lengths = x.norm(dim=1, keepdim=True).clamp_min(1e-10)
    x = x / lengths
    gram = x @ x.T
    gram.diagonal().add_(1e-10)
    rhs = torch.eye(len(x), count, dtype=x.dtype, device=x.device)
    return ((torch.linalg.solve(gram, rhs).T @ x) / lengths[:count]).float()


@dataclass
class Patch:
    keys: Any
    values: Any

    def extend(self, keys: Any, values: Any) -> Patch:
        return Patch(torch.cat((self.keys, keys)), torch.cat((self.values, values)))

    def write(self, _layer: Any, args: tuple, out: Any) -> Any:
        if not len(self.keys):
            return out
        change = (args[0].float() @ self.keys.T) @ self.values
        return out + change.to(out.dtype)


class Editor:
    def __init__(self, tail: Tail) -> None:
        self.tail = tail
        self.layer = tail.layers[-1]
        self.projection = self.layer.mlp.down_proj
        rows, cols = self.projection.weight.shape
        self.patch = Patch(torch.empty(0, cols, device="cuda"), torch.empty(0, rows, device="cuda"))

    def hook(self, _layer: Any, args: tuple, out: Any) -> Any:
        return self.patch.write(_layer, args, out)

    def features(self, batches: list[Batch]) -> tuple[np.ndarray, Any, Any]:
        keys = []
        hidden = []

        def inputs(_layer: Any, args: tuple) -> None:
            keys.append(args[0][:, -1].float().clone())

        def outputs(_layer: Any, _args: tuple, out: Any) -> None:
            hidden.append(out[:, -1].float().clone())

        pre = self.projection.register_forward_pre_hook(inputs)
        post = self.layer.register_forward_hook(outputs)
        try:
            margins = self.tail.evaluate(batches)
        finally:
            pre.remove()
            post.remove()
        return (
            margins,
            torch.cat(keys).view(-1, 2, self.patch.keys.shape[1]),
            torch.cat(hidden).view(-1, 2, self.patch.values.shape[1]),
        )

    def propose(
        self,
        writer: Writer,
        mutant: Batch,
        keys: Any,
        protected: Any,
        delta: Any,
        failed: np.ndarray,
        labels: np.ndarray,
        fixed: bool,
    ) -> list[float]:
        # Each board contributes one key per presentation order.
        k = dual(keys.flatten(0, 1), protected.flatten(0, 1))
        base = self.patch
        values = delta.flatten(0, 1)
        if fixed:
            self.patch = base.extend(k, values)
            return [1.0] * len(keys)
        margins = []
        try:
            for factor in STRENGTHS:
                self.patch = base.extend(k, values * factor)
                margins.append(self.tail.evaluate([mutant])[failed] * (1 - 2 * labels[failed]))
        finally:
            self.patch = base
        letters = "ABCDE"
        texts = []
        choices = []
        for row in np.array(margins).T:
            readings = ", ".join(
                f"{c} x{v}: {m:.3f}" for c, v, m in zip(letters, STRENGTHS, row, strict=True)
            )
            texts.append(
                "Choose your smallest reliable chess weight repair. Positive margins fix the mistake. "
                f"Measured margins by step: {readings}. Answer with one letter.\nAnswer:"
            )
            choices.append(
                "".join(c for c, m in zip(letters, row, strict=True) if m > 0) or letters
            )
        selected = [STRENGTHS[letters.index(c)] for c in writer.decode(texts, choices)]
        scales = torch.tensor(selected, device="cuda").repeat_interleave(2)
        self.patch = base.extend(k, values * scales[:, None])
        return selected
