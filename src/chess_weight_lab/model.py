"""Frozen Qwen encoder. The only writable parameters are two untied output rows."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import chess
import numpy as np

from .data import Position

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def single_token(tokenizer: Any, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected one token for {text!r}")
    return ids[0]


class FrozenModel:
    def __init__(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the gpu extra for inference") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device required")
        self.torch = torch
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
        if tokenizer is None:
            raise ValueError("Missing tokenizer")
        self.tokenizer = tokenizer
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, dtype=torch.bfloat16, use_safetensors=True
            )
            .eval()
            .to("cuda")
        )
        self.tokens = [single_token(self.tokenizer, s) for s in (" Yes", " No")]
        self.rows = (
            self.net.get_output_embeddings().weight[self.tokens].detach().float().cpu().numpy()
        )
        self.device = torch.cuda.get_device_name()

    def hidden(self, prompts: list[str]) -> np.ndarray:
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        with self.torch.inference_mode():
            out = self.net.model(**batch, use_cache=False)
            return out.last_hidden_state[:, -1].float().cpu().numpy()

    def select(self, prompt: str, letters: str) -> int:
        # Constrained decoding of a single instruction from the edit language.
        chat = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(chat, str):
            raise TypeError("Expected a rendered chat string")
        ids = [single_token(self.tokenizer, letter) for letter in letters]
        h = self.hidden([chat])[0]
        w = self.net.get_output_embeddings().weight[ids].detach().float().cpu().numpy()
        return int((w @ h).argmax())

    def verify_patch(self, position: Position, delta: np.ndarray) -> None:
        # Install the output-only edit on a separate projection. Never mutate tied inputs.
        prompts = position.prompts()
        h = self.hidden(prompts)
        projection = self.torch.nn.Linear(len(delta), 2, bias=False, device="cuda")
        with self.torch.inference_mode():
            projection.weight.copy_(self.torch.from_numpy(patch(self.rows, delta)))
            logits = projection(self.torch.from_numpy(h).cuda()).cpu().numpy()
        np.testing.assert_allclose(
            logits[:, 0] - logits[:, 1], h @ (self.rows[0] - self.rows[1] + delta), atol=1e-3
        )


def patch(rows: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return rows + np.stack([delta, -delta]) / 2


def encode(
    model: FrozenModel, splits: dict[str, list[Position]], directory: Path, batch: int
) -> None:
    if not 1 <= batch <= 256:
        raise ValueError("Batch size must be in [1, 256]")
    for split, positions in [*splits.items(), ("blind", splits["test"])]:
        prompts = [s for p in positions for s in p.prompts()]
        if split == "blind":
            prompts = [s.split("\n", 1)[1] for s in prompts]
        chunks = []
        for i in range(0, len(prompts), batch):
            chunks.append(model.hidden(prompts[i : i + batch]))
        features = np.concatenate(chunks)
        np.save(directory / f"{split}.npy", features, allow_pickle=False)
        logging.getLogger(__name__).info(
            "%s: %d positions, %d moves", split, len(positions), len(features)
        )
    np.save(directory / "rows.npy", model.rows, allow_pickle=False)


def move(fen: str, folder: Path, seed: int) -> str:
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("Expected a legal nonterminal position")
    legal = tuple(sorted(m.uci() for m in board.legal_moves))
    with np.load(folder / "patches.npz", allow_pickle=False) as patches:
        rows = patches["recursive"][seed]
    model = FrozenModel()
    if rows.shape != model.rows.shape or not np.isfinite(rows).all():
        raise ValueError("Invalid checkpoint")
    prompts = Position(board.fen(), legal, ()).prompts()
    h = np.concatenate([model.hidden(prompts[i : i + 64]) for i in range(0, len(prompts), 64)])
    return legal[int((h @ (rows[0] - rows[1])).argmax())]


def validate_manifest(data: Path, directory: Path) -> None:
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if manifest["sha256"] != fingerprint(data) or manifest["revision"] != REVISION:
        raise ValueError("Dataset or model mismatch")


def fingerprint(data: Path) -> str:
    return hashlib.sha256(data.read_bytes()).hexdigest()


def metadata(model: FrozenModel, data: Path, batch: int) -> str:
    return (
        json.dumps(
            {
                "model": MODEL,
                "revision": REVISION,
                "sha256": fingerprint(data),
                "device": model.device,
                "batch": batch,
                "tokens": model.tokens,
                "torch": str(model.torch.__version__),
                "cuda": model.torch.version.cuda,
                "peak_mib": round(model.torch.cuda.max_memory_allocated() / 2**20),
            },
            indent=2,
        )
        + "\n"
    )
