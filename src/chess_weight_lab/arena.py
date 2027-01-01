"""Play both colors with the same two-pass legal move policy and no search."""

import argparse
import hashlib
import json
import logging
import string
from pathlib import Path

import chess
import numpy as np
import torch

from .associative import Editor
from .capture import SEEDS
from .games import assignments, record, starts
from .internal import Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint, single_token
from .recursive import Writer
from .repair_data import PRIOR, history
from .transfer import compact

LOG = logging.getLogger(__name__)
ALPHABET = string.ascii_uppercase + string.ascii_lowercase


class Player:
    def __init__(self, model: FrozenModel) -> None:
        self.model = model
        self.letters = [
            letter
            for letter in ALPHABET
            if len(model.tokenizer.encode(" " + letter, add_special_tokens=False)) == 1
        ]
        if len(self.letters) < 26 or self.letters[:2] != ["A", "B"]:
            raise ValueError("Missing output letters")
        ids = [single_token(model.tokenizer, " " + letter) for letter in self.letters]
        self.readout = model.net.get_output_embeddings().weight[ids].float().cpu().numpy()

    def rank(self, groups: list[tuple[str, list[str]]]) -> list[list[str]]:
        texts = []
        for position, moves in groups:
            for order in (moves, moves[::-1]):
                options = "\n".join(f"{self.letters[i]}: {m}" for i, m in enumerate(order))
                texts.append(
                    f"Chess position (FEN): {position}\nWhich legal move is best for the side to move?\n{options}\nAnswer:"
                )
        hidden = np.vstack([self.model.hidden(texts[i : i + 24]) for i in range(0, len(texts), 24)])
        scores = hidden @ self.readout.T
        if not np.isfinite(scores).all():
            raise ValueError("Invalid move score")
        result = []
        for i, (_, moves) in enumerate(groups):
            n = len(moves)
            combined = scores[2 * i, :n] + scores[2 * i + 1, :n][::-1]
            result.append([moves[j] for j in np.argsort(-combined, kind="stable")[:2]])
        return result

    def choose(self, boards: list[chess.Board]) -> list[str]:
        groups = []
        owners = []
        for i, board in enumerate(boards):
            position = board.fen()
            moves = sorted(
                (m.uci() for m in board.legal_moves),
                key=lambda m: hashlib.sha256((position + " " + m).encode()).digest(),
            )
            width = len(self.letters)
            for offset in range(0, len(moves), width):
                groups.append((position, moves[offset : offset + width]))
                owners.append(i)
        finalists: list[list[str]] = [[] for _ in boards]
        for i, picks in zip(owners, self.rank(groups), strict=True):
            finalists[i].extend(picks)
        if any(len(m) > 2 for m in finalists):
            idx = [i for i, m in enumerate(finalists) if len(m) > 2]
            reduced = self.rank([(boards[i].fen(), finalists[i]) for i in idx])
            for i, picks in zip(idx, reduced, strict=True):
                finalists[i] = picks
        return [
            p[0] for p in self.rank([(b.fen(), m) for b, m in zip(boards, finalists, strict=True)])
        ]


@torch.no_grad()
def play(parents: Path, folder: Path, prior: Path) -> None:
    records = history(prior)
    model = FrozenModel()
    player = Player(model)
    writer = Writer(model, Tail(model))
    editor = Editor(writer.tail)
    empty = editor.patch
    policies = {}
    for seed in SEEDS:
        trace = json.loads((folder / f"seed-{seed}.json").read_text(encoding="utf-8"))
        path = parents / f"continue-{seed}.npz"
        if (
            trace["model"] != MODEL
            or trace["revision"] != REVISION
            or trace["seed"] != seed
            or trace["parent"] != fingerprint(path)
            or trace["parent"] != records[seed]["sha256"]
        ):
            raise ValueError("Mismatched model")
        writer.parent(path)
        writer.install(np.array(records[seed]["arms"]["self"]["state"]))
        weights = [p.weight.clone() for p in writer.tail.projections]
        patch = compact(folder / f"check-{seed}.npz", trace["patches"]["check"], editor)
        policies[seed] = (weights, patch)
    games = [b.copy() for b in starts() for _ in range(2)]
    hook = editor.projection.register_forward_hook(editor.hook)
    try:
        ply = 0
        while True:
            groups = assignments(games)
            if not groups:
                break
            for seed, indices in groups.items():
                if seed is None:
                    writer.restore()
                    editor.patch = empty
                else:
                    weights, editor.patch = policies[seed]
                    for layer, w in zip(writer.tail.projections, weights, strict=True):
                        layer.weight.copy_(w)
                choices = player.choose([games[i] for i in indices])
                for i, m in zip(indices, choices, strict=True):
                    games[i].push_uci(m)
            ply += 1
            if ply % 10 == 0:
                LOG.info("Ply %d, %d games in progress", ply, sum(map(len, groups.values())))
                (folder / "progress.json").write_text(
                    json.dumps([[m.uci() for m in b.move_stack] for b in games]), encoding="utf-8"
                )
        pgn = "\n\n".join(record(b, i) for i, b in enumerate(games))
        (folder / "match.pgn").write_text(pgn + "\n", encoding="utf-8", newline="\n")
    finally:
        hook.remove()
        writer.restore()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--history", dest="prior", type=Path, default=PRIOR)
    play(**vars(parser.parse_args()))
