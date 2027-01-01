"""Exploratory task routing. Each new expert starts at the same frozen parent."""

import argparse
import json
from pathlib import Path

import chess
import numpy as np
import torch

from .associative import Editor, Patch
from .capture import SEEDS, targets
from .consolidate import save
from .internal import Tail
from .model import MODEL, REVISION, FrozenModel, fingerprint
from .pairs import Pair
from .program import bits
from .recursive import Writer
from .repair_data import PRIOR, history, seen_boards, study
from .repair_report import read
from .skill_data import DATA, DEFENSE, load
from .skills import hit, proposal
from .transfer import compact


def route(p: Pair) -> str:
    if p.split.endswith("_check"):
        return "check"
    board = chess.Board(p.boards[0])
    return "parent" if board.pieces(chess.ROOK, not board.turn) else "defense"


@torch.no_grad()
def run(parents: Path, students: Path, folder: Path, prior: Path, repairs: Path) -> None:
    records = history(prior)
    sets = load()
    old = study()
    logs = {r["seed"]: r["arms"]["memory"] for r in read(repairs)}
    model = FrozenModel()
    tail = Tail(model)
    writer = Writer(model, tail)
    fitted = []
    for seed in SEEDS:
        trace = json.loads((folder / f"seed-{seed}.json").read_text(encoding="utf-8"))
        path = parents / f"continue-{seed}.npz"
        if (
            trace["seed"] != seed
            or trace["model"] != MODEL
            or trace["revision"] != REVISION
            or trace["data"] != fingerprint(DATA)
            or trace["parent"] != fingerprint(path)
            or trace["parent"] != records[seed]["sha256"]
        ):
            raise ValueError("Wrong source")
        writer.parent(path)
        writer.install(np.array(records[seed]["arms"]["self"]["state"]))
        editor = Editor(tail)
        start = compact(students / f"imitate-{seed}.npz", trace["initial"], editor)
        hook = editor.projection.register_forward_hook(editor.hook)
        digests = {"parent": trace["initial"]}
        try:
            for name, tasks in (("defense", DEFENSE), ("check", ("check",))):
                editor.patch = start
                pairs = [p for task in tasks for p in sets["fit_" + task]]
                delta = proposal(editor, tail.cache(pairs), targets(pairs), [], np.array([]))
                expert = Patch(start.keys + 2 * delta, start.values)
                digests[name] = save(folder / f"expert-{name}-{seed}.npz", expert)
            fitted.append((seed, digests))
        finally:
            hook.remove()
            writer.restore()
    for seed, digests in fitted:
        writer.parent(parents / f"continue-{seed}.npz")
        writer.install(np.array(records[seed]["arms"]["self"]["state"]))
        editor = Editor(tail)
        hook = editor.projection.register_forward_hook(editor.hook)
        results = {}
        try:
            memory = seen_boards(old, records[seed], logs[seed])
            for split, pairs in {**sets, "memory": memory}.items():
                routes = {route(p) for p in pairs}
                (name,) = routes
                if name == "parent":
                    editor.patch = compact(students / f"imitate-{seed}.npz", digests[name], editor)
                else:
                    editor.patch = compact(
                        folder / f"expert-{name}-{seed}.npz", digests[name], editor
                    )
                results[split] = bits(hit(tail, tail.cache(pairs), pairs))
            (folder / f"experts-{seed}.json").write_text(
                json.dumps({"seed": seed, "patches": digests, "hits": results}) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        finally:
            hook.remove()
            writer.restore()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("students", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--history", dest="prior", type=Path, default=PRIOR)
    parser.add_argument("--repairs", type=Path, default=Path("repair"))
    run(**vars(parser.parse_args()))
