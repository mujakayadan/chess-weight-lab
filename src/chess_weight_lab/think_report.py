"""Replay frozen readouts and verify every defense in each successful proof."""

import argparse
import json
import math
from pathlib import Path

import chess
import chess.pgn

from .mate_control import descriptors
from .mate_data import ROOT as MATES
from .mate_data import Puzzle, expand, variation
from .mate_report import branches, check_data, conversion
from .model import MODEL, REVISION, fingerprint
from .think_data import PASSES, ROOT, deeper, roots_text, vocabulary
from .think_search import BUDGETS, ORDERS, Ranking, prove


def ranking(folder: Path) -> Ranking:
    scores = json.loads((folder / "ranking.json").read_text(encoding="utf-8"))["scores"]
    if not all(math.isfinite(s) for s in scores):
        raise ValueError("Invalid ordering score")
    return dict(zip(vocabulary(), scores, strict=True))


def proof(p: Puzzle, policy: dict[Puzzle, str], number: int, label: str) -> str:
    game = chess.pgn.Game()
    game.setup(p.board())
    game.headers.update(
        Event="Chess Weight Lab 09",
        Round=str(number),
        White=label,
        Black="All replies",
        Result="1-0",
        Depth=str(p.remaining),
    )
    if not variation(p, game, policy):
        raise ValueError("Invalid search proof")
    return str(game)


def search(roots: list[Puzzle], scores: Ranking) -> tuple[dict, str]:
    costs = {order: [] for order in ORDERS}
    games = []
    for i, p in enumerate(roots, 1):
        for order in ORDERS:
            cost, moves = prove(p, order, scores, max(BUDGETS))
            costs[order].append(cost)
            if cost is not None:
                games.append(proof(p, moves, i, f"{order} search in {cost} nodes"))
    return costs, "\n\n".join(games) + "\n"


def study() -> tuple[list[Puzzle], list[Puzzle]]:
    old = check_data()
    fresh = deeper()
    if roots_text(fresh) != (ROOT / "roots.json").read_text(encoding="utf-8"):
        raise ValueError("Puzzle manifest mismatch")
    nodes = expand(old)
    return [p for p in old if p.remaining == 3] + fresh, nodes + sorted(
        set(expand(fresh)) - set(nodes)
    )


def recurrent(folder: Path, roots: list[Puzzle], nodes: list[Puzzle], scores: Ranking) -> dict:
    trace = json.loads((folder / "decisions.json").read_text(encoding="utf-8"))
    previous = MATES / "probes.json"
    probes = json.loads(previous.read_text(encoding="utf-8"))
    if (
        trace["model"] != MODEL
        or trace["revision"] != REVISION
        or trace["probes"] != fingerprint(previous)
        or trace["passes"] != list(PASSES)
        or trace["roots"] != fingerprint(ROOT / "roots.json")
    ):
        raise ValueError("Wrong inference inputs")
    shallow = [p for p in check_data() if p.remaining < 3]
    tree = branches(roots + shallow)
    options = {p: p.options() for p in nodes}
    primary = []
    for p, moves in options.items():
        values = [scores[row] for row in descriptors(p, moves)]
        primary.append(values.index(max(values)))
    result = {}
    for view in ("facts", "squares"):
        saved = trace["views"][view]
        probe = probes["views"][view]
        rows = saved["answers"]
        old = probe["answers"]
        if (
            saved["sha256"] != probe["sha256"]
            or rows[0][: len(old)] != old
            or (view == "facts" and rows[0] != primary)
        ):
            raise ValueError("One-pass replication failed")
        runs = []
        for row in rows:
            policy = {}
            for p, j in zip(nodes, row, strict=True):
                if type(j) is not int or not 0 <= j < len(options[p]):
                    raise ValueError("Invalid move index")
                policy[p] = options[p][j]
            solved = conversion(tree, policy)
            runs.append(
                {
                    "retained": [
                        sum(solved[p] for p in shallow if p.remaining == d) for d in (1, 2)
                    ],
                    "key": [policy[p] in tree[p] for p in roots],
                    "mate": [solved[p] for p in roots],
                    "move": [policy[p] for p in roots],
                }
            )
        if len(runs) != len(PASSES):
            raise ValueError("Missing inference budget")
        result[view] = runs
    return result


def summarize(roots: list[Puzzle], runs: dict, costs: dict) -> dict:
    result: dict = {
        "shallow": {view: [row["retained"] for row in rows] for view, rows in runs.items()}
    }
    for depth in (3, 4, 5):
        idx = [i for i, p in enumerate(roots) if p.remaining == depth]
        data: dict = {"n": len(idx)}
        for view, rows in runs.items():
            first = rows[0]
            data[view] = [
                {
                    "key": sum(row["key"][i] for i in idx),
                    "mate": sum(row["mate"][i] for i in idx),
                    "changed": sum(row["move"][i] != first["move"][i] for i in idx),
                    "gained": sum(row["mate"][i] and not first["mate"][i] for i in idx),
                    "lost": sum(first["mate"][i] and not row["mate"][i] for i in idx),
                }
                for row in rows
            ]
        for order, counts in costs.items():
            data[order + "_search"] = [
                sum(counts[i] is not None and counts[i] <= cap for i in idx) for cap in BUDGETS
            ]
        result[str(depth)] = data
    return result


def report(folder: Path, write: bool = False) -> dict:
    roots, nodes = study()
    scores = ranking(folder)
    runs = recurrent(folder, roots, nodes, scores)
    costs, games = search(roots, scores)
    summary = summarize(roots, runs, costs)
    for name, text in (
        ("proofs.pgn", games),
        ("visits.json", json.dumps(costs) + "\n"),
        ("summary.json", json.dumps(summary, indent=2) + "\n"),
    ):
        path = folder / name
        if write:
            path.write_text(text, encoding="utf-8", newline="\n")
        elif text != path.read_text(encoding="utf-8"):
            raise ValueError(f"Replay mismatch in {name}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.write)))
