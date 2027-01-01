"""Audit admission and paired transfer without loading the model weights."""

import argparse
import json
from pathlib import Path

import chess
import numpy as np

from .capture import SEEDS
from .games import audit_games
from .model import MODEL, REVISION, fingerprint
from .paired_report import difference
from .pairs import Pair
from .program import decode
from .rule_data import ROOT as STUDENTS
from .skill_data import CHECK_PIECES, DATA, OLD, ROOT, SIZES, TESTS, load
from .skill_policy import choose, forgot, solved

ARMS = ("original", "parent", "defense", "check", "free", "experts")
TASKS = ("memory", "fit_bishop", "fit_knight", "fit_check", *TESTS)


def selected(stage: dict) -> dict:
    return [stage["baseline"], *stage["candidates"]][stage["choice"]]


def audit(trace: dict, student: dict, seed: int) -> None:
    tests = trace["tests"]
    if (
        trace["model"] != MODEL
        or trace["revision"] != REVISION
        or trace["seed"] != seed
        or trace["data"] != fingerprint(DATA)
        or trace["parent"] != student["parent"]
        or trace["initial"] != student["arms"]["imitate"]["sha256"]
        or tests["memory"]["parent"] != student["replay"]["imitate"]
        or set(tests) != set(TASKS)
        or any(set(v) != set(ARMS[:-1]) for v in tests.values())
    ):
        raise ValueError("Source mismatch")
    for name, source in (("defense", "parent"), ("check", "defense")):
        stage = trace["stages"][name]
        baseline, rows = stage["baseline"], stage["candidates"]
        if [r["strength"] for r in rows] != [0.125, 0.25, 0.5, 1.0, 2.0] or choose(
            baseline, rows, name
        ) != stage["choice"]:
            raise ValueError("Invalid selection")
        if name == "check" and baseline["gate"] != selected(trace["stages"]["defense"])["gate"]:
            raise ValueError("Gate discontinuity")
        if not stage["choice"] and any(t[source] != t[name] for t in tests.values()):
            raise ValueError("Decisions changed without an edit")
        for item in [baseline, *rows]:
            solved(item)
            decode(item["memory"], 896 if name == "defense" else 1152)
            decode(item["train"], 256)
        for arm, row in ((source, baseline), (name, selected(stage))):
            memory = tests["memory"][arm]
            defense = tests["fit_bishop"][arm] + tests["fit_knight"][arm]
            if name == "defense":
                train = defense
            else:
                memory += defense
                train = tests["fit_check"][arm]
            if memory != row["memory"] or train != row["train"]:
                raise ValueError("Replay mismatch")


def queen_rays(pair: Pair) -> int:
    """Count the boards where the unsafe move permits a rook-like queen recapture."""
    straight = 0
    for fen, label in zip(pair.boards, pair.labels(), strict=True):
        board = chess.Board(fen)
        (queen,) = board.pieces(chess.QUEEN, not board.turn)
        target = chess.Move.from_uci(pair.moves[1 - label]).to_square
        straight += int(
            chess.square_rank(queen) == chess.square_rank(target)
            or chess.square_file(queen) == chess.square_file(target)
        )
    return straight


def stage_diagnostics(stage: dict) -> dict:
    baseline = stage["baseline"]
    rook = solved(baseline)["rook"]
    rows = stage["candidates"]
    return {
        "attempts": len(rows),
        "rook_declines": sum(solved(row)["rook"] < rook for row in rows),
        "replay_declines": sum(forgot(baseline, row) for row in rows),
    }


def outcomes(directory: Path, students: Path) -> tuple[list[dict], dict]:
    traces = []
    runs = []
    for seed in SEEDS:
        trace = json.loads((directory / f"seed-{seed}.json").read_text(encoding="utf-8"))
        student = json.loads((students / f"seed-{seed}.json").read_text(encoding="utf-8"))
        audit(trace, student, seed)
        expert = json.loads((directory / f"experts-{seed}.json").read_text(encoding="utf-8"))
        if expert["seed"] != seed or expert["patches"]["parent"] != trace["initial"]:
            raise ValueError("Expert mismatch")
        tests = trace["tests"]
        for name, answers in tests.items():
            key = name if name == "memory" or name.startswith("fit_") else "test_" + name
            answers["experts"] = expert["hits"][key]
            if name in (*OLD, "memory") and answers["experts"] != answers["parent"]:
                raise ValueError("Routed retention mismatch")
        traces.append(tests)
        runs.append(
            {
                "seed": seed,
                "choices": {k: v["choice"] for k, v in trace["stages"].items()},
                "diagnostics": {k: stage_diagnostics(v) for k, v in trace["stages"].items()},
            }
        )
    result = {}
    rays = np.array([queen_rays(p) for p in load()["test_queen"]])
    for arm in ARMS:
        row = {}
        for name in TASKS:
            key = name if name.startswith("fit_") else "test_" + name
            n = 896 if name == "memory" else SIZES[key]
            row[name] = np.stack([decode(t[name][arm], n) for t in traces])
        for i, piece in enumerate(CHECK_PIECES):
            row["check_by_" + chess.piece_name(piece)] = row["check"][:, i :: len(CHECK_PIECES)]
        for i, axis in enumerate(("diagonal", "mixed", "straight")):
            row[f"queen_{axis}"] = row["queen"][:, rays == i]
        result[arm] = row
    return runs, result


def metrics(directory: Path, students: Path) -> dict:
    runs, result = outcomes(directory, students)
    summary = {}
    for arm, row in result.items():
        metrics = {}
        for name, hit in row.items():
            parent = result["parent"][name]
            paired = hit.all(axis=2)
            old = parent.all(axis=2)
            metrics[name] = {
                "pair_count": paired.shape[1],
                "pairs": paired.sum(axis=1).tolist(),
                "pct": round(float(100 * paired.mean()), 2),
                "right": int(hit.sum()),
                "board_pct": round(float(hit.mean() * 100), 2),
                "switch_pct": round(float((hit[:, :, 0] == hit[:, :, 1]).mean() * 100), 2),
                "lost_answers": int((parent & ~hit).sum()),
                "lost_pairs": int((old & ~paired).sum()),
                "gained_pairs": int((~old & paired).sum()),
                "vs_parent": difference(hit, parent),
            }
        summary[arm] = metrics
    return {"runs": runs, "results": summary}


def report(directory: Path = ROOT, students: Path = STUDENTS) -> dict:
    return {**metrics(directory, students), "match": audit_games(directory / "match.pgn")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--students", type=Path, default=STUDENTS)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2))
