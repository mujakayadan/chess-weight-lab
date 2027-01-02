"""Audit sealed recurrence decisions, count paired changes and export complete fresh proofs."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import chess.pgn

from .mate_data import LESSONS, Puzzle, variation
from .mate_data import ROOT as MATES
from .mate_report import branches, conversion
from .model import MODEL, REVISION, fingerprint
from .recurrence_data import INTERVAL, MANIFEST, ROOT, RUNS, UPDATES, evaluation
from .think_data import PASSES
from .think_data import ROOT as THINKING


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def traces(folder: Path) -> tuple[dict, dict]:
    path = folder / "training.json"
    train = read(path)
    decisions = read(folder / "decisions.json")
    diagnostics = read(folder / "diagnostics.json")
    old = read(THINKING / "decisions.json")["views"]["facts"]["answers"][0]
    if (
        train["model"] != MODEL
        or train["revision"] != REVISION
        or train["lessons"] != fingerprint(LESSONS)
        or train["probe"] != read(MATES / "probes.json")["views"]["facts"]["sha256"]
        or decisions["roots"] != fingerprint(MANIFEST)
        or decisions["training"] != fingerprint(path)
        or decisions["passes"] != list(PASSES)
        or decisions["anchor"][: len(old)] != old
    ):
        raise ValueError("Input or baseline mismatch")
    if (
        set(train["runs"]) != set(RUNS)
        or set(decisions["answers"]) != set(RUNS)
        or set(diagnostics) != {n for n, (arm, _) in RUNS.items() if arm == "shared"}
    ):
        raise ValueError("Wrong run set")
    for name, run in train["runs"].items():
        history = run["validation"]
        if (
            len(history) != UPDATES // INTERVAL
            or any(len(s) != 64 or set(s) - set("01") for s in history)
            or len(bytes.fromhex(run["sha256"])) != 32
            or len(decisions["answers"][name]) != len(PASSES)
        ):
            raise ValueError("Invalid checkpoint record")
    if any(set(row) != {"fixed", "scaled"} for row in diagnostics.values()):
        raise ValueError("Invalid diagnostic")
    return decisions, diagnostics


@dataclass
class Result:
    choices: dict[Puzzle, str]
    keys: set[Puzzle]
    solved: set[Puzzle]


def replay(tree: dict, options: dict[Puzzle, list[str]], row: list[int]) -> Result:
    choices = {}
    seen = {}
    for (p, moves), i in zip(options.items(), row, strict=True):
        if type(i) is not int or not 0 <= i < len(moves):
            raise ValueError("Invalid legal move index")
        if seen.setdefault((p.piece, p.state), i) != i:
            raise ValueError("Move changed with the hidden deadline")
        choices[p] = moves[i]
    solved = conversion(tree, choices)
    return Result(
        choices, {p for p in tree if choices[p] in tree[p]}, {p for p, win in solved.items() if win}
    )


def compare(groups: dict[str, list[Puzzle]], current: Result, two: Result, anchor: Result) -> dict:
    data = {}
    for name, roots in groups.items():
        group = set(roots)
        wins = current.solved & group
        data[name] = {
            "solved": len(wins),
            "keys": len(current.keys & group),
            "depths": [
                sum(p.remaining == d for p in wins) for d in sorted({p.remaining for p in group})
            ],
            "gained": len(wins - two.solved),
            "lost": len((two.solved & group) - wins),
            "lost_anchor": len((anchor.solved & group) - wins),
            "changed": sum(current.choices[p] != two.choices[p] for p in group),
        }
    return data


def proof(p: Puzzle, i: int, result: Result, seed: int, steps: int) -> str:
    game = chess.pgn.Game()
    game.setup(p.board())
    game.headers.update(
        Event="Chess Weight Lab 10",
        Round=str(i),
        White=f"Shared {seed} at {steps} steps",
        Black="All replies",
        Result="1-0",
        Depth=str(p.remaining),
        Seed=str(seed),
        Steps=str(steps),
    )
    if not variation(p, game, result.choices):
        raise ValueError("Incomplete policy proof")
    return str(game)


def report(folder: Path, write: bool = False) -> dict:
    decisions, diagnostics = traces(folder)
    groups, nodes = evaluation()
    tree = branches([p for group in groups.values() for p in group])
    options = {p: p.options() for p in nodes}
    anchor = replay(tree, options, decisions["anchor"])
    summary = {"anchor": compare(groups, anchor, anchor, anchor)}
    games = []
    for name, (arm, seed) in RUNS.items():
        results = {
            t: replay(tree, options, row)
            for t, row in zip(PASSES, decisions["answers"][name], strict=True)
        }
        runs = {str(t): compare(groups, r, results[2], anchor) for t, r in results.items()}
        if arm == "shared":
            paired = {"gained": [], "lost": []}
            gains = results[8].solved - results[2].solved
            losses = results[2].solved - results[8].solved
            for i, p in enumerate(groups["fresh"], 1):
                if p in gains:
                    paired["gained"].append(i)
                if p in losses:
                    paired["lost"].append(i)
            runs["8"]["fresh"]["paired_ids"] = paired
            for t, result in results.items():
                for i, p in enumerate(groups["fresh"], 1):
                    if p in result.solved:
                        games.append(proof(p, i, result, seed, t))
            for mode, row in diagnostics[name].items():
                control = replay(tree, options, row)
                runs[mode] = compare(groups, control, results[2], anchor)
                runs[mode]["fresh"]["also_at_eight"] = len(
                    control.solved & results[8].solved & set(groups["fresh"])
                )
        summary[name] = runs
    for filename, content in (
        ("summary.json", json.dumps(summary, indent=2)),
        ("proofs.pgn", "\n\n".join(games)),
    ):
        path = folder / filename
        if write:
            path.write_text(content + "\n", encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != content + "\n":
            raise ValueError(f"Mismatch in {filename}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results = report(args.folder, args.write)
    for name in RUNS:
        print(name, {t: row["fresh"]["solved"] for t, row in results[name].items()})
