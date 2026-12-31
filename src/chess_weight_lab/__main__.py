"""Regenerate labels, run the CUDA pilot or reproduce its metrics without a GPU."""

import argparse
import json
from pathlib import Path

from .analysis import analyze
from .data import read_data
from .diagnostics import control_moves, deeper, diagnostics
from .experiment import SEEDS, evaluate, run_search
from .model import FrozenModel, encode, metadata, move, validate_manifest
from .positions import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="task", required=True)
    label = cmd.add_parser("label", help="Sample positions using a local Stockfish binary")
    label.add_argument("engine", type=Path)
    label.add_argument("output", type=Path)
    for name in ("run", "report", "check", "move"):
        sub = cmd.add_parser(name)
        if name != "move":
            sub.add_argument("--data", type=Path, default=Path("positions.json"))
        sub.add_argument(
            "--directory",
            type=Path,
            default=Path("results" if name in {"run", "move"} else "pilot"),
        )
        if name == "run":
            sub.add_argument("--batch", type=int, default=64)
        if name == "check":
            sub.add_argument(
                "--engine",
                type=Path,
                help="Rebuild the deeper labels and menu controls in a local run directory",
            )
        if name == "move":
            sub.add_argument("fen")
            sub.add_argument("--seed", type=int, choices=range(SEEDS), default=0)
    args = parser.parse_args()
    if args.task == "label":
        if args.output.exists():
            parser.error("Choose a new output file")
        generate(args.engine, args.output)
        return
    folder = args.directory
    if args.task == "move":
        print(move(args.fen, folder, args.seed))
        return
    if args.task == "check":
        validate_manifest(args.data, folder)
        splits = read_data(args.data)
        if args.engine:
            target = folder / "deep.json"
            controls = folder / "controls.json"
            if controls.exists() or target.exists():
                parser.error("Diagnostic output already exists")
            actions = control_moves(splits, folder)
            deeper(args.engine, splits["test"], target)
            controls.write_text(json.dumps(actions) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(diagnostics(splits["test"], folder), indent=2))
        return
    if args.task == "run":
        if folder.exists() and any(folder.iterdir()):
            parser.error("Choose a new or empty run directory")
        folder.mkdir(exist_ok=True, parents=True)
        splits = read_data(args.data)
        model = FrozenModel()
        encode(model, splits, folder, args.batch)
        (folder / "run.json").write_text(
            metadata(model, args.data, args.batch), encoding="utf-8", newline="\n"
        )
        run_search(args.data, splits, folder, model)
        decisions = evaluate(splits["test"], folder)
        (folder / "moves.json").write_text(
            json.dumps(decisions) + "\n", encoding="utf-8", newline="\n"
        )
    print(json.dumps(analyze(args.data, folder), indent=2))


if __name__ == "__main__":
    main()
