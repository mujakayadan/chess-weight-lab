"""Training settings and locked evaluation order for the shared reasoning block."""

from pathlib import Path

from .capture import SEEDS
from .mate_data import Puzzle, expand
from .mate_report import check_data
from .think_data import roots_text, sample_roots
from .think_report import study

ROOT = Path("recurrence")
MANIFEST = ROOT / "roots.json"
ARMS = {"shared": 2, "single": 1, "features": 2}
RUNS = {f"{arm}-{seed}": (arm, seed) for arm in ARMS for seed in SEEDS}
UPDATES = 64
INTERVAL = 4


def fresh(prior: list[Puzzle]) -> list[Puzzle]:
    return sample_roots(1001, (3, 4, 5), prior)


def evaluation() -> tuple[dict[str, list[Puzzle]], list[Puzzle]]:
    prior, nodes = study()
    new = fresh(prior)
    if roots_text(new) != MANIFEST.read_text(encoding="utf-8"):
        raise ValueError("Fresh root mismatch")
    shallow = [p for p in check_data() if p.remaining <= 2]
    return {"shallow": shallow, "prior": prior, "fresh": new}, nodes + sorted(
        set(expand(new)) - set(nodes)
    )


if __name__ == "__main__":
    MANIFEST.write_text(roots_text(fresh(study()[0])), encoding="utf-8", newline="\n")
