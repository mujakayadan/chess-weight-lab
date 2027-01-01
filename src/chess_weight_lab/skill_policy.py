"""A candidate must clear every prior floor before its new skill counts."""

from .program import decode
from .skill_data import CHECK, DEFENSE, GATES, OLD


def solved(entry: dict) -> dict[str, int]:
    return {k: int(decode(entry["gate"][k], 64).all(axis=1).sum()) for k in GATES}


def forgot(baseline: dict, candidate: dict) -> bool:
    return any(
        a == "1" and b != "1" for a, b in zip(baseline["memory"], candidate["memory"], strict=True)
    )


def choose(baseline: dict, candidates: list[dict], which: str) -> int:
    earlier = OLD if which == "defense" else (*OLD, *DEFENSE)
    current = DEFENSE if which == "defense" else CHECK
    prior = solved(baseline)
    best = sum(prior[k] for k in current)
    choice = 0
    for i, row in enumerate(candidates, 1):
        if forgot(baseline, row):
            continue
        scores = solved(row)
        if any(scores[k] < prior[k] for k in (*earlier, *current)):
            continue
        value = sum(scores[k] for k in current)
        if value > best:
            best, choice = value, i
    return choice
