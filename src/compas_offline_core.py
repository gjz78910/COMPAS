"""Core helpers for COMPAS offline search runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.data import CodeProblem


DIFFICULTY_ORDER = ["Easy", "Medium", "Hard"]
DIFFICULTY_WEIGHTS = {"Easy": 1, "Medium": 2, "Hard": 3}


@dataclass
class GroupSpec:
    """One search group for a fidelity phase."""

    group_id: str
    difficulty: str
    problems: list[CodeProblem]


def normalize_difficulty(value: Optional[str]) -> str:
    if value in DIFFICULTY_WEIGHTS:
        return value
    return "Medium"


def group_weight(group: GroupSpec) -> int:
    return DIFFICULTY_WEIGHTS[normalize_difficulty(group.difficulty)]


# Appendix E.2. Divide the remaining search tokens in proportion to the group weights.
def allocate_weighted_tokens(total_tokens: int, groups: list[GroupSpec]) -> dict[str, int]:
    if total_tokens <= 0 or not groups:
        return {g.group_id: 0 for g in groups}

    weight_sum = sum(group_weight(g) for g in groups)
    if weight_sum <= 0:
        even = total_tokens // len(groups)
        out = {g.group_id: even for g in groups}
        remainder = total_tokens - even * len(groups)
        for g in groups[:remainder]:
            out[g.group_id] += 1
        return out

    raw = {g.group_id: (total_tokens * group_weight(g) / weight_sum) for g in groups}
    out = {gid: int(v) for gid, v in raw.items()}
    assigned = sum(out.values())
    remainder = total_tokens - assigned

    if remainder > 0:
        order = sorted(
            groups,
            key=lambda g: (raw[g.group_id] - out[g.group_id], group_weight(g)),
            reverse=True,
        )
        for g in order[:remainder]:
            out[g.group_id] += 1

    return out


# Difficulty-Aware Search. Form the probe groups before comparing models on shared tasks.
def build_model_probe_groups(problems: list[CodeProblem]) -> list[GroupSpec]:
    by_difficulty: dict[str, list[CodeProblem]] = {d: [] for d in DIFFICULTY_ORDER}
    for problem in problems:
        by_difficulty[normalize_difficulty(problem.difficulty)].append(problem)

    out = [
        GroupSpec(
            group_id=f"difficulty_{difficulty}",
            difficulty=difficulty,
            problems=by_difficulty[difficulty],
        )
        for difficulty in DIFFICULTY_ORDER
    ]
    return out
