"""SWE-bench task loading as COMPAS CodeProblem objects."""

from __future__ import annotations

import random
from typing import Iterable

from src.data import CodeProblem


def _normalize_swebench_difficulty(value: object) -> str:
    """Map SWE-bench Verified repair-time labels to COMPAS difficulty buckets."""
    label = str(value or "").strip().lower()
    if label.startswith("<15"):
        return "Easy"
    if "15 min" in label or "1 hour" in label:
        return "Medium"
    if label:
        return "Hard"
    return "Medium"


def _row_to_problem(row: dict, split: str) -> CodeProblem:
    instance_id = row["instance_id"]
    prompt = row.get("problem_statement") or ""
    repo = row.get("repo") or ""
    base_commit = row.get("base_commit") or ""
    problem = CodeProblem(
        problem_id=instance_id,
        dataset="swebench",
        split=split,
        prompt=prompt,
        signature="",
        entry_point=instance_id,
        test_code="",
        difficulty=_normalize_swebench_difficulty(row.get("difficulty")),
        platform=repo,
        starter_code=None,
        # SWE-bench has no functional/stdin task type. Keep one internal bucket
        # so the existing COMPAS group code runs as difficulty-only routing.
        test_type="functional",
    )
    setattr(problem, "_swebench_row", dict(row))
    setattr(problem, "_swebench_repo", repo)
    setattr(problem, "_swebench_base_commit", base_commit)
    return problem


def _fill_verified_mini_difficulty(rows: list[dict], dataset_name: str, split: str) -> list[dict]:
    """Join SWE-bench Verified difficulty labels onto Verified-mini rows."""
    if not rows or all(row.get("difficulty") for row in rows):
        return rows
    if "verified-mini" not in dataset_name.lower():
        return rows

    from datasets import load_dataset

    verified_rows = load_dataset("princeton-nlp/SWE-bench_Verified", split=split)
    difficulty_by_id = {
        row.get("instance_id"): row.get("difficulty")
        for row in verified_rows
        if row.get("instance_id")
    }
    filled = []
    for row in rows:
        if not row.get("difficulty"):
            row = dict(row)
            row["difficulty"] = difficulty_by_id.get(row.get("instance_id"))
        filled.append(row)
    return filled


def load_swebench_tasks(
    dataset_name: str = "princeton-nlp/SWE-bench_Lite",
    split: str = "test",
    *,
    n_train: int = 10,
    n_test: int = 20,
    start_rank: int = 0,
    seed: int = 42,
    sample_mode: str = "easy",
    include_ids: Iterable[str] | None = None,
) -> tuple[list[CodeProblem], list[CodeProblem]]:
    """Load a deterministic train/test slice from SWE-bench.

    The default ordering is by shortest problem statement first.  That keeps
    early smoke runs cheap and reproducible, while still using real SWE-bench
    instances.
    """
    from datasets import load_dataset

    rows = [dict(row) for row in load_dataset(dataset_name, split=split)]
    rows = _fill_verified_mini_difficulty(rows, dataset_name, split)
    if include_ids:
        ordered_ids = [iid.strip() for iid in include_ids if iid and iid.strip()]
        wanted = set(ordered_ids)
        by_id = {row.get("instance_id"): row for row in rows if row.get("instance_id") in wanted}
        missing = [iid for iid in ordered_ids if iid not in by_id]
        if missing:
            raise ValueError(f"SWE-bench include_ids not found: {missing[:5]}")
        rows = [by_id[iid] for iid in ordered_ids]
    else:
        if sample_mode == "random":
            rows.sort(key=lambda row: row["instance_id"])
            random.Random(seed).shuffle(rows)
        elif sample_mode == "easy":
            rows.sort(key=lambda row: (len(row.get("problem_statement") or ""), row["instance_id"]))
        else:
            raise ValueError(f"Unknown SWE-bench sample mode: {sample_mode}")
        rows = rows[start_rank : start_rank + n_train + n_test]

    problems = [_row_to_problem(row, split) for row in rows]
    return problems[:n_train], problems[n_train : n_train + n_test]


def load_swebench_problem_pool(
    dataset_name: str = "princeton-nlp/SWE-bench_Lite",
    split: str = "test",
    *,
    n: int,
    start_rank: int = 0,
    seed: int = 42,
    sample_mode: str = "easy",
    exclude_ids: Iterable[str] | None = None,
) -> list[CodeProblem]:
    """Load a deterministic SWE-bench problem pool, excluding held-out ids."""
    from datasets import load_dataset

    excluded = {iid.strip() for iid in (exclude_ids or []) if iid and iid.strip()}
    rows = [dict(row) for row in load_dataset(dataset_name, split=split)]
    rows = _fill_verified_mini_difficulty(rows, dataset_name, split)
    rows = [row for row in rows if row.get("instance_id") not in excluded]
    if sample_mode == "random":
        rows.sort(key=lambda row: row["instance_id"])
        random.Random(seed).shuffle(rows)
    elif sample_mode == "easy":
        rows.sort(key=lambda row: (len(row.get("problem_statement") or ""), row["instance_id"]))
    else:
        raise ValueError(f"Unknown SWE-bench sample mode: {sample_mode}")
    rows = rows[start_rank : start_rank + n]
    return [_row_to_problem(row, split) for row in rows]
