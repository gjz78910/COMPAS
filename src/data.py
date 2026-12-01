"""Dataset loading for LiveCodeBench, MBPP, and HumanEval."""

import base64
import json
import pickle
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class CodeProblem:
    """A single code generation problem."""
    problem_id: str
    dataset: str        # "livecodebench", "mbpp", or "humaneval"
    split: str          # version/split info
    prompt: str         # problem description
    signature: str      # function signature (def ...) — may be empty for stdin problems
    entry_point: str    # function name or question_id for stdin problems
    test_code: str      # unit tests (for evaluation only, never shown to model)
    few_shot_examples: Optional[list[dict]] = None
    difficulty: Optional[str] = None   # "Easy", "Medium", "Hard"
    platform: Optional[str] = None     # "leetcode", "atcoder", etc.
    starter_code: Optional[str] = None # starter code template (LeetCode)
    test_type: Optional[str] = None    # "stdin" or "functional"
    public_test_cases: Optional[list[dict]] = None  # parsed test cases
    private_test_cases: Optional[list[dict]] = None  # parsed private test cases (LCB)
    lcb_func_name: Optional[str] = None  # metadata.func_name from LCB
    contest_date: Optional[str] = None


# ---------------------------------------------------------------------------
# Version → JSONL file mapping (mirrors the official loading script)
# ---------------------------------------------------------------------------
_LCB_VERSION_FILES = {
    "release_v1": ["test.jsonl"],
    "release_v2": ["test.jsonl", "test2.jsonl"],
    "release_v3": ["test.jsonl", "test2.jsonl", "test3.jsonl"],
    "release_v4": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"],
    "release_v5": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"],
    "release_v6": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
    # Single-version selectors
    "v1": ["test.jsonl"],
    "v2": ["test2.jsonl"],
    "v3": ["test3.jsonl"],
    "v4": ["test4.jsonl"],
    "v5": ["test5.jsonl"],
    "v6": ["test6.jsonl"],
}

_DIFFICULTY_MAP = {
    "easy": "Easy",
    "medium": "Medium",
    "hard": "Hard",
}


# ---------------------------------------------------------------------------
# MBPP / HumanEval (unchanged, still use datasets library)
# ---------------------------------------------------------------------------

def load_mbpp(split: str = "train", sanitized: bool = True) -> list[CodeProblem]:
    """Load MBPP problems from HuggingFace.

    Args:
        split: one of "train", "validation", "test", "prompt"
        sanitized: if True, use the sanitized subset (427 problems)
    """
    from datasets import load_dataset

    config = "sanitized" if sanitized else "full"
    ds = load_dataset("RLAIF/mbpp", config, split=split)

    problems = []
    for row in ds:
        code = row.get("code", "")
        sig = _extract_signature(code)

        problems.append(CodeProblem(
            problem_id=f"mbpp_{row['task_id']}",
            dataset="mbpp",
            split=split,
            prompt=row["prompt"],
            signature=sig,
            entry_point=_extract_entry_point(sig),
            test_code="\n".join(row.get("test_list", [])),
        ))
    return problems


def load_humaneval() -> list[CodeProblem]:
    """Load HumanEval problems from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")

    problems = []
    for row in ds:
        problems.append(CodeProblem(
            problem_id=row["task_id"],
            dataset="humaneval",
            split="test",
            prompt=row["prompt"],
            signature=_extract_signature(row["prompt"]),
            entry_point=row["entry_point"],
            test_code=row["test"],
        ))
    return problems


def load_mbpp_few_shot_examples(n: int = 3) -> list[dict]:
    """Load few-shot examples from the MBPP prompt split."""
    from datasets import load_dataset

    ds = load_dataset("RLAIF/mbpp", "sanitized", split="prompt")
    examples = []
    for row in list(ds)[:n]:
        examples.append({
            "prompt": row["prompt"],
            "code": row["code"],
        })
    return examples


# ---------------------------------------------------------------------------
# LiveCodeBench (loads JSONL directly via hf_hub_download)
# ---------------------------------------------------------------------------

def _load_lcb_jsonl_files(version: str) -> list[dict]:
    """Download and parse LiveCodeBench JSONL files for a given version."""
    from huggingface_hub import hf_hub_download

    if version not in _LCB_VERSION_FILES:
        raise ValueError(
            f"Unknown version '{version}'. "
            f"Available: {sorted(_LCB_VERSION_FILES.keys())}"
        )

    rows = []
    for filename in _LCB_VERSION_FILES[version]:
        path = hf_hub_download(
            "livecodebench/code_generation_lite",
            filename,
            repo_type="dataset",
        )
        with open(path) as f:
            for line in f:
                rows.append(json.loads(line))
    return rows


def _row_to_problem(row: dict, version: str) -> CodeProblem:
    """Convert a raw LCB JSON row to a CodeProblem."""
    prompt = row.get("question_content", "")
    starter = row.get("starter_code") or ""
    sig = _extract_signature(starter) if starter else ""
    metadata = _parse_lcb_metadata(row.get("metadata", ""))
    func_name = metadata.get("func_name") if isinstance(metadata, dict) else None
    entry = func_name or (_extract_entry_point(sig) if sig else row.get("question_id", ""))

    # Parse difficulty directly from the dataset field
    raw_diff = row.get("difficulty", "")
    difficulty = _DIFFICULTY_MAP.get(raw_diff.lower(), raw_diff.capitalize() or None)

    # Parse test cases
    public_tc = _parse_lcb_test_cases(row.get("public_test_cases", ""))
    private_tc = _parse_lcb_test_cases(row.get("private_test_cases", ""))

    # Determine test type from test cases
    test_type = None
    if public_tc:
        test_type = public_tc[0].get("testtype", "stdin")

    return CodeProblem(
        problem_id=f"lcb_{row['question_id']}",
        dataset="livecodebench",
        split=version,
        prompt=prompt,
        signature=sig,
        entry_point=entry,
        test_code="",  # LCB uses its own evaluation harness
        difficulty=difficulty,
        platform=row.get("platform"),
        starter_code=starter or None,
        test_type=test_type,
        public_test_cases=public_tc,
        private_test_cases=private_tc,
        lcb_func_name=func_name,
        contest_date=row.get("contest_date"),
    )


def load_livecodebench(version: str = "release_v6") -> list[CodeProblem]:
    """Load LiveCodeBench code generation problems.

    Downloads JSONL files directly from HuggingFace Hub (compatible with
    datasets>=4.0 which dropped custom loading script support).

    Args:
        version: release version tag. Options:
            - release_v1: ~400 problems (May 2023 - Mar 2024)
            - release_v2: ~511 problems (May 2023 - May 2024)
            - release_v3: ~612 problems (May 2023 - Jul 2024)
            - release_v4: ~713 problems (May 2023 - Sep 2024)
            - release_v5: ~880 problems (May 2023 - Jan 2025)
            - release_v6: ~1055 problems (May 2023 - Apr 2025) [default]
            - v1..v6: single-version only (e.g. v6 = only Feb-Apr 2025)
    """
    rows = _load_lcb_jsonl_files(version)
    return [_row_to_problem(row, version) for row in rows]


def _filter_functional(problems: list[CodeProblem]) -> list[CodeProblem]:
    """Filter to functional-only problems (LeetCode-style with starter_code)."""
    return [p for p in problems if p.starter_code and p.test_type == "functional"]


def _filter_stdin(problems: list[CodeProblem]) -> list[CodeProblem]:
    """Filter to stdin/stdout problems (Codeforces/AtCoder style, no starter_code)."""
    return [p for p in problems if not p.starter_code and p.test_type == "stdin"]


def load_livecodebench_all(version: str = "release_v6") -> list[CodeProblem]:
    """Load all LCB problems: both functional and stdin types.

    Use this for full LCB evaluation matching evalscope's problem set,
    which includes both LeetCode-style functional and Codeforces/AtCoder stdin problems.
    """
    return load_livecodebench(version)


def load_livecodebench_stdin(version: str = "release_v6") -> list[CodeProblem]:
    """Load only stdin/stdout problems (Codeforces/AtCoder style, no starter code)."""
    return _filter_stdin(load_livecodebench(version))


def load_livecodebench_functional(version: str = "release_v6") -> list[CodeProblem]:
    """Load only functional (LeetCode) problems with starter_code.

    Follows KODCODE (Findings of ACL 2025) methodology: "select all 381
    questions that provide starter code and functional test cases."

    Args:
        version: LCB version tag (default: release_v6)

    Returns:
        List of functional-only CodeProblems.
    """
    return _filter_functional(load_livecodebench(version))


def load_livecodebench_splits(
    problem_type: str = "functional",
) -> tuple[list[CodeProblem], list[CodeProblem]]:
    """Load LiveCodeBench with train/test split for COMPAS experiments.

    Args:
        problem_type: Which problem types to include:
            - "functional": LeetCode-style problems with starter_code (default, original COMPAS setup)
            - "stdin": Codeforces/AtCoder-style stdin/stdout problems
            - "all": Both functional and stdin problems

    Returns:
        train: v5 problems (up to Jan 2025) for offline search
        test: v6-only problems (Feb-Apr 2025) for evaluation
    """
    v5 = load_livecodebench("release_v5")
    v6_only = load_livecodebench("v6")
    if problem_type == "functional":
        v5 = _filter_functional(v5)
        v6_only = _filter_functional(v6_only)
    elif problem_type == "stdin":
        v5 = _filter_stdin(v5)
        v6_only = _filter_stdin(v6_only)
    # "all": no filtering
    return v5, v6_only


# ---------------------------------------------------------------------------
# Demo / utility
# ---------------------------------------------------------------------------

def load_demo_problems(n: int = 20, dataset: str = "livecodebench") -> list[CodeProblem]:
    """Load a small subset of problems for testing/demo."""
    if dataset == "livecodebench":
        # Use v6-only (smallest, fastest download)
        all_problems = load_livecodebench("v6")
    else:
        all_problems = load_mbpp(split="train", sanitized=True)
    return all_problems[:n]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_signature(code: str) -> str:
    """Extract the first function signature from code."""
    for line in code.split("\n"):
        stripped = line.strip()
        if stripped.startswith("def "):
            return stripped
    return ""


def _extract_entry_point(signature: str) -> str:
    """Extract function name from a signature like 'def foo(x, y):'."""
    if not signature.startswith("def "):
        return ""
    name = signature[4:].split("(")[0].strip()
    return name


def _parse_lcb_metadata(raw: str) -> dict:
    """Parse metadata JSON from LCB rows."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse_lcb_test_cases(raw: str) -> list[dict]:
    """Parse LCB test cases.

    Handles both plain JSON and compressed private test format used by
    code_generation_lite.
    """
    if not raw:
        return []

    decoded = None
    try:
        decoded = json.loads(raw)
    except Exception:
        try:
            decoded = json.loads(
                pickle.loads(
                    zlib.decompress(base64.b64decode(raw.encode("utf-8")))
                )
            )
        except Exception:
            return []

    if not isinstance(decoded, list):
        return []
    return [item for item in decoded if isinstance(item, dict)]
