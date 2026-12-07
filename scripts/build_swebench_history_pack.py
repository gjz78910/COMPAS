#!/usr/bin/env python3
"""Build a setup-specific COMPAS-Agent history pack from old run artifacts.

The pack is read-only acceleration data.  It is filtered again at runtime by
setup key and by the active training task ids, so it should not change the
experiment definition or leak held-out test results into search.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path
from typing import Iterable


DIFFICULTIES = ("Easy", "Medium", "Hard")
SKIP_DIRS = {
    ".git",
    "__pycache__",
    "_tmp",
    "cache",
    "conda_envs",
    "node_modules",
    "sif",
}


def _read_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _trace(row: dict) -> dict:
    trace = row.get("trace") if isinstance(row.get("trace"), dict) else {}
    merged = dict(row)
    merged.update(trace)
    return merged


def _problem_id(row: dict) -> str:
    return str(row.get("problem_id") or row.get("instance_id") or "").strip()


def _pass_ratio(row: dict) -> float:
    for key in ("test_pass_ratio", "pass_at_1", "resolved"):
        if key not in row:
            continue
        value = row.get(key)
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        try:
            return float(value or 0.0)
        except (TypeError, ValueError):
            pass
    return 0.0


def _failure_bucket(row: dict) -> str:
    if _pass_ratio(row) >= 0.999:
        return "passed"
    text = " ".join(
        str(row.get(key) or "")
        for key in ("failure_bucket", "fail_kind", "error_msg", "fail_code", "failure_type")
    ).lower()
    if any(marker in text for marker in ("infra", "api", "rate limit", "quota")):
        return "infra"
    if "timeout" in text:
        return "timeout"
    if str(row.get("generated_code") or "").strip() or bool(row.get("has_patch")):
        return "bad_patch"
    return "no_patch"


def _candidate_from_config(config_id: str, default_candidate: dict) -> dict:
    if not config_id:
        return dict(default_candidate)
    candidate = dict(default_candidate)
    parts = str(config_id).split("__")
    for part in parts:
        if part.startswith("t"):
            try:
                candidate["temperature"] = float(part[1:])
            except ValueError:
                pass
        elif part.startswith("p"):
            try:
                candidate["top_p"] = float(part[1:])
            except ValueError:
                pass
        elif part.startswith("f"):
            try:
                candidate["frequency_penalty"] = float(part[1:])
            except ValueError:
                pass
    return candidate


def _normalize_result_row(
    row: dict,
    *,
    setup_key: str,
    group_id: str,
    source_path: Path,
    source_kind: str,
    candidate: dict,
) -> dict | None:
    merged = _trace(row)
    pid = _problem_id(merged)
    if not pid:
        return None
    return {
        "setup_key": setup_key,
        "group_id": group_id,
        "source_path": str(source_path),
        "source_kind": source_kind,
        "problem_id": pid,
        "candidate": dict(candidate),
        "instruction": candidate.get("instruction", ""),
        "temperature": candidate.get("temperature"),
        "top_p": candidate.get("top_p"),
        "frequency_penalty": candidate.get("frequency_penalty"),
        "pass_at_1": _pass_ratio(merged),
        "test_pass_ratio": _pass_ratio(merged),
        "failure_bucket": _failure_bucket(merged),
        "error_msg": str(merged.get("error_msg") or merged.get("failure_type") or "")[:500],
        "generated_code": str(merged.get("generated_code") or merged.get("model_patch") or "")[:12000],
        "failing_tests": list(merged.get("failing_tests") or [])[:20],
        "passing_tests": list(merged.get("passing_tests") or [])[:20],
        "failed_cases": list(merged.get("failed_cases") or [])[:20],
        "test_output_snippet": str(merged.get("test_output_snippet") or "")[:4000],
        "expected_snippet": str(merged.get("expected_snippet") or "")[:1000],
        "predicted_snippet": str(merged.get("predicted_snippet") or "")[:1000],
        "exception_type": str(merged.get("exception_type") or "")[:200],
        "exception_msg": str(merged.get("exception_msg") or "")[:1000],
        "tokens": merged.get("tokens"),
        "runtime_s": merged.get("runtime_s") or merged.get("wall_time_s"),
        "cost_source": merged.get("cost_source") or "history_pack",
    }


def _candidate_rows_from_problem_results(
    trace_row: dict,
    *,
    setup_key: str,
    group_id: str,
    source_path: Path,
    phase: str,
    side: str,
    candidate: dict,
) -> list[dict]:
    rows: list[dict] = []
    for result in trace_row.get(f"{phase}_problem_results") or []:
        if not isinstance(result, dict):
            continue
        side_row = result.get(side)
        if not isinstance(side_row, dict):
            continue
        merged = dict(side_row)
        merged["problem_id"] = result.get("problem_id") or side_row.get("problem_id")
        row = _normalize_result_row(
            merged,
            setup_key=setup_key,
            group_id=group_id,
            source_path=source_path,
            source_kind=f"phase2_{phase}_{side}",
            candidate=candidate,
        )
        if row:
            rows.append(row)
    return rows


def _accepted_candidate_row(
    trace_row: dict,
    *,
    setup_key: str,
    group_id: str,
    source_path: Path,
) -> dict | None:
    """Persist an accepted external-search candidate without test-task data."""
    if not bool(trace_row.get("accepted")):
        return None
    candidate = trace_row.get("proposed_candidate")
    if not isinstance(candidate, dict) or not str(candidate.get("instruction") or "").strip():
        return None
    return {
        "setup_key": setup_key,
        "group_id": group_id,
        "source_path": str(source_path),
        "source_kind": "phase2_accepted_candidate",
        "accepted_candidate": True,
        "candidate": dict(candidate),
        "instruction": candidate.get("instruction", ""),
        "temperature": candidate.get("temperature"),
        "top_p": candidate.get("top_p"),
        "frequency_penalty": candidate.get("frequency_penalty"),
        # This is an aggregate acceptance marker, not a task outcome.  Keeping
        # problem_id empty prevents it from being mistaken for test evidence.
        "pass_at_1": 1.0,
        "test_pass_ratio": 1.0,
        "acceptance_stage": str(trace_row.get("stage") or "decision_after_eval"),
        "mini_parent_ratio": trace_row.get("mini_parent_ratio"),
        "mini_new_ratio": trace_row.get("mini_new_ratio"),
        "mini_reason": trace_row.get("mini_reason"),
        "gate_parent_ratio": trace_row.get("gate_parent_ratio"),
        "gate_new_ratio": trace_row.get("gate_new_ratio"),
        "gate_reason": trace_row.get("gate_reason"),
        "gate_selection": trace_row.get("gate_selection"),
    }


def _group_id_from_path(path: Path, fallback: str) -> str:
    for part in path.parts:
        if part.startswith("difficulty_") and "__type_" in part:
            return part
    lower = path.name.lower()
    for difficulty in DIFFICULTIES:
        if difficulty.lower() in lower:
            return f"difficulty_{difficulty}__type_all"
    for part in path.parts:
        if part.lower() in {"easy", "medium", "hard"}:
            return f"difficulty_{part.title()}__type_all"
    return fallback


def _find_result_files(root: Path) -> list[Path]:
    patterns = (
        "*progress*.jsonl",
        "phase2_joint_rounds*.jsonl",
        "phase2_checkpoints.jsonl",
    )
    paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        current = Path(dirpath)
        for filename in filenames:
            if any(fnmatch.fnmatch(filename, pattern) for pattern in patterns):
                paths.append(current / filename)
    return paths


def build_pack(args: argparse.Namespace) -> dict:
    default_candidate = {
        "instruction": args.default_instruction,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "frequency_penalty": args.frequency_penalty,
    }
    by_group: dict[str, list[dict]] = {}
    for root_raw in args.result_root:
        root = Path(root_raw).expanduser()
        if root.is_file():
            paths = [root]
        else:
            paths = _find_result_files(root)
        for path in sorted(set(paths)):
            group_id = _group_id_from_path(path, args.group_id)
            by_group.setdefault(group_id, [])
            if "phase2_" in path.name or path.name == "phase2_checkpoints.jsonl":
                for trace_row in _read_jsonl(path):
                    if not isinstance(trace_row, dict):
                        continue
                    parent_candidate = trace_row.get("parent_candidate")
                    if not isinstance(parent_candidate, dict):
                        parent_candidate = dict(default_candidate)
                    proposed_candidate = trace_row.get("proposed_candidate")
                    if not isinstance(proposed_candidate, dict):
                        proposed_candidate = trace_row.get("candidate")
                    if not isinstance(proposed_candidate, dict):
                        proposed_candidate = dict(default_candidate)
                    accepted_row = _accepted_candidate_row(
                        trace_row,
                        setup_key=args.setup_key,
                        group_id=group_id,
                        source_path=path,
                    )
                    if accepted_row:
                        by_group[group_id].append(accepted_row)
                    by_group[group_id].extend(
                        _candidate_rows_from_problem_results(
                            trace_row,
                            setup_key=args.setup_key,
                            group_id=group_id,
                            source_path=path,
                            phase="mini",
                            side="parent",
                            candidate=parent_candidate,
                        )
                    )
                    by_group[group_id].extend(
                        _candidate_rows_from_problem_results(
                            trace_row,
                            setup_key=args.setup_key,
                            group_id=group_id,
                            source_path=path,
                            phase="mini",
                            side="candidate",
                            candidate=proposed_candidate,
                        )
                    )
                    by_group[group_id].extend(
                        _candidate_rows_from_problem_results(
                            trace_row,
                            setup_key=args.setup_key,
                            group_id=group_id,
                            source_path=path,
                            phase="gate",
                            side="parent",
                            candidate=parent_candidate,
                        )
                    )
                    by_group[group_id].extend(
                        _candidate_rows_from_problem_results(
                            trace_row,
                            setup_key=args.setup_key,
                            group_id=group_id,
                            source_path=path,
                            phase="gate",
                            side="candidate",
                            candidate=proposed_candidate,
                        )
                    )
                continue

            for row in _read_jsonl(path):
                cfg = str(row.get("config_id") or "")
                candidate = _candidate_from_config(cfg, default_candidate)
                normalized = _normalize_result_row(
                    row,
                    setup_key=args.setup_key,
                    group_id=group_id,
                    source_path=path,
                    source_kind=path.name,
                    candidate=candidate,
                )
                if normalized:
                    by_group[group_id].append(normalized)

    deduped: dict[str, list[dict]] = {}
    for group_id, rows in by_group.items():
        seen: set[tuple[str, str, str]] = set()
        kept: list[dict] = []
        for row in rows:
            candidate_sig = json.dumps(row.get("candidate") or {}, sort_keys=True)
            key = (str(row.get("setup_key")), str(row.get("problem_id")), candidate_sig)
            if key in seen:
                continue
            seen.add(key)
            kept.append(row)
        deduped[group_id] = kept

    return {
        "schema_version": 1,
        "setup_key": args.setup_key,
        "created_by": os.path.basename(__file__),
        "by_group": deduped,
        "counts": {group: len(rows) for group, rows in deduped.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a COMPAS SWE-bench history pack.")
    parser.add_argument("--result-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--setup-key", required=True)
    parser.add_argument("--group-id", default="difficulty_Easy__type_all")
    parser.add_argument("--default-instruction", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    args = parser.parse_args()

    pack = build_pack(args)
    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {out} rows={sum(pack['counts'].values())} groups={pack['counts']}")


if __name__ == "__main__":
    main()
