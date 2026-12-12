"""COMPAS for agent backends on SWE-bench.

This is the agent version of the single-LLM COMPAS workflow:

- DefaultReplay uses the default prompt/config on the test split.
- Full COMPAS calls ``run_compas_search`` and lets phase-2 search iteratively tune prompt and
  sampling/config through the agent evaluator.
- Config-only uses ``--phase2-ablate no-prompt-opt`` semantics.
- Prompt-only uses ``--phase2-ablate no-sampling-opt`` semantics.

The COMPAS algorithm is not reimplemented here.  This file only adapts
SWE-bench tasks and agent runners to the existing COMPAS evaluator interface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from scripts.agent_config_space import AGENT_INSTRUCTION_VARIANTS, build_agent_config_library
from scripts.baselines_ecotune import ecotune_offline
from scripts.baselines_promisetune import promisetune_offline, promisetune_online
from scripts.baselines_routellm import routellm_offline, routellm_online
from src.agent_evaluator import create_agent_evaluator
from src.evaluation_dataset import EvaluationDataset, EvaluationRecord
from src.compas_ablation import VALID_COMPONENTS, build_runner_kwargs, parse_ablate_arg
from src.config import MODEL_REGISTRY, PipelineConfig, SamplingParams, default_pipeline_config
from src.costing import cost_trace_fields
from src.data import CodeProblem
from src.features import EmbeddingModel
from src.swebench_data import load_swebench_problem_pool, load_swebench_tasks


_MINI_SWE_REASONING_LOCKED_SAMPLING_MODELS = {
    "deepseek-v4-pro",
    "deepseek-v4-flash",
}


def _mini_swe_sampling_ignored_by_active_reasoning(model_id: str, agent_backend: str) -> bool:
    """Return True when mini-SWE model reasoning mode makes sampling knobs inert.

    This is deliberately model/back-end specific.  Full COMPAS still tunes
    sampling for models that honor temperature/top_p/frequency_penalty.
    """
    if agent_backend != "mini-swe-agent":
        return False
    if os.environ.get("COMPAS_MINI_SWE_DISABLE_THINKING", "0") == "1":
        return False
    normalized_model = str(model_id or "").strip()
    if normalized_model not in _MINI_SWE_REASONING_LOCKED_SAMPLING_MODELS:
        return False
    return True


def _read_ids_file(path: str) -> list[str]:
    if not path:
        return []
    ids: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(line)
    return ids


# Canonical list of the 50 SWE-bench Verified-mini problem ids — this dataset
# is the held-out benchmark. Nothing in it may ever be used as phase-2 search/
# training data, independent of whatever --test-ids-file happens to be set to:
# checking train vs test for overlap is not enough if --test-ids-file is empty,
# so this list is checked explicitly regardless of that flag.
_VERIFIED_MINI_IDS_PATH = os.environ.get(
    "COMPAS_VERIFIED_MINI_IDS_PATH",
    "data/verified_mini_split/test_ids.txt",
)


def _known_verified_mini_ids() -> set[str]:
    try:
        return set(_read_ids_file(_VERIFIED_MINI_IDS_PATH))
    except OSError:
        return set()


def _mini_swe_subset_arg(dataset_name: str) -> str:
    """Map a SWE-bench dataset name to mini-SWE-agent's subset argument."""
    normalized = str(dataset_name or "").strip()
    if normalized == "princeton-nlp/SWE-bench_Verified":
        return "verified"
    return normalized


def _row_trace(row: dict) -> dict:
    trace = row.get("trace") if isinstance(row.get("trace"), dict) else {}
    merged = dict(row)
    merged.update(trace)
    return merged


def _row_problem_id(row: dict) -> str:
    return str(row.get("problem_id") or row.get("instance_id") or "")


def _row_passed(row: dict) -> bool:
    if "pass_at_1" in row:
        return float(row.get("pass_at_1", 0.0) or 0.0) >= 0.999
    if "resolved" in row:
        return bool(row.get("resolved"))
    return False


def _row_failure_bucket(row: dict) -> str:
    if _row_passed(row):
        return "passed"
    trace = _row_trace(row)
    text = " ".join(
        str(value or "")
        for value in (
            trace.get("fail_kind"),
            trace.get("error_msg"),
            trace.get("fail_code"),
            row.get("failure_type"),
        )
    ).lower()
    if any(marker in text for marker in ("infra", "api", "rate limit", "quota")):
        return "infra"
    if "timeout" in text:
        return "timeout"
    if not str(trace.get("generated_code") or "").strip() and not bool(trace.get("has_patch")):
        return "no_patch"
    return "bad_patch"


def _row_has_useful_failure_evidence(row: dict) -> bool:
    trace = _row_trace(row)
    if str(trace.get("generated_code") or "").strip():
        return True
    if trace.get("failing_tests"):
        return True
    if str(trace.get("test_output_snippet") or "").strip():
        return True
    if str(trace.get("expected_snippet") or "").strip() or str(trace.get("predicted_snippet") or "").strip():
        return True
    if str(trace.get("exception_msg") or "").strip() or str(trace.get("exception_type") or "").strip():
        return True
    return False


def _row_runtime_s(row: dict) -> float | None:
    trace = _row_trace(row)
    for value in (trace.get("runtime_s"), row.get("runtime_s"), trace.get("wall_time_s"), row.get("wall_time_s")):
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _failure_richness(row: dict) -> tuple[int, int, int, int, int]:
    trace = _row_trace(row)
    bucket = _row_failure_bucket(row)
    has_patch = int(bool(str(trace.get("generated_code") or "").strip()) or bool(trace.get("has_patch")))
    has_tests = int(bool(trace.get("failing_tests")))
    has_output = int(bool(str(trace.get("test_output_snippet") or "").strip()))
    has_expected = int(
        bool(str(trace.get("expected_snippet") or "").strip())
        or bool(str(trace.get("predicted_snippet") or "").strip())
    )
    bucket_score = {"bad_patch": 3, "no_patch": 1, "timeout": 0, "infra": -1}.get(bucket, 0)
    return (bucket_score, has_patch, has_tests, has_output, has_expected)


def _default_failed_noninfra_train_filter(
    problems: list[CodeProblem],
    default_rows: list[dict],
) -> tuple[list[CodeProblem], dict]:
    by_id = {_row_problem_id(row): row for row in default_rows if _row_problem_id(row)}
    missing_ids = [problem.problem_id for problem in problems if problem.problem_id not in by_id]
    candidates: list[tuple[int, CodeProblem, dict]] = []
    removed: dict[str, list[str]] = {
        "passed": [],
        "infra_or_timeout": [],
        "too_slow": [],
        "no_useful_evidence": [],
        "missing_default_row": missing_ids,
    }
    try:
        max_runtime_s = float(os.environ.get("SWEBENCH_COMPAS_MAX_SEARCH_TASK_RUNTIME_S", "2400"))
    except ValueError:
        max_runtime_s = 2400.0
    for order, problem in enumerate(problems):
        row = by_id.get(problem.problem_id)
        if not row:
            continue
        if _row_passed(row):
            removed["passed"].append(problem.problem_id)
            continue
        bucket = _row_failure_bucket(row)
        if bucket in {"infra", "timeout"}:
            removed["infra_or_timeout"].append(problem.problem_id)
            continue
        runtime_s = _row_runtime_s(row)
        if runtime_s is not None and runtime_s > max_runtime_s:
            removed["too_slow"].append(problem.problem_id)
            continue
        if not _row_has_useful_failure_evidence(row):
            removed["no_useful_evidence"].append(problem.problem_id)
            continue
        candidates.append((order, problem, row))
    if not candidates:
        raise ValueError("default_failed_noninfra removed every training task")
    ranked = sorted(candidates, key=lambda item: (-_failure_richness(item[2])[0], -_failure_richness(item[2])[1], -_failure_richness(item[2])[2], -_failure_richness(item[2])[3], -_failure_richness(item[2])[4], item[0]))
    kept = [problem for _, problem, _ in ranked]
    return kept, {
        "mode": "default_failed_noninfra",
        "input_count": len(problems),
        "default_rows": len(default_rows),
        "output_count": len(kept),
        "max_runtime_s": max_runtime_s,
        "kept_ids": [p.problem_id for p in kept],
        "removed": removed,
        "warning": "fewer_than_6_tasks" if len(kept) < 6 else "",
    }


def _filter_compas_train_problems(
    problems: list[CodeProblem],
    mode: str,
    default_rows: list[dict] | None = None,
) -> tuple[list[CodeProblem], dict]:
    normalized = str(mode or "none").strip().lower()
    if normalized in {"", "none", "all"}:
        return list(problems), {
            "mode": "none",
            "input_count": len(problems),
            "output_count": len(problems),
            "kept_ids": [p.problem_id for p in problems],
        }
    if normalized == "default_failed_noninfra":
        if not default_rows:
            raise ValueError("default_failed_noninfra requires --compas-train-default-jsonl")
        return _default_failed_noninfra_train_filter(problems, default_rows)
    if normalized != "easy":
        raise ValueError(f"Unknown COMPAS train filter: {mode}")

    kept = [
        problem for problem in problems
        if str(problem.difficulty or "").strip().lower() == "easy"
    ]
    if not kept:
        raise ValueError("COMPAS train filter easy removed every training task")
    return kept, {
        "mode": "easy",
        "input_count": len(problems),
        "output_count": len(kept),
        "kept_ids": [p.problem_id for p in kept],
        "removed_ids": [p.problem_id for p in problems if p not in kept],
    }


def _search_seed_candidate_for_history(*, fix_sampling: bool) -> dict:
    try:
        init_top_p = float(os.environ.get("COMPAS_PHASE2_INIT_TOP_P", "0.55"))
    except ValueError:
        init_top_p = 0.55
    try:
        init_temperature = float(os.environ.get("COMPAS_PHASE2_INIT_TEMPERATURE", "0.0"))
    except ValueError:
        init_temperature = 0.0
    return {
        "instruction": "",
        "temperature": 0.0 if fix_sampling else init_temperature,
        "top_p": 1.0 if fix_sampling else init_top_p,
        "frequency_penalty": 0.0,
    }


def _default_rows_to_inline_phase2_history_pack(
    *,
    problems: list[CodeProblem],
    default_rows: list[dict],
    setup_key: str,
    fix_sampling: bool,
) -> tuple[dict[str, list[dict]], dict]:
    """Convert already-computed training default replay rows into phase-2 cache rows."""
    by_id = {_row_problem_id(row): row for row in default_rows if _row_problem_id(row)}
    seed_candidate = _search_seed_candidate_for_history(fix_sampling=fix_sampling)
    by_group: dict[str, list[dict]] = {}
    missing: list[str] = []
    for problem in problems:
        row = by_id.get(problem.problem_id)
        if not row:
            missing.append(problem.problem_id)
            continue
        trace = _row_trace(row)
        ratio = float(row.get("pass_at_1", 1.0 if row.get("resolved") else 0.0) or 0.0)
        test_ratio = float(trace.get("test_pass_ratio", ratio) or ratio)
        runtime_s = _row_runtime_s(row)
        tokens = int(float(trace.get("tokens", row.get("tokens", 0)) or 0))
        token_fields = cost_trace_fields(
            str(row.get("model_id") or trace.get("model_id") or ""),
            trace.get("tokens_in") or trace.get("prompt_tokens") or row.get("tokens_in"),
            trace.get("tokens_out") or trace.get("completion_tokens") or row.get("tokens_out"),
            runtime_s=runtime_s,
            fallback_source=trace.get("cost_source") or row.get("cost_source") or "training_default_replay_history",
        )
        history_row = {
            "setup_key": setup_key,
            "problem_id": problem.problem_id,
            "problem_desc": problem.prompt,
            "config_id": row.get("config_id"),
            "candidate": dict(seed_candidate),
            **seed_candidate,
            "pass_at_1": ratio,
            "test_pass_ratio": test_ratio,
            "success": bool(test_ratio >= 0.999),
            "failure_bucket": _row_failure_bucket(row),
            "generated_code": str(
                trace.get("generated_code")
                or trace.get("model_patch")
                or row.get("model_patch")
                or ""
            ),
            "error_msg": str(trace.get("error_msg") or row.get("failure_type") or ""),
            "fail_code": trace.get("fail_code"),
            "fail_kind": trace.get("fail_kind") or row.get("failure_type"),
            "fail_case_idx": trace.get("fail_case_idx"),
            "fail_input_snippet": trace.get("fail_input_snippet"),
            "expected_snippet": trace.get("expected_snippet"),
            "predicted_snippet": trace.get("predicted_snippet"),
            "exception_type": trace.get("exception_type"),
            "exception_msg": trace.get("exception_msg"),
            "failed_cases": list(trace.get("failed_cases") or [])[:10],
            "failing_tests": list(trace.get("failing_tests") or [])[:10],
            "passing_tests": list(trace.get("passing_tests") or [])[:10],
            "test_output_snippet": trace.get("test_output_snippet"),
            "tokens": tokens,
            "tokens_in": token_fields["tokens_in"],
            "tokens_out": token_fields["tokens_out"],
            "cost_usd": trace.get("cost_usd", row.get("cost_usd", token_fields.get("cost_usd"))),
            "input_price_per_1m": token_fields["input_price_per_1m"],
            "output_price_per_1m": token_fields["output_price_per_1m"],
            "price_missing": token_fields["price_missing"],
            "runtime_s": runtime_s,
            "cost_source": token_fields["cost_source"],
            "cost_metric": token_fields["cost_metric"],
        }
        group_ids = [f"difficulty_{problem.difficulty or 'Medium'}__type_all"]
        test_type = str(problem.test_type or "").strip().lower()
        if test_type not in {"functional", "stdin"}:
            test_type = "functional" if problem.starter_code else "stdin"
        group_ids.append(f"difficulty_{problem.difficulty or 'Medium'}__type_{test_type}")
        for group_id in dict.fromkeys(group_ids):
            by_group.setdefault(group_id, []).append(dict(history_row, group_id=group_id))
    return by_group, {
        "enabled": bool(by_group),
        "setup_key": setup_key,
        "source": "training_default_replay_rows",
        "candidate": seed_candidate,
        "rows": sum(len(rows) for rows in by_group.values()),
        "groups": {gid: len(rows) for gid, rows in sorted(by_group.items())},
        "missing_ids": missing,
    }


def _filter_compas_target_difficulty(
    problems: list[CodeProblem],
    target_difficulty: str,
) -> tuple[list[CodeProblem], dict]:
    target = str(target_difficulty or "").strip()
    if not target:
        return list(problems), {
            "mode": "all",
            "input_count": len(problems),
            "output_count": len(problems),
            "kept_ids": [p.problem_id for p in problems],
        }
    valid = {"Easy", "Medium", "Hard"}
    if target not in valid:
        raise ValueError(f"--compas-target-difficulty must be one of {sorted(valid)}")
    kept = [problem for problem in problems if (problem.difficulty or "Medium") == target]
    if not kept:
        counts: dict[str, int] = {}
        for problem in problems:
            difficulty = problem.difficulty or "Medium"
            counts[difficulty] = counts.get(difficulty, 0) + 1
        raise ValueError(
            f"target difficulty {target} has no training/search tasks; "
            f"available counts={counts}"
        )
    return kept, {
        "mode": "target_difficulty",
        "target_difficulty": target,
        "input_count": len(problems),
        "output_count": len(kept),
        "kept_ids": [p.problem_id for p in kept],
        "removed_ids": [p.problem_id for p in problems if p not in kept],
    }


def _load_compas_search_pool(
    args: argparse.Namespace,
    *,
    exclude_ids: list[str],
) -> list[CodeProblem]:
    if int(args.compas_search_pool_size or 0) <= 0:
        return []
    return load_swebench_problem_pool(
        dataset_name=args.swebench_dataset,
        split=args.swebench_split,
        n=int(args.compas_search_pool_size),
        start_rank=int(args.compas_search_pool_start_rank),
        seed=args.seed,
        sample_mode=args.swebench_sample_mode,
        exclude_ids=exclude_ids,
    )


def _mean_pass(rows: list[dict]) -> float:
    return sum(float(row.get("pass_at_1", 0.0)) for row in rows) / len(rows) if rows else 0.0


def _failure_kind(row: dict) -> str:
    trace = row.get("trace") if isinstance(row.get("trace"), dict) else {}
    if row.get("pass_at_1") == 1.0:
        return "passed"
    return str(trace.get("fail_kind") or row.get("failure_type") or "failed")


def _write_live_progress(
    checkpoint_path: Path | None,
    *,
    label: str,
    total: int,
    rows_by_id: dict[str, dict],
    stage: str,
    current_task: str | None = None,
) -> None:
    if checkpoint_path is None:
        return
    failures: dict[str, int] = {}
    for row in rows_by_id.values():
        kind = _failure_kind(row)
        if kind != "passed":
            failures[kind] = failures.get(kind, 0) + 1
    completed = len(rows_by_id)
    resolved = sum(1 for row in rows_by_id.values() if row.get("pass_at_1") == 1.0)
    payload = {
        "run_id": label,
        "stage": stage,
        "total": total,
        "completed": completed,
        "resolved": resolved,
        "pending": max(0, total - completed),
        "current_task": current_task or "",
        "resolve_rate_so_far": (resolved / completed) if completed else 0.0,
        "failure_counts": failures,
        "progress_jsonl": str(checkpoint_path),
    }
    (checkpoint_path.parent / "progress_live.json").write_text(json.dumps(payload, indent=2) + "\n")


def _eval_many(
    *,
    problems: list[CodeProblem],
    config: PipelineConfig,
    evaluator,
    n_samples: int,
    label: str,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict], int, float]:
    rows: list[dict] = []
    completed_by_id: dict[str, dict] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        for row in _load_progress_rows(checkpoint_path):
            pid = str(row.get("problem_id") or "")
            if pid:
                completed_by_id[pid] = row
    total_tokens = sum(int(row.get("tokens", 0) or 0) for row in completed_by_id.values())
    t0 = time.time()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if completed_by_id:
        print(f"[{label}] resume {len(completed_by_id)} completed rows from {checkpoint_path}", flush=True)
    _write_live_progress(
        checkpoint_path,
        label=label,
        total=len(problems),
        rows_by_id=completed_by_id,
        stage="replay",
    )
    for idx, problem in enumerate(problems, start=1):
        cached = completed_by_id.get(problem.problem_id)
        if cached is not None and cached.get("config_id") == config.config_id:
            rows.append(cached)
            print(
                f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
                f"resume pass={float(cached.get('pass_at_1', 0.0)):.3f} "
                f"tokens_total={total_tokens:,}",
                flush=True,
            )
            continue
        _write_live_progress(
            checkpoint_path,
            label=label,
            total=len(problems),
            rows_by_id=completed_by_id,
            stage="replay",
            current_task=problem.problem_id,
        )
        try:
            result = evaluator(problem, config, n_samples)
            pass_at_1, tokens, calls, gen_time, compile_errors = result[:5]
            trace = result[5] if len(result) >= 6 and isinstance(result[5], dict) else {}
        except Exception as exc:
            print(f"[{label}] {idx}/{len(problems)} {problem.problem_id} EVAL_ERROR: {exc}", flush=True)
            pass_at_1, tokens, calls, gen_time, compile_errors = 0.0, 0, 0, 0.0, 0
            trace = {"error_msg": str(exc)[:300], "fail_kind": "infra"}
        total_tokens += int(tokens)
        row = {
            "problem_id": problem.problem_id,
            "config_id": config.config_id,
            "pass_at_1": float(pass_at_1),
            "n_passed": int(round(float(pass_at_1) * max(1, n_samples))),
            "n_total": max(1, n_samples),
            "tokens": int(tokens),
            "tokens_in": int(trace.get("tokens_in") or 0),
            "tokens_out": int(trace.get("tokens_out") or 0),
            "cost_usd": trace.get("cost_usd"),
            "calls": int(calls),
            "time_generation_s": float(gen_time),
            "compile_errors": int(compile_errors),
        }
        if trace:
            row["trace"] = trace
        rows.append(row)
        if checkpoint_path is not None:
            with checkpoint_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        completed_by_id[problem.problem_id] = row
        _write_live_progress(
            checkpoint_path,
            label=label,
            total=len(problems),
            rows_by_id=completed_by_id,
            stage="replay",
        )
        print(
            f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
            f"pass={float(pass_at_1):.3f} tokens_total={total_tokens:,}",
            flush=True,
        )
    return rows, total_tokens, time.time() - t0


def _eval_many_routed_by_config(
    *,
    problems: list[CodeProblem],
    config_selector,
    evaluator,
    n_samples: int,
    label: str,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict], int, float]:
    """Like _eval_many, but each problem gets its own config via config_selector."""
    rows: list[dict] = []
    completed_by_id: dict[str, dict] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        for row in _load_progress_rows(checkpoint_path):
            pid = str(row.get("problem_id") or "")
            if pid:
                completed_by_id[pid] = row
    total_tokens = sum(int(row.get("tokens", 0) or 0) for row in completed_by_id.values())
    t0 = time.time()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if completed_by_id:
        print(f"[{label}] resume {len(completed_by_id)} completed rows from {checkpoint_path}", flush=True)
    for idx, problem in enumerate(problems, start=1):
        config = config_selector(problem)
        cached = completed_by_id.get(problem.problem_id)
        if cached is not None and cached.get("config_id") == config.config_id:
            rows.append(cached)
            print(
                f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
                f"resume pass={float(cached.get('pass_at_1', 0.0)):.3f} "
                f"tokens_total={total_tokens:,}",
                flush=True,
            )
            continue
        try:
            result = evaluator(problem, config, n_samples)
            pass_at_1, tokens, calls, gen_time, compile_errors = result[:5]
            trace = result[5] if len(result) >= 6 and isinstance(result[5], dict) else {}
        except Exception as exc:
            print(f"[{label}] {idx}/{len(problems)} {problem.problem_id} EVAL_ERROR: {exc}", flush=True)
            pass_at_1, tokens, calls, gen_time, compile_errors = 0.0, 0, 0, 0.0, 0
            trace = {"error_msg": str(exc)[:300], "fail_kind": "infra"}
        total_tokens += int(tokens)
        row = {
            "problem_id": problem.problem_id,
            "config_id": config.config_id,
            "pass_at_1": float(pass_at_1),
            "n_passed": int(round(float(pass_at_1) * max(1, n_samples))),
            "n_total": max(1, n_samples),
            "tokens": int(tokens),
            "tokens_in": int(trace.get("tokens_in") or 0),
            "tokens_out": int(trace.get("tokens_out") or 0),
            "cost_usd": trace.get("cost_usd"),
            "calls": int(calls),
            "time_generation_s": float(gen_time),
            "compile_errors": int(compile_errors),
        }
        if trace:
            row["trace"] = trace
        rows.append(row)
        if checkpoint_path is not None:
            with checkpoint_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        completed_by_id[problem.problem_id] = row
        print(
            f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
            f"selected={config.model_id} pass={float(pass_at_1):.3f} tokens_total={total_tokens:,}",
            flush=True,
        )
    return rows, total_tokens, time.time() - t0


# Appendix E.2. Evaluate the patch candidates on the repository mini-batch.
def _eval_many_mini_batch(
    *,
    problems: list[CodeProblem],
    config: PipelineConfig,
    n_samples: int,
    label: str,
    checkpoint_path: Path,
) -> tuple[list[dict], int, float]:
    """Run mini-SWE final replay in standard batch mode.

    This is only used after COMPAS has selected a fixed config.  The COMPAS
    search/gating loop still calls the evaluator one task at a time because it
    needs immediate feedback.
    """
    from src.agent_evaluator import (
        _cleanup_tmp_dir,
        _mini_estimated_tokens,
        _mini_model_name,
        _mini_official_baseline_enabled,
        _reset_tmp_dir,
        _write_mini_prompt_config,
        build_mini_swe_config_args,
        build_mini_swe_trace,
    )

    completed_by_id: dict[str, dict] = {}
    if checkpoint_path.exists():
        for row in _load_progress_rows(checkpoint_path):
            pid = str(row.get("problem_id") or "")
            # Only trust a cached row for the CURRENT candidate config -- this
            # checkpoint file is shared across every config ever replayed for
            # this difficulty group (search reruns don't reset it), so without
            # this check a stale row from a completely different candidate
            # silently gets reused as if it were this candidate's real result.
            if pid and row.get("config_id") == config.config_id:
                completed_by_id[pid] = row
    rows: list[dict] = []
    total_tokens = sum(int(row.get("tokens", 0) or 0) for row in completed_by_id.values())
    t0 = time.time()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    remaining = [problem for problem in problems if problem.problem_id not in completed_by_id]
    if completed_by_id:
        print(f"[{label}] resume {len(completed_by_id)} completed rows from {checkpoint_path}", flush=True)
    if remaining:
        repo_root = str(Path(__file__).resolve().parents[1])
        project_root = os.environ.get("COMPAS_PROJECT_ROOT", repo_root)
        repo_dir = os.environ.get("COMPAS_REPO_DIR", repo_root)
        py = os.environ.get("PYTHON", os.environ.get("PYTHON_BIN", "python"))
        if py == "python":
            py = os.environ.get("COMPAS_PYTHON", sys.executable)
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label.lower())
        cfg_hash = hashlib.sha256(config.config_id.encode()).hexdigest()[:10]
        batch_dir = checkpoint_path.parent / "mini_batch_replay" / f"{safe_label}_{cfg_hash}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        official_baseline = _mini_official_baseline_enabled()
        prompt_config = (
            None if official_baseline
            else _write_mini_prompt_config(batch_dir, config.instruction_prefix)
        )

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("HF_HOME", f"{project_root}/cache/huggingface")
        env.setdefault("HF_DATASETS_CACHE", f"{project_root}/cache/huggingface/datasets")
        env.setdefault("SINGULARITY_CACHEDIR", f"{project_root}/cache/singularity")
        env.setdefault("APPTAINER_CACHEDIR", env["SINGULARITY_CACHEDIR"])
        env.setdefault("COMPAS_SINGULARITY_LOCK_DIR", f"{project_root}/cache/singularity_locks")
        env.setdefault("MSWEA_SINGULARITY_EXECUTABLE", f"{repo_dir}/scripts/singularity_locked.sh")
        env.setdefault("SWEBENCH_SIF_DIR", f"{project_root}/sif")
        env.setdefault("SWEBENCH_CONDA_DIR", f"{project_root}/sif/conda_envs_agentless")
        env.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
        tmp_dir = batch_dir / "_tmp"
        env["TMPDIR"] = str(tmp_dir)
        env["SINGULARITY_TMPDIR"] = str(tmp_dir)
        env["APPTAINER_TMPDIR"] = str(tmp_dir)
        env.setdefault(
            "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT",
            os.environ.get("COMPAS_MINI_SWE_MODEL_RETRIES", "3"),
        )

        sampling = config.sampling_params
        workers = max(1, int(os.environ.get("COMPAS_MINI_SWE_BATCH_WORKERS", "1")))
        chunk_size = max(1, int(os.environ.get("COMPAS_MINI_SWE_BATCH_CHUNK_SIZE", "1")))
        chunk_timeout_s = int(
            os.environ.get(
                "COMPAS_MINI_SWE_BATCH_TIMEOUT",
                os.environ.get("COMPAS_MINI_SWE_TIMEOUT", "5400"),
            )
        )
        eval_timeout_s = int(os.environ.get("COMPAS_MINI_SWE_EVAL_TIMEOUT", "1800"))
        config_args, runtime_manifest = build_mini_swe_config_args(
            model_id=config.model_id,
            temperature=float(sampling.temperature),
            top_p=float(sampling.top_p),
            official_baseline=official_baseline,
        )
        if prompt_config is not None:
            config_args.append(str(prompt_config))
        (batch_dir / "batch_run_manifest.json").write_text(
            json.dumps(
                {
                    "label": label,
                    "config_id": config.config_id,
                    "model_id": config.model_id,
                    **runtime_manifest,
                    "config_args": config_args,
                    "prompt_config": str(prompt_config) if prompt_config else None,
                },
                indent=2,
            )
            + "\n"
        )

        print(
            f"[{label}] mini-SWE batch replay start remaining={len(remaining)} "
            f"chunk_size={chunk_size} timeout_s={chunk_timeout_s} out={batch_dir}",
            flush=True,
        )
        cumulative_eval_path = batch_dir / "eval_results.jsonl"
        eval_by_id = {
            str(row.get("instance_id") or ""): row
            for row in _load_progress_rows(cumulative_eval_path)
        }
        for chunk_start in range(0, len(remaining), chunk_size):
            chunk = [p for p in remaining[chunk_start : chunk_start + chunk_size] if p.problem_id not in completed_by_id]
            if not chunk:
                continue
            _write_live_progress(
                checkpoint_path,
                label=label,
                total=len(problems),
                rows_by_id=completed_by_id,
                stage="mini_swe_running",
                current_task=",".join(problem.problem_id for problem in chunk),
            )
            chunk_t0 = time.time()
            filter_regex = "^(" + "|".join(re.escape(problem.problem_id) for problem in chunk) + ")$"
            mini_subset = _mini_swe_subset_arg(
                os.environ.get("SWEBENCH_COMPAS_DATASET", "princeton-nlp/SWE-bench_Verified")
            )
            cmd = [
                py,
                "-m",
                "minisweagent.run.benchmarks.swebench",
                "--subset",
                mini_subset,
                "--split",
                "test",
                "--filter",
                filter_regex,
                "--output",
                str(batch_dir),
                "--workers",
                str(workers),
                "--model",
                _mini_model_name(config.model_id),
                "--environment-class",
                "singularity",
            ]
            model_class = os.environ.get("COMPAS_MINI_SWE_MODEL_CLASS", "").strip()
            if model_class:
                cmd.extend(["--model-class", model_class])
            for arg in config_args:
                cmd.extend(["--config", arg])
            batch_returncode = 0
            chunk_timeout = chunk_timeout_s * max(1, (len(chunk) + workers - 1) // workers)
            _reset_tmp_dir(tmp_dir)
            with (batch_dir / "mini_swe_batch_stdout.log").open("a") as log:
                log.write(
                    f"\n[COMPAS] chunk start offset={chunk_start} size={len(chunk)} "
                    f"timeout_s={chunk_timeout} ids={[p.problem_id for p in chunk]}\n"
                )
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=repo_dir,
                        env=env,
                        text=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=chunk_timeout,
                    )
                    batch_returncode = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    batch_returncode = 124
                    log.write(f"\n[COMPAS] mini-SWE chunk timed out: {exc}\n")
            _cleanup_tmp_dir(tmp_dir)
            if batch_returncode != 0 and os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "0") == "1":
                raise RuntimeError(f"mini-SWE batch replay failed for {label}: {batch_dir}")

            preds_path = batch_dir / "preds.json"
            try:
                preds = json.loads(preds_path.read_text()) if preds_path.exists() else {}
            except Exception:
                preds = {}
            pred_ids = set(preds.keys()) if isinstance(preds, dict) else set()
            with (batch_dir / "preds.jsonl").open("w") as f:
                for pred in (preds.values() if isinstance(preds, dict) else []):
                    f.write(json.dumps(pred) + "\n")

            chunk_pred_ids = {problem.problem_id for problem in chunk if problem.problem_id in pred_ids}
            eval_returncode = 0
            if chunk_pred_ids:
                chunk_preds_path = batch_dir / f"preds_chunk_{chunk_start}.jsonl"
                with chunk_preds_path.open("w") as f:
                    for pid in sorted(chunk_pred_ids):
                        f.write(json.dumps(preds[pid]) + "\n")
                chunk_eval_path = batch_dir / f"eval_results_chunk_{chunk_start}.jsonl"
                eval_backend = os.environ.get("SWEBENCH_MINI_EVAL_BACKEND", "official-image").strip().lower()
                eval_module = (
                    "scripts.evaluate_swebench_official_image"
                    if eval_backend in {"official", "official-image", "image"}
                    else "scripts.evaluate_swebench_agentless"
                )
                eval_cmd = [
                    py,
                    "-m",
                    eval_module,
                    "--predictions",
                    str(chunk_preds_path),
                    "--dataset-name",
                    os.environ.get("SWEBENCH_COMPAS_DATASET", "princeton-nlp/SWE-bench_Verified"),
                    "--split",
                    "test",
                    "--swebench-dir",
                    os.environ.get("SWEBENCH_EVAL_DIR", "swebench-eval/SWE-bench"),
                    "--run-id",
                    f"mini_batch_{safe_label}_{cfg_hash}_{chunk_start}",
                    "--output-jsonl",
                    str(chunk_eval_path),
                    "--output-summary",
                    str(batch_dir / f"eval_summary_chunk_{chunk_start}.json"),
                    "--max-workers",
                    os.environ.get("COMPAS_MINI_SWE_BATCH_EVAL_WORKERS", "4"),
                    "--timeout",
                    str(eval_timeout_s),
                ]
                if eval_module.endswith("evaluate_swebench_agentless"):
                    eval_cmd.extend(["--sif-dir", env["SWEBENCH_SIF_DIR"]])
                _reset_tmp_dir(tmp_dir)
                with (batch_dir / "mini_swe_batch_eval_stdout.log").open("a") as log:
                    try:
                        eval_proc = subprocess.run(
                            eval_cmd,
                            cwd=repo_dir,
                            env=env,
                            text=True,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=eval_timeout_s + 300,
                        )
                        eval_returncode = eval_proc.returncode
                    except subprocess.TimeoutExpired as exc:
                        eval_returncode = 124
                        log.write(f"\n[COMPAS] mini-SWE chunk eval timed out: {exc}\n")
                _cleanup_tmp_dir(tmp_dir)
                if eval_returncode != 0 and os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "0") == "1":
                    raise RuntimeError(f"mini-SWE batch evaluation failed for {label}: {batch_dir}")
                for row in _load_progress_rows(chunk_eval_path):
                    pid = str(row.get("instance_id") or "")
                    if pid:
                        eval_by_id[pid] = row
                with cumulative_eval_path.open("w") as f:
                    for row in eval_by_id.values():
                        f.write(json.dumps(row) + "\n")

            for problem in chunk:
                eval_row = eval_by_id.get(problem.problem_id, {})
                resolved = 1.0 if bool(eval_row.get("resolved")) else 0.0
                trace = build_mini_swe_trace(batch_dir, problem.problem_id, time.time() - chunk_t0, config.model_id)
                if problem.problem_id not in pred_ids:
                    if batch_returncode == 124:
                        trace.update(
                            {
                                "error_msg": "mini_swe_batch_chunk_timeout",
                                "fail_kind": "timeout",
                                "fail_code": "TIMEOUT",
                            }
                        )
                    elif batch_returncode != 0:
                        trace.update(
                            {
                                "error_msg": "mini_swe_batch_chunk_failed",
                                "fail_kind": "infra",
                                "fail_code": "INFRA",
                            }
                        )
                elif eval_returncode == 124 and problem.problem_id not in eval_by_id:
                    trace.update(
                        {
                            "error_msg": "mini_swe_batch_eval_timeout",
                            "fail_kind": "timeout",
                            "fail_code": "TIMEOUT",
                        }
                    )
                elif eval_returncode != 0 and problem.problem_id not in eval_by_id:
                    trace.update(
                        {
                            "error_msg": "mini_swe_batch_eval_failed",
                            "fail_kind": "infra",
                            "fail_code": "INFRA",
                        }
                    )
                real_tokens = int(trace.get("tokens") or 0)
                tokens = real_tokens if real_tokens > 0 else _mini_estimated_tokens()
                total_tokens += tokens
                row = {
                    "problem_id": problem.problem_id,
                    "config_id": config.config_id,
                    "pass_at_1": resolved,
                    "n_passed": int(resolved),
                    "n_total": max(1, n_samples),
                    "tokens": tokens,
                    "tokens_in": int(trace.get("tokens_in") or 0),
                    "tokens_out": int(trace.get("tokens_out") or 0),
                    "cost_usd": trace.get("cost_usd"),
                    "calls": int(trace.get("api_calls") or 1),
                    "time_generation_s": float(trace.get("runtime_s") or 0.0),
                    "compile_errors": 0 if resolved else 1,
                    "trace": trace,
                }
                completed_by_id[problem.problem_id] = row
                with checkpoint_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                _write_live_progress(
                    checkpoint_path,
                    label=label,
                    total=len(problems),
                    rows_by_id=completed_by_id,
                    stage="mini_swe_replay",
                )
                print(
                    f"[{label}] batch {len(completed_by_id)}/{len(problems)} {problem.problem_id} "
                    f"pass={resolved:.3f} fail={trace.get('fail_kind', '')} "
                    f"tokens_total={total_tokens:,}",
                    flush=True,
                )

    for idx, problem in enumerate(problems, start=1):
        row = completed_by_id.get(problem.problem_id)
        if row:
            rows.append(row)
            print(
                f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
                f"resume pass={float(row.get('pass_at_1', 0.0)):.3f} tokens_total={total_tokens:,}",
                flush=True,
            )
    return rows, total_tokens, time.time() - t0


def _load_progress_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _row_cost_usd(row: dict) -> float | None:
    value = row.get("cost_usd")
    if value is None:
        value = (row.get("trace") or {}).get("cost_usd")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _aggregate_cost_fields(rows: list[dict]) -> dict:
    """Real per-row cost/token totals for a method summary block.

    Kept separate from the plain "tokens" field (which some replay paths
    still fall back to an estimate for) so a method's summary always has an
    honest real-cost figure, with rows_with_real_cost showing how many rows
    it's actually based on.
    """
    cost_values = [c for c in (_row_cost_usd(row) for row in rows) if c is not None]
    return {
        "tokens_in": sum(int(row.get("tokens_in", 0) or 0) for row in rows),
        "tokens_out": sum(int(row.get("tokens_out", 0) or 0) for row in rows),
        "cost_usd": sum(cost_values) if cost_values else None,
        "rows_with_real_cost": len(cost_values),
    }


def _summarize_rows(rows: list[dict], *, config_id: str | None = None) -> dict:
    return {
        "pass_at_1": _mean_pass(rows),
        "tokens": sum(int(row.get("tokens", 0) or 0) for row in rows),
        **_aggregate_cost_fields(rows),
        "time_s": sum(float(row.get("time_generation_s", 0.0) or 0.0) for row in rows),
        "test_results": rows,
        "config_id": config_id,
    }


def _load_registry(offline_dir: Path) -> dict[str, PipelineConfig]:
    path = offline_dir / "config_registry.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return {
        cid: PipelineConfig(
            model_id=row["model_id"],
            template_id=row["template_id"],
            strategy_id=row["strategy_id"],
            sampling_id=row["sampling_id"],
            instruction_prefix=row.get("instruction_prefix"),
        )
        for cid, row in data.items()
    }


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _trace_group_id(path: Path, row: dict) -> str:
    parent = path.parent.name
    if parent.startswith("difficulty_") and "__type_" in parent:
        return parent
    difficulty = str(row.get("difficulty") or "Global")
    problem_type = str(row.get("type") or "all")
    return f"difficulty_{difficulty}__type_{problem_type}"


def _candidate_score(row: dict) -> tuple[float, int, float, float, int]:
    gate_ratio = _optional_float(row.get("gate_new_ratio"))
    mini_ratio = _optional_float(row.get("mini_new_ratio"))
    ratio = gate_ratio if gate_ratio is not None and row.get("gate_reason") != "not_evaluated" else mini_ratio
    if ratio is None:
        ratio = 0.0

    gate_quality = _optional_float(row.get("gate_new_quality"))
    mini_quality = _optional_float(row.get("mini_new_quality"))
    quality = gate_quality if gate_quality is not None else mini_quality
    if quality is None:
        quality = 0.0

    gate_cost = _optional_float(row.get("gate_new_cost"))
    mini_cost = _optional_float(row.get("mini_new_cost"))
    cost = gate_cost if gate_cost is not None else mini_cost
    if cost is None or cost <= 0:
        cost = 1_000_000_000.0

    return (
        float(ratio),
        1 if row.get("accepted") else 0,
        float(quality),
        -float(cost),
        int(row.get("round", 0) or 0),
    )


def _candidate_to_config(
    candidate: dict,
    *,
    model_id: str,
    phase2_ablate: str,
) -> PipelineConfig:
    sampling = SamplingParams(
        temperature=float(candidate.get("temperature", 0.0) or 0.0),
        top_p=float(candidate.get("top_p", 0.55) or 0.55),
        frequency_penalty=float(candidate.get("frequency_penalty", 0.0) or 0.0),
    )

    instruction = str(candidate.get("instruction") or "").strip()
    if phase2_ablate == "no-prompt-opt":
        instruction = ""

    return PipelineConfig(
        model_id=model_id,
        template_id="phase2",
        strategy_id="single_pass",
        sampling_id=sampling.sampling_id,
        instruction_prefix=instruction or None,
    )


def _trace_resume_cost(row: dict) -> float:
    cost = _optional_float(row.get("gate_new_cost"))
    if cost is None:
        cost = _optional_float(row.get("mini_new_cost"))
    return float(cost if cost is not None and cost > 0 else 1_000_000_000.0)


def _build_trace_resume_front(
    offline_dir: Path,
    *,
    model_id: str,
    phase2_ablate: str,
    accepted_only: bool = False,
) -> dict:
    """Build COMPAS front files from saved phase-2 traces after a timeout.

    Phase-2 search traces are append-only. If a batch job stops before
    ``run_compas_search`` writes final front files, this recovers the best saved
    candidate per group and lets the task-level replay resume normally.
    """
    trace_files = sorted(
        {
            *offline_dir.rglob("phase2_joint_rounds_*.jsonl"),
            *offline_dir.rglob("phase2_checkpoints.jsonl"),
        }
    )
    if not trace_files:
        raise RuntimeError(f"cannot resume COMPAS: no phase-2 trace files found in {offline_dir}")

    best_by_group: dict[str, tuple[tuple[float, int, float, float, int], dict, Path]] = {}
    n_rows = 0
    for trace_path in trace_files:
        with trace_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if accepted_only and not bool(row.get("accepted")):
                    continue
                candidate = row.get("proposed_candidate")
                if not isinstance(candidate, dict):
                    candidate = row.get("parent_candidate")
                if not isinstance(candidate, dict):
                    continue
                n_rows += 1
                group_id = _trace_group_id(trace_path, row)
                score = _candidate_score(row)
                current = best_by_group.get(group_id)
                if current is None or score > current[0]:
                    best_by_group[group_id] = (score, row, trace_path)

    if not best_by_group:
        raise RuntimeError(f"cannot resume COMPAS: phase-2 traces contain no candidates in {offline_dir}")

    registry: dict[str, dict] = {}
    fronts: dict[str, list[dict]] = {}
    prompt_library: dict[str, dict] = {}
    groups: dict[str, dict] = {}

    for group_id, (score, row, trace_path) in sorted(best_by_group.items()):
        candidate = row.get("proposed_candidate")
        if not isinstance(candidate, dict):
            candidate = row.get("parent_candidate") or {}
        config = _candidate_to_config(candidate, model_id=model_id, phase2_ablate=phase2_ablate)
        registry[config.config_id] = {
            "model_id": config.model_id,
            "template_id": config.template_id,
            "strategy_id": config.strategy_id,
            "sampling_id": config.sampling_id,
            "instruction_prefix": config.instruction_prefix,
        }
        prompt_library[config.config_id] = {
            "instruction_prefix": config.instruction_prefix,
            "sampling_id": config.sampling_id,
            "source": "trace_resume",
            "trace_path": str(trace_path),
            "round": row.get("round"),
        }
        fronts[group_id] = [
            {
                "config_id": config.config_id,
                "pass_at_1": score[0],
                "cost": _trace_resume_cost(row),
                "source": "trace_resume",
                "round": row.get("round"),
                "accepted": bool(row.get("accepted")),
            }
        ]
        groups[group_id] = {
            "config_id": config.config_id,
            "trace_path": str(trace_path),
            "round": row.get("round"),
            "score": score[0],
            "accepted": bool(row.get("accepted")),
        }

    metadata = {
        "resume_from_trace": True,
        "accepted_only": bool(accepted_only),
        "trace_rows": n_rows,
        "trace_files": [str(p) for p in trace_files],
        "groups": groups,
        "phase2_ablate": phase2_ablate,
    }
    (offline_dir / "config_registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    (offline_dir / "pareto_fronts.json").write_text(json.dumps(fronts, indent=2) + "\n")
    (offline_dir / "prompt_library.json").write_text(json.dumps(prompt_library, indent=2) + "\n")
    (offline_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def _load_compas_metadata(offline_dir: Path) -> dict:
    path = offline_dir / "metadata.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


def _select_global_best(offline_dir: Path, model_id: str) -> PipelineConfig:
    registry = _load_registry(offline_dir)
    fronts_path = offline_dir / "pareto_fronts.json"
    if not fronts_path.exists():
        return default_pipeline_config(model_id)
    fronts = json.loads(fronts_path.read_text())
    entries = [entry for front in fronts.values() for entry in front]
    if os.environ.get("SWEBENCH_COMPAS_REQUIRE_ACCEPTED", "0") == "1":
        entries = [entry for entry in entries if bool(entry.get("accepted"))]
    if not entries:
        return default_pipeline_config(model_id)
    best = max(entries, key=lambda row: (float(row.get("pass_at_1", 0.0)), -float(row.get("cost", 0.0))))
    return registry.get(best.get("config_id")) or default_pipeline_config(model_id)


def _has_accepted_candidate(offline_dir: Path) -> bool:
    fronts_path = offline_dir / "pareto_fronts.json"
    if fronts_path.exists():
        try:
            fronts = json.loads(fronts_path.read_text())
        except json.JSONDecodeError:
            fronts = {}
        if any(
            bool(row.get("accepted"))
            for front in fronts.values()
            for row in (front or [])
            if isinstance(row, dict)
        ):
            return True
    for trace_path in offline_dir.rglob("phase2_joint_rounds_*.jsonl"):
        try:
            with trace_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if bool(row.get("accepted")) and isinstance(row.get("proposed_candidate"), dict):
                        return True
        except OSError:
            continue
    return False


def _ensure_accepted_trace_front(
    offline_dir: Path,
    *,
    model_id: str,
    phase2_ablate: str,
) -> dict | None:
    """Recover a deployable front when accepted phase-2 rows exist only in traces."""
    if not _has_accepted_candidate(offline_dir):
        return None
    fronts_path = offline_dir / "pareto_fronts.json"
    if fronts_path.exists():
        try:
            fronts = json.loads(fronts_path.read_text())
        except json.JSONDecodeError:
            fronts = {}
        if any(
            bool(row.get("accepted"))
            for front in fronts.values()
            for row in (front or [])
            if isinstance(row, dict)
        ):
            return None
    return _build_trace_resume_front(
        offline_dir,
        model_id=model_id,
        phase2_ablate=phase2_ablate,
        accepted_only=True,
    )


def _best_entry(front: list[dict]) -> dict | None:
    if not front:
        return None
    return max(front, key=lambda row: (float(row.get("pass_at_1", 0.0)), -float(row.get("cost", 0.0))))


# Online Testing Phase. Select a configuration for the repository task's group.
def _select_group_config(
    offline_dir: Path,
    model_id: str,
    problem: CodeProblem,
) -> tuple[PipelineConfig, str, str]:
    """Select the best config for the test problem's COMPAS group.

    SWE-bench Verified has benchmark-provided repair-time difficulty labels,
    but no functional/stdin task type.  The adapter therefore uses difficulty
    groups with one internal type bucket.  If the exact group is sparse or
    missing, fall back to same difficulty, then global best, then default.
    """
    registry = _load_registry(offline_dir)
    fronts_path = offline_dir / "pareto_fronts.json"
    if not fronts_path.exists():
        return default_pipeline_config(model_id), "default", "missing_pareto"
    fronts = json.loads(fronts_path.read_text())
    require_accepted = os.environ.get("SWEBENCH_COMPAS_REQUIRE_ACCEPTED", "0") == "1"
    difficulty = problem.difficulty or "Medium"
    test_type = problem.test_type or "functional"
    exact_group = f"difficulty_{difficulty}__type_{test_type}"

    candidates: list[tuple[str, str, dict]] = []
    exact_front = [
        row for row in fronts.get(exact_group, [])
        if not require_accepted or bool(row.get("accepted"))
    ]
    entry = _best_entry(exact_front)
    if entry:
        candidates.append((exact_group, "exact", entry))
    same_difficulty = [
        row
        for gid, front in fronts.items()
        if gid.startswith(f"difficulty_{difficulty}__")
        for row in (front or [])
        if not require_accepted or bool(row.get("accepted"))
    ]
    entry = _best_entry(same_difficulty)
    if entry:
        candidates.append((f"difficulty_{difficulty}", "difficulty_fallback", entry))
    all_entries = [
        row for front in fronts.values() for row in (front or [])
        if not require_accepted or bool(row.get("accepted"))
    ]
    entry = _best_entry(all_entries)
    if entry:
        candidates.append(("global", "global_fallback", entry))

    for group_id, reason, selected in candidates:
        config = registry.get(selected.get("config_id"))
        if config is not None:
            return config, group_id, reason
    return default_pipeline_config(model_id), "default", "missing_config"


def _eval_many_routed(
    *,
    problems: list[CodeProblem],
    offline_dir: Path,
    model_id: str,
    evaluator,
    n_samples: int,
    label: str,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict], int, float]:
    rows: list[dict] = []
    completed_by_id: dict[str, dict] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        for row in _load_progress_rows(checkpoint_path):
            pid = str(row.get("problem_id") or "")
            if pid:
                completed_by_id[pid] = row
    total_tokens = sum(int(row.get("tokens", 0) or 0) for row in completed_by_id.values())
    t0 = time.time()
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if completed_by_id:
        print(f"[{label}] resume {len(completed_by_id)} completed rows from {checkpoint_path}", flush=True)
    _write_live_progress(
        checkpoint_path,
        label=label,
        total=len(problems),
        rows_by_id=completed_by_id,
        stage="routed_replay",
    )
    for idx, problem in enumerate(problems, start=1):
        config, group_id, route_reason = _select_group_config(offline_dir, model_id, problem)
        cached = completed_by_id.get(problem.problem_id)
        if cached is not None and cached.get("config_id") == config.config_id:
            rows.append(cached)
            print(
                f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
                f"resume group={cached.get('selected_group_id', 'checkpoint')} "
                f"pass={float(cached.get('pass_at_1', 0.0)):.3f} "
                f"tokens_total={total_tokens:,}",
                flush=True,
            )
            continue
        _write_live_progress(
            checkpoint_path,
            label=label,
            total=len(problems),
            rows_by_id=completed_by_id,
            stage="routed_replay",
            current_task=problem.problem_id,
        )
        try:
            result = evaluator(problem, config, n_samples)
            pass_at_1, tokens, calls, gen_time, compile_errors = result[:5]
            trace = result[5] if len(result) >= 6 and isinstance(result[5], dict) else {}
        except Exception as exc:
            print(
                f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
                f"EVAL_ERROR: {exc}",
                flush=True,
            )
            pass_at_1, tokens, calls, gen_time, compile_errors = 0.0, 0, 0, 0.0, 0
            trace = {"error_msg": str(exc)[:300], "fail_kind": "infra"}
        total_tokens += int(tokens)
        row = {
            "problem_id": problem.problem_id,
            "config_id": config.config_id,
            "selected_group_id": group_id,
            "route_reason": route_reason,
            "pass_at_1": float(pass_at_1),
            "n_passed": int(round(float(pass_at_1) * max(1, n_samples))),
            "n_total": max(1, n_samples),
            "tokens": int(tokens),
            "tokens_in": int(trace.get("tokens_in") or 0),
            "tokens_out": int(trace.get("tokens_out") or 0),
            "cost_usd": trace.get("cost_usd"),
            "calls": int(calls),
            "time_generation_s": float(gen_time),
            "compile_errors": int(compile_errors),
        }
        if trace:
            row["trace"] = trace
        rows.append(row)
        if checkpoint_path is not None:
            with checkpoint_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        completed_by_id[problem.problem_id] = row
        _write_live_progress(
            checkpoint_path,
            label=label,
            total=len(problems),
            rows_by_id=completed_by_id,
            stage="routed_replay",
        )
        print(
            f"[{label}] {idx}/{len(problems)} {problem.problem_id} "
            f"group={group_id} pass={float(pass_at_1):.3f} tokens_total={total_tokens:,}",
            flush=True,
        )
    return rows, total_tokens, time.time() - t0


def _default_replay_config(model_id: str, sampling_id: str) -> PipelineConfig:
    if sampling_id:
        return PipelineConfig(
            model_id=model_id,
            template_id="zero_shot",
            strategy_id="single_pass",
            sampling_id=sampling_id,
            instruction_prefix=None,
        )
    sampling = SamplingParams(temperature=0.0, top_p=0.55, frequency_penalty=0.0)
    return PipelineConfig(
        model_id=model_id,
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id=sampling.sampling_id,
        instruction_prefix=None,
    )


def _default_swebench_history_pack_path(setup_key: str) -> str:
    """Deterministic, persistent history-pack path for a given setup_key.

    Without this, each job that omits --phase2-history-pack-path built a
    one-off history pack from only its own inline data and never reused or
    grew a shared pack across jobs (unlike LCB, which always accumulates into
    one comprehensive pack). Same setup_key -> same file, so repeat jobs at
    that exact config keep building on prior runs' accepted candidates.
    """
    import hashlib

    digest = hashlib.sha256(setup_key.encode()).hexdigest()[:12]
    return f"results/history_packs/auto_{digest}_history.json"


def _compas_history_setup_key(args: argparse.Namespace, default_config: PipelineConfig) -> str:
    explicit = str(getattr(args, "phase2_history_setup_key", "") or "").strip()
    if explicit:
        return explicit
    thinking = "unknown"
    if args.agent_backend == "mini-swe-agent":
        thinking = "nothinking" if os.environ.get("COMPAS_MINI_SWE_DISABLE_THINKING", "0") == "1" else "thinking"
    parts = [
        "swebench",
        f"agent={args.agent_backend}",
        f"model={args.model_id}",
        f"dataset={args.swebench_dataset}",
        f"split={args.swebench_split}",
        f"thinking={thinking}",
        f"sampling={default_config.sampling_id}",
        f"grouping={args.compas_grouping}",
        f"target={args.compas_target_difficulty or 'all'}",
        f"train_filter={args.compas_train_filter or 'none'}",
        f"seed={args.seed}",
    ]
    return "|".join(parts)


class OpenAIReflectionBackend:
    """Small OpenAI-compatible backend for phase-2 reflection.

    The Agentless runtime env does not include the local-model stack used by
    ``src.generate``.  This backend keeps reflection API-only and compatible
    with Mistral/OpenAI-style endpoints.
    """

    def __init__(self, model_id: str):
        import openai

        info = MODEL_REGISTRY[model_id]
        self.model = info.api_model or model_id
        self._max_completion_tokens = int(os.environ.get("COMPAS_REFLECTION_MAX_TOKENS", "8192"))
        api_key = os.environ.get(info.api_key_env or "OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = (
            os.environ.get(info.api_base_url_env or "OPENAI_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or info.api_base_url
        )
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url)

    def call(self, messages: list[dict], sampling_params: dict):
        from src.strategies import LLMCallResult

        t0 = time.time()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=float(sampling_params.get("temperature", 0.2)),
            top_p=float(sampling_params.get("top_p", 0.95)),
            max_tokens=self._max_completion_tokens,
        )
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        return LLMCallResult(
            text=text,
            tokens_in=int(getattr(usage, "prompt_tokens", 0) or 0),
            tokens_out=int(getattr(usage, "completion_tokens", 0) or 0),
            time_s=time.time() - t0,
        )


def _wrap_evaluator_with_persistent_cache(raw_evaluator, cache_path: str, experiment_name: str):
    """Wrap a SWE-bench agent evaluator with a persistent (problem, config, model)
    cache, so a killed/preempted phase-2 search can resume without redoing expensive
    agentic evaluations it already paid for. SWE-bench evaluation has no cache of
    its own (unlike LCB's per-eval dataset cache) and phase-2's own checkpoint files
    are write-only, so without this a preemption loses all real progress.
    """
    dataset = EvaluationDataset(cache_path)

    def cached_evaluator(problem, config, n_samples=1):
        bypass_cache = os.environ.get("COMPAS_DISABLE_DATASET_CACHE", "0") == "1"
        problem_id = getattr(problem, "problem_id", None)
        if problem_id is None and isinstance(problem, dict):
            problem_id = problem.get("problem_id")
        record = None
        if problem_id is not None and not bypass_cache:
            record = dataset.get_evaluation(
                problem_id=str(problem_id),
                config_id=config.config_id,
                model_id=config.model_id,
                n_samples=n_samples,
                experiment_name=experiment_name,
            )
        if record is not None:
            print(
                f"  [swe-reuse] {problem_id} {config.config_id} pass={record.pass_at_1:.3f}",
                flush=True,
            )
            trace = {
                "from_cache": True,
                "error_msg": "cached_swe_eval" if record.pass_at_1 < 0.999 else "passed",
                "compile_errors": int(record.compile_errors or 0),
            }
            return (
                record.pass_at_1,
                record.tokens_total,
                record.num_calls_total,
                float(record.time_generation_s or 0.0),
                int(record.compile_errors or 0),
                trace,
            )
        result = raw_evaluator(problem, config, n_samples)
        if problem_id is not None and not bypass_cache:
            try:
                pass_at_1 = float(result[0]) if len(result) >= 1 else 0.0
                tokens_total = int(result[1]) if len(result) >= 2 else 0
                num_calls = int(result[2]) if len(result) >= 3 else 1
                time_s = float(result[3]) if len(result) >= 4 else 0.0
                compile_errors = int(result[4]) if len(result) >= 5 else 0
                sampling = config.sampling_params
                new_record = EvaluationRecord(
                    problem_id=str(problem_id),
                    dataset="swebench",
                    split="test",
                    config_id=config.config_id,
                    model_id=config.model_id,
                    template_id=getattr(config, "template_id", "") or "",
                    strategy_id=getattr(config, "strategy_id", "") or "",
                    sampling_id=getattr(config, "sampling_id", "") or "",
                    temperature=sampling.temperature,
                    top_p=sampling.top_p,
                    frequency_penalty=sampling.frequency_penalty,
                    n_samples=n_samples,
                    pass_at_1=pass_at_1,
                    n_passed=1 if pass_at_1 >= 0.999 else 0,
                    n_total=1,
                    per_sample_pass=[pass_at_1 >= 0.999],
                    tokens_in_total=tokens_total,
                    tokens_out_total=0,
                    tokens_total=tokens_total,
                    num_calls_total=num_calls,
                    time_generation_s=time_s,
                    compile_errors=compile_errors,
                    experiment_name=experiment_name,
                )
                dataset.save_record(new_record)
            except Exception as exc:
                print(f"  [swe-cache] WARNING: failed to save eval cache row: {exc}", flush=True)
        return result

    return cached_evaluator


# Figure 1. Apply offline search and online routing to repository-level tasks.
def run_agent_compas(args: argparse.Namespace) -> dict:
    if getattr(args, "run", None):
        valid_methods = {"default", "compas", "ecotune", "promisetune", "routellm"}
        requested = {m.strip().lower() for m in args.run.split(",") if m.strip()}
        unknown = requested - valid_methods
        if unknown:
            raise ValueError(
                f"--run: unknown method(s) {sorted(unknown)}; choose from {sorted(valid_methods)}"
            )
        args.skip_default_replay = "default" not in requested
        args.skip_compas = "compas" not in requested
        args.skip_ecotune = "ecotune" not in requested
        args.skip_promisetune = "promisetune" not in requested
        args.skip_routellm = "routellm" not in requested

    train_ids = _read_ids_file(args.train_ids_file)
    test_ids = _read_ids_file(args.test_ids_file)
    _train_test_overlap = set(train_ids) & set(test_ids)
    # Scoped tightly to true oracle-probe semantics: the flag only takes effect
    # when train is fully contained in test (train==test or a subset of it) —
    # it can never be used to sneak in extra non-test training data, Verified-
    # mini or otherwise, alongside a real held-out test set.
    _allow_overlap = bool(getattr(args, "allow_train_test_overlap", False)) and set(
        train_ids
    ) <= set(test_ids)
    if _train_test_overlap and not args.skip_compas and not _allow_overlap:
        raise ValueError(
            "train_ids_file and test_ids_file overlap on "
            f"{len(_train_test_overlap)} problem(s) "
            f"(e.g. {sorted(_train_test_overlap)[:5]}) — phase-2 search would be "
            "tuning on the same problems used to evaluate it. Fix the id "
            "files so train and test are disjoint before rerunning, or pass "
            "--allow-train-test-overlap if this is a deliberate oracle-"
            "solvability probe (train==test on purpose, to ask 'can COMPAS "
            "solve this problem at all given enough budget'). That flag only "
            "takes effect when every train id is also a test id — it has no "
            "effect if train contains any id outside the declared test set."
        )
    if _train_test_overlap and _allow_overlap:
        print(
            f"[oracle-probe] --allow-train-test-overlap set: {len(_train_test_overlap)} "
            "problem(s) intentionally shared between train and test.",
            flush=True,
        )
        # Oracle-probe semantics: we only care whether phase-2 search can find ANY config
        # that improves on a never-solved task, not whether that improvement
        # survives a second held-out check on the same tiny pool (there is no
        # real "held out" data left once train==test). Skip the gate holdout
        # split entirely and accept on mini-batch signal alone. setdefault so
        # a job script can still override explicitly.
        os.environ.setdefault("COMPAS_PHASE2_HOLDOUT_RATIO", "0.0")
        os.environ.setdefault("COMPAS_PHASE2_ACCEPT_MINI_IMPROVEMENT_WITHOUT_GATE", "1")
        print(
            "[oracle-probe] gate disabled: "
            f"COMPAS_PHASE2_HOLDOUT_RATIO={os.environ['COMPAS_PHASE2_HOLDOUT_RATIO']} "
            "COMPAS_PHASE2_ACCEPT_MINI_IMPROVEMENT_WITHOUT_GATE="
            f"{os.environ['COMPAS_PHASE2_ACCEPT_MINI_IMPROVEMENT_WITHOUT_GATE']}",
            flush=True,
        )
    if not args.skip_compas and not _allow_overlap:
        _mini_ids = _known_verified_mini_ids()
        _train_in_mini = _mini_ids & set(train_ids)
        if _mini_ids and _train_in_mini:
            raise ValueError(
                f"--train-ids-file contains {len(_train_in_mini)} problem(s) "
                f"from the SWE-bench Verified-mini benchmark "
                f"(e.g. {sorted(_train_in_mini)[:5]}) — Verified-mini is the "
                "held-out test set and must never be used for phase-2 search/"
                "training, regardless of what --test-ids-file is set to. "
                "Use the supplied 44-task training split or a disjoint training set."
            )
    include_ids = None
    n_train = args.n_train
    n_test = args.n_test
    if train_ids or test_ids:
        if test_ids and not train_ids and args.skip_compas:
            include_ids = test_ids
            n_train = 0
            n_test = len(test_ids)
        elif train_ids and not test_ids and int(args.n_test or 0) == 0:
            include_ids = train_ids
            n_train = len(train_ids)
            n_test = 0
        elif not train_ids or not test_ids:
            raise ValueError("--train-ids-file and --test-ids-file must be provided together")
        else:
            include_ids = train_ids + test_ids
            n_train = len(train_ids)
            n_test = len(test_ids)
    train_problems, test_problems = load_swebench_tasks(
        dataset_name=args.swebench_dataset,
        split=args.swebench_split,
        n_train=n_train,
        n_test=n_test,
        start_rank=args.start_rank,
        seed=args.seed,
        sample_mode=args.swebench_sample_mode,
        include_ids=include_ids,
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluator = create_agent_evaluator(args.agent_backend)
    if args.agent_backend in ("mini-swe-agent", "mini") and os.environ.get(
        "COMPAS_DISABLE_SWE_EVAL_CACHE", ""
    ) != "1":
        _swe_cache_path = os.environ.get(
            "SWEBENCH_COMPAS_EVAL_CACHE_PATH", str(out / "swe_eval_cache.jsonl")
        )
        _swe_cache_experiment = os.environ.get("SWEBENCH_EXPERIMENT_TAG", "swebench_compas")
        evaluator = _wrap_evaluator_with_persistent_cache(
            evaluator, _swe_cache_path, _swe_cache_experiment
        )
        print(
            f"[swe-cache] Persistent eval cache enabled: {_swe_cache_path} "
            f"(experiment={_swe_cache_experiment})",
            flush=True,
        )
    default_config = _default_replay_config(args.model_id, args.default_sampling_id)
    history_setup_key = _compas_history_setup_key(args, default_config)
    os.environ["COMPAS_PHASE2_HISTORY_SETUP_KEY"] = history_setup_key
    history_pack_path_for_update = args.phase2_history_pack_path
    if not str(args.phase2_history_pack_path or "").strip():
        _auto_pack_path = _default_swebench_history_pack_path(history_setup_key)
        history_pack_path_for_update = _auto_pack_path
        # Only pass the path if it already has prior accumulated rows.
        # run_compas_search treats a non-empty --phase2-history-pack-path as a
        # strict requirement (raises if any active group has no rows in it
        # or the default fallback pack) -- fine once the pack is seeded, but
        # wrong on this setup's first-ever run when the file doesn't exist
        # yet. Leave the path empty for that first run (matches old no-op
        # behavior); the post-run auto-update below still creates the file,
        # so run #2 at this exact setup onward will find and use it.
        if os.path.exists(_auto_pack_path):
            args.phase2_history_pack_path = _auto_pack_path
        print(
            f"[COMPAS] no --phase2-history-pack-path given; persistent pack "
            f"for this setup: {_auto_pack_path} "
            f"({'using existing rows' if os.path.exists(_auto_pack_path) else 'does not exist yet, will be created after this run'})",
            flush=True,
        )

    compas_train_source_problems = list(train_problems)
    search_pool_problems = _load_compas_search_pool(
        args,
        exclude_ids=[p.problem_id for p in test_problems],
    )
    if search_pool_problems:
        compas_train_source_problems = search_pool_problems
        print(
            f"[COMPAS] search pool loaded: {len(search_pool_problems)} tasks "
            f"excluding {len(test_problems)} held-out test ids",
            flush=True,
        )
    compas_train_source_problems, compas_target_difficulty_filter = _filter_compas_target_difficulty(
        compas_train_source_problems,
        args.compas_target_difficulty,
    )
    if args.compas_target_difficulty:
        print(
            f"[COMPAS] target difficulty filter: {args.compas_target_difficulty} "
            f"{compas_target_difficulty_filter['output_count']}/"
            f"{compas_target_difficulty_filter['input_count']} tasks",
            flush=True,
        )
    compas_train_default_rows: list[dict] = []
    if args.compas_train_default_jsonl:
        compas_train_default_rows = _load_progress_rows(Path(args.compas_train_default_jsonl))
    elif (
        search_pool_problems
        and str(args.compas_train_filter or "").strip().lower() == "default_failed_noninfra"
    ):
        print("[COMPAS] base replay on search pool start", flush=True)
        if (
            args.agent_backend == "mini-swe-agent"
            and os.environ.get("COMPAS_MINI_SWE_BATCH_REPLAY", "0") == "1"
        ):
            compas_train_default_rows, _, _ = _eval_many_mini_batch(
                problems=compas_train_source_problems,
                config=default_config,
                n_samples=args.n_samples_online,
                label="CompasTrainBaseReplay",
                checkpoint_path=out / "compas_train_base_progress.jsonl",
            )
        else:
            compas_train_default_rows, _, _ = _eval_many(
                problems=compas_train_source_problems,
                config=default_config,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label="CompasTrainBaseReplay",
                checkpoint_path=out / "compas_train_base_progress.jsonl",
            )
    compas_train_problems, compas_train_filter = _filter_compas_train_problems(
        compas_train_source_problems,
        args.compas_train_filter,
        compas_train_default_rows,
    )
    (out / "split_manifest.json").write_text(
        json.dumps(
            {
                "dataset": args.swebench_dataset,
                "split": args.swebench_split,
                "start_rank": args.start_rank,
                "sample_mode": args.swebench_sample_mode,
                "seed": args.seed,
                "compas_grouping": args.compas_grouping,
                "compas_target_difficulty": compas_target_difficulty_filter,
                "compas_train_filter": compas_train_filter,
                "compas_train_default_jsonl": args.compas_train_default_jsonl,
                "phase2_history_pack_path": args.phase2_history_pack_path,
                "phase2_history_setup_key": history_setup_key,
                "compas_search_pool_size": args.compas_search_pool_size,
                "compas_search_pool_start_rank": args.compas_search_pool_start_rank,
                "train_ids_file": args.train_ids_file,
                "test_ids_file": args.test_ids_file,
                "train_ids": [p.problem_id for p in train_problems],
                "compas_search_pool_ids": [p.problem_id for p in search_pool_problems],
                "compas_train_ids": [p.problem_id for p in compas_train_problems],
                "test_ids": [p.problem_id for p in test_problems],
            },
            indent=2,
        )
        + "\n"
    )

    model_pool = [m.strip() for m in args.model_pool.split(",") if m.strip()] or [args.model_id]
    use_mini_batch_replay = (
        args.agent_backend == "mini-swe-agent"
        and os.environ.get("COMPAS_MINI_SWE_BATCH_REPLAY", "0") == "1"
    )
    results: dict = {
        "dataset": "swebench",
        "agent_backend": args.agent_backend,
        "model_id": args.model_id,
        "model_pool": model_pool,
        "methods": {},
    }

    # Controlled by --skip-default-replay alone -- each method's run/skip
    # decision must come from its own explicit flag only, never implicitly
    # forced on by another method's flag.
    should_run_default = not args.skip_default_replay
    default_rows: list[dict] = []
    if args.default_replay_jsonl:
        default_rows = _load_progress_rows(Path(args.default_replay_jsonl))
        results["methods"]["DefaultReplay"] = {
            **_summarize_rows(default_rows, config_id=default_config.config_id),
            "loaded_from": args.default_replay_jsonl,
        }
        print(f"[DefaultReplay] loaded {len(default_rows)} rows from {args.default_replay_jsonl}", flush=True)
    elif should_run_default:
        print("[DefaultReplay] start", flush=True)
        if use_mini_batch_replay:
            rows, tokens, elapsed = _eval_many_mini_batch(
                problems=test_problems,
                config=default_config,
                n_samples=args.n_samples_online,
                label="DefaultReplay",
                checkpoint_path=out / "default_replay_progress.jsonl",
            )
        else:
            rows, tokens, elapsed = _eval_many(
                problems=test_problems,
                config=default_config,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label="DefaultReplay",
                checkpoint_path=out / "default_replay_progress.jsonl",
            )
        default_rows = rows
        results["methods"]["DefaultReplay"] = {
            "pass_at_1": _mean_pass(rows),
            "tokens": tokens,
            **_aggregate_cost_fields(rows),
            "time_s": elapsed,
            "test_results": rows,
            "config_id": default_config.config_id,
        }
    else:
        results["methods"]["DefaultReplay"] = {
            "skipped": True,
            "reason": "skip_default_replay",
            "config_id": default_config.config_id,
        }

    if not args.skip_compas:
        from src.compas_offline_runner import run_compas_search

        offline_dir = out / "compas_offline"
        offline_dir.mkdir(parents=True, exist_ok=True)
        ablate_components = parse_ablate_arg(args.phase2_ablate)
        base_ablate_kwargs = {
            "stage1_budget_share": args.model_probe_budget_ratio,
            "phase2_gate_min_extra_solved": args.phase2_gate_min_extra_solved,
            "phase2_reflect_max_failures": int(os.environ.get("COMPAS_PHASE2_REFLECT_MAX_FAILURES", "10")),
            "phase2_reflect_max_successes": int(os.environ.get("COMPAS_PHASE2_REFLECT_MAX_SUCCESSES", "10")),
            "group_by_difficulty": (args.compas_grouping == "difficulty"),
            "group_by_type": (args.compas_grouping == "difficulty"),
            "phase2_history_pack_path": args.phase2_history_pack_path or None,
        }
        ablate_kwargs = build_runner_kwargs(ablate_components, base_ablate_kwargs)
        model_ids_for_sampling_guard = [
            mid.strip()
            for mid in str(args.model_pool or args.model_id).split(",")
            if mid.strip()
        ]
        if any(
            _mini_swe_sampling_ignored_by_active_reasoning(mid, args.agent_backend)
            for mid in model_ids_for_sampling_guard
        ):
            ablate_kwargs["fix_sampling"] = True
            print(
                "[COMPAS] sampling tuning: DISABLED (reasoning mode active for a "
                "model that ignores sampling knobs; prompt-only this run)",
                flush=True,
            )
        else:
            print(
                "[COMPAS] sampling tuning: ENABLED for this run "
                "(prompt+sampling are jointly editable; bad-patch rounds may still "
                "get a per-candidate freeze inside phase-2 search, see forced_current_fields "
                "in the trace)",
                flush=True,
            )
        if str(args.compas_train_filter or "").strip().lower() == "default_failed_noninfra":
            os.environ["COMPAS_PHASE2_FAILURE_RICH_ORDER"] = "1"
        inline_history_pack_by_group, inline_history_meta = _default_rows_to_inline_phase2_history_pack(
            problems=compas_train_problems,
            default_rows=compas_train_default_rows,
            setup_key=history_setup_key,
            fix_sampling=bool(ablate_kwargs.get("fix_sampling", False)),
        )
        if inline_history_pack_by_group:
            print(
                "[COMPAS] inline training history enabled: "
                f"{inline_history_meta['rows']} rows across "
                f"{len(inline_history_meta['groups'])} groups",
                flush=True,
            )

        metadata: dict
        fronts_path = offline_dir / "pareto_fronts.json"
        if fronts_path.exists():
            metadata = _load_compas_metadata(offline_dir)
            print(f"[COMPAS] using existing offline front: {fronts_path}", flush=True)
        elif os.environ.get("SWEBENCH_COMPAS_RESUME_TRACE_FRONT", "0") == "1":
            metadata = _build_trace_resume_front(
                offline_dir,
                model_id=args.model_id,
                phase2_ablate=args.phase2_ablate,
            )
            print(
                f"[COMPAS] resumed offline front from {metadata.get('trace_rows', 0)} trace rows",
                flush=True,
            )
        else:
            # Reflection model is standardized to DeepSeek V4 Pro across all
            # COMPAS runs: the task/agent model (args.model_id) is what we
            # optimize, but the reflection LLM that proposes prompt/config edits
            # is held fixed so search quality is not confounded by the task
            # model. Override with COMPAS_REFLECTION_MODEL_ID if needed.
            reflection_model_id = os.environ.get(
                "COMPAS_REFLECTION_MODEL_ID", "deepseek-v4-pro"
            )
            reflection_backend = OpenAIReflectionBackend(reflection_model_id)
            print(
                f"[COMPAS] offline phase-2 search start (reflection_model={reflection_model_id})",
                flush=True,
            )
            old_agentless_mode = os.environ.get("COMPAS_PHASE2_AGENTLESS_MODE")
            old_agent_backend = os.environ.get("COMPAS_PHASE2_AGENT_BACKEND")
            os.environ["COMPAS_PHASE2_AGENT_BACKEND"] = args.agent_backend
            if args.agent_backend == "agentless":
                os.environ["COMPAS_PHASE2_AGENTLESS_MODE"] = "1"
            elif args.agent_backend == "mini-swe-agent":
                os.environ["COMPAS_PHASE2_AGENTLESS_MODE"] = "0"
            try:
                _, metadata = run_compas_search(
                    train_problems=compas_train_problems,
                    model_pool=model_pool,
                    n_samples=args.n_samples,
                    output_dir=str(offline_dir),
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                    experiment_name=args.experiment_name,
                    evaluate_func_map={mid: evaluator for mid in model_pool},
                    phase2_mini_batch_size=args.phase2_mini_batch_size,
                    phase2_gate_batch_size=args.phase2_gate_batch_size,
                    phase2_avg_tokens_per_eval=args.phase2_avg_tokens_per_eval,
                    phase2_max_batch_total=args.phase2_max_batch_total,
                    phase2_inline_history_pack_by_group=inline_history_pack_by_group,
                    phase2_round_trace_mode=os.environ.get("COMPAS_PHASE2_ROUND_TRACE_MODE", "compact"),
                    problem_type="all",
                    backend=reflection_backend,
                    **ablate_kwargs,
                )
            finally:
                if old_agentless_mode is None:
                    os.environ.pop("COMPAS_PHASE2_AGENTLESS_MODE", None)
                else:
                    os.environ["COMPAS_PHASE2_AGENTLESS_MODE"] = old_agentless_mode
                if old_agent_backend is None:
                    os.environ.pop("COMPAS_PHASE2_AGENT_BACKEND", None)
                else:
                    os.environ["COMPAS_PHASE2_AGENT_BACKEND"] = old_agent_backend
        metadata["inline_training_history"] = inline_history_meta
        metadata["compas_train_filter"] = compas_train_filter
        metadata_path = offline_dir / "metadata.json"
        if metadata_path.exists():
            stored_metadata = json.loads(metadata_path.read_text())
            stored_metadata["compas_train_filter"] = compas_train_filter
            metadata_path.write_text(json.dumps(stored_metadata, indent=2) + "\n")
        if os.environ.get("SWEBENCH_COMPAS_AUTO_UPDATE_HISTORY_PACK", "1") == "1":
            try:
                from scripts.update_swebench_history_pack import update_history_pack

                merged = update_history_pack(
                    result_root=out,
                    history_pack=Path(history_pack_path_for_update),
                    setup_key=history_setup_key,
                    temperature=float(os.environ.get("COMPAS_PHASE2_INIT_TEMPERATURE", "1.0")),
                    top_p=float(os.environ.get("COMPAS_PHASE2_INIT_TOP_P", "1.0")),
                    frequency_penalty=float(os.environ.get("COMPAS_PHASE2_INIT_FREQUENCY_PENALTY", "0.0")),
                )
                print(
                    f"[COMPAS] history pack updated: {history_pack_path_for_update} "
                    f"rows={sum(merged.get('counts', {}).values())}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[COMPAS] WARNING: history pack update failed: {exc}", flush=True)
        recovered_metadata = None
        if os.environ.get("SWEBENCH_COMPAS_REQUIRE_ACCEPTED", "0") == "1":
            recovered_metadata = _ensure_accepted_trace_front(
                offline_dir,
                model_id=args.model_id,
                phase2_ablate=args.phase2_ablate,
            )
            if recovered_metadata:
                metadata = recovered_metadata
                print(
                    "[COMPAS] recovered accepted deployable front from phase-2 trace",
                    flush=True,
                )
        selected_config = _select_global_best(offline_dir, args.model_id)
        print(f"[COMPAS] global selected {selected_config.config_id}", flush=True)
        if (
            os.environ.get("SWEBENCH_COMPAS_REQUIRE_ACCEPTED", "0") == "1"
            and os.environ.get("SWEBENCH_COMPAS_STOP_IF_NO_ACCEPTED", "0") == "1"
            and not _has_accepted_candidate(offline_dir)
        ):
            reason = "no_accepted_compas_candidate"
            results["methods"]["COMPAS"] = {
                "pass_at_1": None,
                "tokens": int(metadata.get("total_tokens_used", 0) or 0),
                "time_s": 0.0,
                "test_results": [],
                "selected_config_id": selected_config.config_id,
                "offline_metadata": metadata,
                "phase2_ablate": args.phase2_ablate,
                "route_by_group": bool(args.route_by_group),
                "compas_grouping": args.compas_grouping,
                "skipped_online_replay": True,
                "skip_reason": reason,
            }
            (out / "lcb_results.json").write_text(json.dumps(results, indent=2) + "\n")
            print(f"[COMPAS] stop before online replay: {reason}", flush=True)
            return results

        method_name = "COMPAS"
        if args.phase2_ablate == "no-prompt-opt":
            method_name = "ConfigOnly"
        elif args.phase2_ablate == "no-sampling-opt":
            method_name = "PromptOnly"
        if args.route_by_group:
            rows, tokens, elapsed = _eval_many_routed(
                problems=test_problems,
                offline_dir=offline_dir,
                model_id=args.model_id,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label=method_name,
                checkpoint_path=out / f"{method_name.lower()}_progress.jsonl",
            )
        elif use_mini_batch_replay:
            rows, tokens, elapsed = _eval_many_mini_batch(
                problems=test_problems,
                config=selected_config,
                n_samples=args.n_samples_online,
                label=method_name,
                checkpoint_path=out / f"{method_name.lower()}_progress.jsonl",
            )
        else:
            rows, tokens, elapsed = _eval_many(
                problems=test_problems,
                config=selected_config,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label=method_name,
                checkpoint_path=out / f"{method_name.lower()}_progress.jsonl",
            )
        results["methods"][method_name] = {
            "pass_at_1": _mean_pass(rows),
            "tokens": tokens,
            **_aggregate_cost_fields(rows),
            "time_s": elapsed,
            "test_results": rows,
            "selected_config_id": selected_config.config_id,
            "offline_metadata": metadata,
            "phase2_ablate": args.phase2_ablate,
            "route_by_group": bool(args.route_by_group),
            "compas_grouping": args.compas_grouping,
        }

    if not args.skip_ecotune:
        print("[EcoTune] start", flush=True)
        # Single-model config library: EcoTune is a single-model baseline
        # everywhere else in this study. Using the full --model-pool here
        # (needed only for RouteLLM's routing) breaks EcoTune's internal
        # model_ids encoding, which only knows about args.model_id.
        agent_config_library = build_agent_config_library(
            model_ids=[args.model_id],
            sampling_ids=[args.default_sampling_id],
        )
        eco_best_config, eco_metadata = ecotune_offline(
            problems=compas_train_problems,
            model_id=args.model_id,
            evaluate_func=evaluator,
            n_samples=args.n_samples,
            seed=args.seed,
            max_tokens=args.max_tokens,
            experiment_name=args.experiment_name,
            evaluate_func_map={mid: evaluator for mid in model_pool},
            config_library_override=agent_config_library,
            progress_path=str(out / "ecotune_offline_progress.jsonl"),
        )
        print(f"[EcoTune] selected {eco_best_config.config_id}", flush=True)
        if use_mini_batch_replay:
            rows, tokens, elapsed = _eval_many_mini_batch(
                problems=test_problems,
                config=eco_best_config,
                n_samples=args.n_samples_online,
                label="EcoTune",
                checkpoint_path=out / "ecotune_progress.jsonl",
            )
        else:
            rows, tokens, elapsed = _eval_many(
                problems=test_problems,
                config=eco_best_config,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label="EcoTune",
                checkpoint_path=out / "ecotune_progress.jsonl",
            )
        results["methods"]["EcoTune"] = {
            "pass_at_1": _mean_pass(rows),
            "tokens": tokens,
            **_aggregate_cost_fields(rows),
            "time_s": elapsed,
            "test_results": rows,
            "selected_config_id": eco_best_config.config_id,
            "offline_metadata": eco_metadata,
        }

    if not args.skip_promisetune:
        print("[PromiseTune] start", flush=True)
        # Single-model, same reasoning as EcoTune above.
        agent_config_library = build_agent_config_library(
            model_ids=[args.model_id],
            sampling_ids=[args.default_sampling_id],
        )
        force_config_id = os.environ.get("COMPAS_PROMISETUNE_FORCE_CONFIG_ID", "").strip()
        if force_config_id:
            # Skip the offline search entirely and go straight to online
            # replay with an already-known-good config -- used when the
            # search's real (agent-session) token spend has already blown
            # past its intended budget by orders of magnitude (mini-swe-agent's
            # own cost tracker silently reported near-zero tokens for every
            # call, so the budget stopper never fired) and further search is
            # not worth any more real spend.
            #
            # Reconstruct directly from the config_id string rather than
            # searching agent_config_library: that library is built with
            # only ONE sampling_id (args.default_sampling_id), so a real
            # PromiseTune-discovered config (whatever sampling values its
            # own search landed on) is never actually in it -- searching it
            # always raises, before spending anything, but never works.
            parts = force_config_id.split("__")
            if len(parts) < 4:
                raise ValueError(
                    f"COMPAS_PROMISETUNE_FORCE_CONFIG_ID={force_config_id!r} does not "
                    "look like a config_id (expected at least model__template__strategy__sampling)"
                )
            force_model_id, force_template_id, force_strategy_id, force_sampling_id = parts[:4]
            instruction_text = AGENT_INSTRUCTION_VARIANTS.get(force_template_id)
            if instruction_text is None:
                raise ValueError(
                    f"COMPAS_PROMISETUNE_FORCE_CONFIG_ID={force_config_id!r}: template_id "
                    f"{force_template_id!r} not found in AGENT_INSTRUCTION_VARIANTS "
                    f"({sorted(AGENT_INSTRUCTION_VARIANTS.keys())})"
                )
            pt_selected_config = PipelineConfig(
                model_id=force_model_id,
                template_id=force_template_id,
                strategy_id=force_strategy_id,
                sampling_id=force_sampling_id,
                instruction_prefix=instruction_text,
            )
            if pt_selected_config.config_id != force_config_id:
                raise ValueError(
                    f"COMPAS_PROMISETUNE_FORCE_CONFIG_ID={force_config_id!r} does not "
                    f"round-trip: reconstructed config_id is "
                    f"{pt_selected_config.config_id!r} -- AGENT_INSTRUCTION_VARIANTS"
                    f"[{force_template_id!r}] text has likely changed since this config "
                    "was recorded. Refusing to guess; fix the mismatch before proceeding."
                )
            print(
                f"[PromiseTune] forced config (offline search skipped): "
                f"{pt_selected_config.config_id}",
                flush=True,
            )
            pt_metadata = {"forced_config_id": force_config_id, "offline_search_skipped": True}
        else:
            pareto_front, pt_metadata = promisetune_offline(
                problems=compas_train_problems,
                model_id=args.model_id,
                evaluate_func=evaluator,
                n_samples=args.n_samples,
                budget=args.promisetune_budget,
                seed=args.seed,
                max_tokens=args.max_tokens,
                experiment_name=args.experiment_name,
                config_library_override=agent_config_library,
                instruction_lookup=AGENT_INSTRUCTION_VARIANTS,
                progress_path=str(out / "promisetune_offline_progress.jsonl"),
            )
            pt_selected_config = promisetune_online(pareto_front, alpha=0.5)
            print(f"[PromiseTune] selected {pt_selected_config.config_id}", flush=True)
        if use_mini_batch_replay:
            rows, tokens, elapsed = _eval_many_mini_batch(
                problems=test_problems,
                config=pt_selected_config,
                n_samples=args.n_samples_online,
                label="PromiseTune",
                checkpoint_path=out / "promisetune_progress.jsonl",
            )
        else:
            rows, tokens, elapsed = _eval_many(
                problems=test_problems,
                config=pt_selected_config,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label="PromiseTune",
                checkpoint_path=out / "promisetune_progress.jsonl",
            )
        results["methods"]["PromiseTune"] = {
            "pass_at_1": _mean_pass(rows),
            "tokens": tokens,
            **_aggregate_cost_fields(rows),
            "time_s": elapsed,
            "test_results": rows,
            "selected_config_id": pt_selected_config.config_id,
            "offline_metadata": pt_metadata,
        }

    if not args.skip_routellm:
        if len(model_pool) < 2:
            print(
                "[RouteLLM] skipped: needs at least 2 models in --model-pool "
                f"(got {model_pool})",
                flush=True,
            )
        else:
            print("[RouteLLM] start", flush=True)
            small_model_id, large_model_id = model_pool[0], model_pool[-1]
            embedding_model = EmbeddingModel()

            def _embed(problem: CodeProblem):
                return embedding_model.embed_problem(
                    problem.prompt, problem.signature or "", dataset="swebench"
                )

            routing_data, route_metadata = routellm_offline(
                problems=compas_train_problems,
                small_model_id=small_model_id,
                large_model_id=large_model_id,
                embedding_func=_embed,
                evaluate_func=evaluator,
                n_samples=args.n_samples,
                seed=args.seed,
                template_id="zero_shot",
                strategy_id="single_pass",
                sampling_id=args.default_sampling_id,
                progress_path=str(out / "routellm_offline_progress.jsonl"),
            )
            print(
                f"[RouteLLM] routing index built: {route_metadata['n_small']} SMALL "
                f"({small_model_id}), {route_metadata['n_large']} LARGE ({large_model_id})",
                flush=True,
            )

            def _select_config(problem: CodeProblem) -> PipelineConfig:
                _, config = routellm_online(problem, routing_data, _embed)
                return config

            rows, tokens, elapsed = _eval_many_routed_by_config(
                problems=test_problems,
                config_selector=_select_config,
                evaluator=evaluator,
                n_samples=args.n_samples_online,
                label="RouteLLM",
                checkpoint_path=out / "routellm_progress.jsonl",
            )
            results["methods"]["RouteLLM"] = {
                "pass_at_1": _mean_pass(rows),
                "tokens": tokens + route_metadata["offline_tokens"],
                **_aggregate_cost_fields(rows),
                "time_s": elapsed,
                "test_results": rows,
                "small_model_id": small_model_id,
                "large_model_id": large_model_id,
                "offline_metadata": route_metadata,
            }

    (out / "lcb_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved results: {out / 'lcb_results.json'}", flush=True)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run COMPAS over a SWE-bench agent backend.")
    p.add_argument("--agent-backend", choices=["dry-run", "mini-swe-agent"], default="dry-run")
    p.add_argument("--swebench-dataset", default="princeton-nlp/SWE-bench_Lite")
    p.add_argument("--swebench-split", default="test")
    p.add_argument("--start-rank", type=int, default=0)
    p.add_argument("--swebench-sample-mode", choices=["easy", "random"], default="easy")
    p.add_argument("--n-train", type=int, default=10)
    p.add_argument("--n-test", type=int, default=20)
    p.add_argument("--train-ids-file", default="")
    p.add_argument("--test-ids-file", default="")
    p.add_argument("--model-id", default="deepseek-v4-pro")
    p.add_argument("--model-pool", default="deepseek-v4-pro")
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--n-samples-online", type=int, default=1)
    p.add_argument("--default-sampling-id", default="t0.0_p0.55_f0.0")
    p.add_argument("--max-tokens", type=int, default=1000000)
    p.add_argument("--model-probe-budget-ratio", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results/agent_compas")
    p.add_argument("--experiment-name", default="agent_compas")
    p.add_argument("--skip-compas", action="store_true")
    p.add_argument("--skip-ecotune", action="store_true")
    p.add_argument("--skip-promisetune", action="store_true")
    p.add_argument("--skip-routellm", action="store_true")
    p.add_argument("--promisetune-budget", type=int, default=200)
    p.add_argument("--skip-default-replay", action="store_true")
    p.add_argument(
        "--run",
        default=None,
        help=(
            "Comma-separated positive list of methods to run, e.g. "
            "'promisetune' or 'compas,default'. Choose from: default, compas, "
            "ecotune, promisetune, routellm. When set, every method NOT named "
            "here is skipped automatically -- overrides any --skip-* flags, "
            "so you never have to enumerate what you don't want."
        ),
    )
    p.add_argument("--default-replay-jsonl", default="")
    p.add_argument("--route-by-group", dest="route_by_group", action="store_true")
    p.add_argument("--no-route-by-group", dest="route_by_group", action="store_false")
    p.set_defaults(route_by_group=True)
    p.add_argument(
        "--compas-train-filter",
        default=os.environ.get("SWEBENCH_COMPAS_TRAIN_FILTER", "none"),
    )
    p.add_argument(
        "--compas-train-default-jsonl",
        default=os.environ.get("SWEBENCH_COMPAS_TRAIN_DEFAULT_JSONL", ""),
    )
    p.add_argument(
        "--compas-search-pool-size",
        type=int,
        default=int(os.environ.get("SWEBENCH_COMPAS_SEARCH_POOL_SIZE", "0")),
        help="Optional search-pool size loaded from SWE-bench excluding final test ids.",
    )
    p.add_argument(
        "--compas-search-pool-start-rank",
        type=int,
        default=int(os.environ.get("SWEBENCH_COMPAS_SEARCH_POOL_START_RANK", "0")),
        help="Start offset for the optional COMPAS search pool.",
    )
    p.add_argument("--compas-grouping", choices=["global", "difficulty"], default="global")
    p.add_argument(
        "--compas-target-difficulty",
        choices=["", "Easy", "Medium", "Hard"],
        default=os.environ.get("SWEBENCH_COMPAS_TARGET_DIFFICULTY", ""),
        help="Optional single difficulty bucket to search in this job.",
    )
    p.add_argument("--phase2-ablate", default="", choices=[""] + sorted(VALID_COMPONENTS))
    p.add_argument("--phase2-mini-batch-size", type=int, default=3)
    p.add_argument("--phase2-gate-batch-size", type=int, default=3)
    p.add_argument("--phase2-gate-min-extra-solved", type=int, default=1)
    # Real measured SWE-bench agent evaluations run 400K-900K tokens per
    # problem (mini-swe-agent trajectories), not the LCB-scale 1000 this
    # defaulted to -- that ~400-900x understatement fed straight into the
    # budget-cap/safe-batch-shrink math and let batches through far too big
    # for the real cost, which is what let a single Hard-difficulty group
    # blow past its 250,000-token budget by 3.4x (852,789 tokens, job
    # 35409519) before the safety shrink ever got a chance to engage.
    p.add_argument("--phase2-avg-tokens-per-eval", type=int, default=600_000)
    # Half of the LCB default (8) -- SWE-bench agent evaluations cost ~500x
    # more per problem than LCB's, so the mandatory seed-baseline + gate-check
    # full-pool sweep needs a smaller ceiling here to stay affordable.
    p.add_argument("--phase2-max-batch-total", type=int, default=4)
    p.add_argument("--phase2-history-pack-path", default="")
    p.add_argument(
        "--phase2-history-setup-key",
        default=os.environ.get("COMPAS_PHASE2_HISTORY_SETUP_KEY", ""),
        help="Optional exact setup key required for reading reusable phase-2 failure history.",
    )
    p.add_argument(
        "--allow-train-test-overlap",
        action="store_true",
        default=os.environ.get("SWEBENCH_COMPAS_ALLOW_TRAIN_TEST_OVERLAP", "0") == "1",
        help="Deliberately allow train_ids_file/test_ids_file overlap — only for "
        "oracle-solvability probes (train==test on purpose). Never set this for "
        "a real search/held-out-test run.",
    )
    return p


if __name__ == "__main__":
    run_agent_compas(build_parser().parse_args())
