"""Full LiveCodeBench effectiveness workflow: COMPAS + baselines with shared token budget.

Follows research plan:
- Offline: All methods share token budget B_train (per family)
- Online: Evaluate selected configs on test problems (always n=10 samples for fair comparison)
- Metrics: pass@1/pass@5/pass@10/avg@8, tokens, LLM calls, runtime (offline and online)
"""

import json
import os
import random
import re
import sys
import time
import gc
import textwrap
from collections import Counter
from typing import Callable, Optional

import numpy as np

from src.config import PipelineConfig, MODEL_REGISTRY
from src.data import CodeProblem, load_livecodebench_functional, load_livecodebench_all, load_mbpp_few_shot_examples
from src.features import EmbeddingModel
from src.compas_router import load_compas_router
from src.metrics import (
    attach_protocol_v2_metrics,
    infer_n_passed as _infer_n_passed_shared,
)
from scripts.baselines_promisetune import promisetune_offline, promisetune_online
from scripts.baselines_ecotune import ecotune_offline
from scripts.baselines_routellm import routellm_offline, routellm_online
from src.failure_log import append_compile_failure

_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}


def _build_price_cost_scaler(
    base_model_id: str,
    target_model_id: str,
) -> tuple[Optional[Callable[[int, int], int]], Optional[dict[str, float]]]:
    """Return input/output-aware price normalizer (target cost in base-model units)."""
    base_info = MODEL_REGISTRY[base_model_id]
    target_info = MODEL_REGISTRY[target_model_id]

    if (
        base_info.api_input_price_per_1m is None
        or base_info.api_output_price_per_1m is None
        or target_info.api_input_price_per_1m is None
        or target_info.api_output_price_per_1m is None
    ):
        return None, None

    input_ratio = target_info.api_input_price_per_1m / base_info.api_input_price_per_1m
    output_ratio = target_info.api_output_price_per_1m / base_info.api_output_price_per_1m

    def _scale(tokens_in: int, tokens_out: int) -> int:
        return int(tokens_in * input_ratio + tokens_out * output_ratio)

    return _scale, {
        "input_ratio": float(input_ratio),
        "output_ratio": float(output_ratio),
        "base_input_price_per_1m": float(base_info.api_input_price_per_1m),
        "base_output_price_per_1m": float(base_info.api_output_price_per_1m),
        "target_input_price_per_1m": float(target_info.api_input_price_per_1m),
        "target_output_price_per_1m": float(target_info.api_output_price_per_1m),
    }


def _resolve_cost_normalization_for_target(
    base_model_id: str,
    target_model_id: str,
    requested_mode: str,
    explicit_multiplier: float = 0.0,
) -> dict:
    """Resolve cost normalization settings for one target model."""
    if target_model_id == base_model_id:
        return {
            "mode": "none",
            "cost_multiplier": 1.0,
            "cost_scaler": None,
            "price_ratio_meta": None,
        }

    if requested_mode in {"auto", "price_ratio"}:
        scaler, meta = _build_price_cost_scaler(base_model_id, target_model_id)
        if scaler is not None:
            return {
                "mode": "price_ratio",
                "cost_multiplier": 1.0,
                "cost_scaler": scaler,
                "price_ratio_meta": meta,
            }
        if requested_mode == "price_ratio":
            raise ValueError(
                "price_ratio requested but pricing metadata is missing for one or both models "
                f"({base_model_id}, {target_model_id})"
            )

    if requested_mode == "none":
        return {
            "mode": "none",
            "cost_multiplier": 1.0,
            "cost_scaler": None,
            "price_ratio_meta": None,
        }

    # param_ratio fallback (requested explicitly or via auto fallback)
    multiplier = explicit_multiplier
    if multiplier <= 0.0:
        multiplier = (
            MODEL_REGISTRY[target_model_id].param_size_b
            / MODEL_REGISTRY[base_model_id].param_size_b
        )
    return {
        "mode": "param_ratio",
        "cost_multiplier": float(multiplier),
        "cost_scaler": None,
        "price_ratio_meta": None,
    }


def _make_eval_fn(
    backend,
    model_id,
    few_shot_examples,
    dataset,
    experiment_name,
    count_cached_tokens: bool = True,
    cost_multiplier: float = 1.0,
    cost_scaler: Optional[Callable[[int, int], int]] = None,
    return_failure_trace: bool = False,
):
    """Create an evaluation function that shares a pre-loaded model backend.

    All methods share the same experiment_name so the evaluation cache is shared.
    When a cache hit occurs, the recorded costs (tokens, runtime) are still
    returned, and callers accumulate them into their budget counters — simulating
    re-evaluation without redundant LLM calls.

    cost_multiplier: scalar applied to total tokens if cost_scaler is not set.
    cost_scaler: optional input/output-aware cost scaler. Receives
        (tokens_in_total, tokens_out_total), returns normalized cost units.
    return_failure_trace: when True, append a sixth return value (dict) with
        best-effort failure context for reflective methods (e.g., COMPAS phase-2).

    Return shape: (pass_at_1, scaled_cost, num_calls, time_gen, compile_errors)
    [+ trace dict if return_failure_trace] + (tokens_in, tokens_out). The
    tokens_in/tokens_out pair is always the last two elements so it never
    shifts the trace dict's position (index 5, when present) -- callers that
    read trace by fixed position (compas_phase2.py, compas_offline_runner.py)
    rely on that staying stable.
    """
    from src.generate import generate_code
    from src.evaluate import batch_evaluate_direct, batch_evaluate_livecodebench
    from src.utils import compile_check
    failure_log_path = os.path.join(
        os.path.dirname(dataset.dataset_path),
        "compile_failures.jsonl",
    )
    max_retries = 2
    retry_backoff_s = 1.5
    max_retries_env = os.environ.get("COMPAS_EVAL_MAX_RETRIES", "").strip()
    retry_backoff_env = os.environ.get("COMPAS_EVAL_RETRY_BACKOFF_S", "").strip()
    if max_retries_env:
        try:
            parsed = int(max_retries_env)
            if parsed >= 0:
                max_retries = parsed
        except ValueError:
            pass
    if retry_backoff_env:
        try:
            parsed = float(retry_backoff_env)
            if parsed >= 0.0:
                retry_backoff_s = parsed
        except ValueError:
            pass
    max_attempts = max_retries + 1
    strict_infra = bool(os.environ.get("COMPAS_EVAL_STRICT_INFRA", "").strip())

    def _combine_starter_code(problem, generated_code):
        """Combine function signature with generated code for functional problems."""
        if not problem.signature:
            return generated_code

        stripped = generated_code.strip()
        if stripped.startswith("def ") or stripped.startswith("class "):
            return stripped

        starter = problem.signature.strip().rstrip(":")
        if not starter.startswith("def "):
            return stripped

        body = textwrap.dedent(stripped).strip("\n") or "pass"

        if problem.starter_code and "class Solution" in problem.starter_code and "(self" in starter:
            method_body = "\n".join(
                ("        " + line) if line.strip() else "" for line in body.split("\n")
            )
            return f"class Solution:\n    {starter}:\n{method_body}"

        function_body = "\n".join(
            ("    " + line) if line.strip() else "" for line in body.split("\n")
        )
        return f"{starter}:\n{function_body}"

    def evaluate_fn(problem, config, n_samples):
        requested_n_samples = max(1, int(n_samples))
        effective_n_samples = requested_n_samples
        token_count_multiplier = 1
        temp0_single_sample_mode = False
        try:
            temperature = float(config.sampling_params.temperature)
        except Exception:
            temperature = None
        if (
            requested_n_samples > 1
            and temperature is not None
            and abs(temperature) < 1e-12
        ):
            # Deterministic decoding: generate once, but charge token cost as if we
            # had generated all requested samples for fair method comparison.
            effective_n_samples = 1
            token_count_multiplier = requested_n_samples
            temp0_single_sample_mode = True

        short_cfg = "__".join(config.config_id.split("__")[1:])

        def _build_trace(
            generated_code: str,
            error_msg: str,
            compile_errors_count: int,
            from_cache: bool,
            failure_detail: Optional[dict] = None,
        ) -> dict:
            detail = failure_detail or {}
            return {
                "generated_code": (generated_code or "")[:1200],
                "error_msg": (error_msg or "")[:300],
                "compile_errors": int(compile_errors_count),
                "from_cache": bool(from_cache),
                "fail_code": str(detail.get("fail_code") or ""),
                "fail_kind": str(detail.get("fail_kind") or ""),
                "fail_case_idx": detail.get("fail_case_idx"),
                "fail_input_snippet": str(detail.get("fail_input_snippet") or "")[:140],
                "expected_snippet": str(detail.get("expected_snippet") or "")[:180],
                "predicted_snippet": str(detail.get("predicted_snippet") or "")[:180],
                "exception_type": str(detail.get("exception_type") or "")[:80],
                "exception_msg": str(detail.get("exception_msg") or "")[:180],
            }

        cache_disabled = bool(os.environ.get("COMPAS_DISABLE_DATASET_CACHE", "").strip())
        # Check dataset cache (scoped by experiment_name)
        record = None
        if not cache_disabled:
            record = dataset.get_evaluation(
                problem_id=problem.problem_id,
                config_id=config.config_id,
                model_id=model_id,
                n_samples=requested_n_samples,
                experiment_name=experiment_name,
                dataset=problem.dataset,
            )
        if record:
            raw_in = record.tokens_in_total if count_cached_tokens else 0
            raw_out = record.tokens_out_total if count_cached_tokens else 0
            raw_cost = raw_in + raw_out
            if cost_scaler is not None:
                scaled_cost = int(cost_scaler(raw_in, raw_out) * token_count_multiplier)
                scale_suffix = f" (io-scaled→{scaled_cost:,})"
            else:
                scaled_cost = int(raw_cost * token_count_multiplier * cost_multiplier)
                scale_suffix = (
                    f" (×{cost_multiplier:.2f}→{scaled_cost:,})"
                    if cost_multiplier != 1.0
                    else ""
                )
            if temp0_single_sample_mode:
                scale_suffix += f" (temp0 cost×{token_count_multiplier})"
            print(
                f"  [reuse] {problem.problem_id} {short_cfg} cost={raw_cost:,}"
                + scale_suffix,
                flush=True,
            )
            base = (
                record.pass_at_1,
                scaled_cost,
                record.num_calls_total,
                float(record.time_generation_s or 0.0),
                record.compile_errors,
            )
            # tokens_in/tokens_out are always appended AFTER the optional trace
            # element (not inserted before it) so result[5] stays the trace dict
            # whenever return_failure_trace=True -- compas_phase2.py/
            # compas_offline_runner.py read result[5] by fixed position and
            # would silently lose the trace if anything were inserted ahead of it.
            io_tokens = (int(raw_in), int(raw_out))
            if return_failure_trace:
                n_total_cached = int(record.n_total or requested_n_samples or 1)
                n_passed_cached = int(record.n_passed or 0)
                cached_err = (
                    f"cached_record pass={record.pass_at_1:.3f} "
                    f"n_passed={n_passed_cached}/{n_total_cached} "
                    f"compile_errors={int(record.compile_errors or 0)}"
                )
                return base + (
                    _build_trace(
                        generated_code="",
                        error_msg=cached_err,
                        compile_errors_count=int(record.compile_errors or 0),
                        from_cache=True,
                    ),
                ) + io_tokens
            return base + io_tokens

        # Generate code samples
        samples = []
        total_tokens_in = 0
        total_tokens_out = 0
        total_llm_calls = 0
        total_generation_time = 0.0
        total_energy_J: Optional[float] = None
        compile_errors = 0
        infra_failures = 0
        first_sample_code = ""
        first_failure_msg = ""

        for sample_index in range(effective_n_samples):
            attempts = 0
            last_exception: Optional[Exception] = None
            sample_succeeded = False
            while attempts < max_attempts:
                attempts += 1
                try:
                    t0 = time.time()
                    result = generate_code(
                        problem=problem,
                        config=config,
                        backend=backend,
                        few_shot_examples=few_shot_examples,
                    )
                    t1 = time.time()

                    # Combine starter_code with generated code for functional problems
                    complete_code = _combine_starter_code(problem, result.final_code)
                    samples.append(complete_code)
                    if not first_sample_code and complete_code:
                        first_sample_code = complete_code
                    total_tokens_in += result.total_tokens_in
                    total_tokens_out += result.total_tokens_out
                    total_llm_calls += result.num_calls
                    total_generation_time += (t1 - t0)
                    if result.energy_J_total is not None:
                        total_energy_J = (total_energy_J or 0.0) + result.energy_J_total

                    # Check compile on complete code
                    if not compile_check(complete_code):
                        compile_errors += 1
                        if not first_failure_msg:
                            first_failure_msg = "syntax_error"
                        append_compile_failure(
                            failure_log_path,
                            problem_id=problem.problem_id,
                            config_id=config.config_id,
                            model_id=model_id,
                            dataset=problem.dataset,
                            split=problem.split,
                            sample_index=sample_index,
                            extracted_code=result.final_code,
                            combined_code=complete_code,
                        )

                    if attempts > 1:
                        print(
                            f"[retry-ok] {problem.problem_id} {short_cfg} "
                            f"sample={sample_index} attempt={attempts}/{max_attempts}",
                            flush=True,
                        )
                    sample_succeeded = True
                    break
                except Exception as e:
                    last_exception = e
                    err_str = str(e).replace("\n", " ").strip()
                    print(
                        f"[retry] {problem.problem_id} {short_cfg} sample={sample_index} "
                        f"attempt={attempts}/{max_attempts} type={type(e).__name__} "
                        f"err={err_str[:220]}",
                        flush=True,
                    )
                    if attempts >= max_attempts:
                        break
                    if retry_backoff_s > 0.0:
                        time.sleep(retry_backoff_s * attempts)

            if sample_succeeded:
                continue

            samples.append("")
            compile_errors += 1
            infra_failures += 1
            err_type = type(last_exception).__name__ if last_exception is not None else "UnknownError"
            err_text = str(last_exception).replace("\n", " ").strip() if last_exception is not None else ""
            infra_msg = (
                "infra_failure_after_retries "
                f"attempts={attempts}/{max_attempts} type={err_type} err={err_text[:220]}"
            )
            if not first_failure_msg:
                first_failure_msg = infra_msg
            append_compile_failure(
                failure_log_path,
                problem_id=problem.problem_id,
                config_id=config.config_id,
                model_id=model_id,
                dataset=problem.dataset,
                split=problem.split,
                sample_index=sample_index,
                extracted_code="",
                combined_code="",
                error_message=infra_msg,
            )
            print(
                f"[infra-fail] {problem.problem_id} {short_cfg} sample={sample_index} "
                f"attempts={attempts}/{max_attempts}",
                flush=True,
            )

        # Evaluate samples
        if problem.test_code:
            eval_result = batch_evaluate_direct(
                problem_id=problem.problem_id,
                code_samples=samples,
                test_code=problem.test_code,
                entry_point=problem.entry_point,
            )
        elif problem.public_test_cases:
            eval_result = batch_evaluate_livecodebench(
                problem_id=problem.problem_id,
                code_samples=samples,
                public_test_cases=problem.public_test_cases,
                entry_point=problem.entry_point,
                private_test_cases=problem.private_test_cases,
                fn_name=problem.lcb_func_name,
                max_test_cases=None,
                exact=True,
            )
        else:
            eval_result = {
                "pass@1": 0.0,
                "n_passed": 0,
                "n_total": effective_n_samples,
                "results": [False] * effective_n_samples,
            }

        if temp0_single_sample_mode:
            deterministic_pass = bool(float(eval_result.get("pass@1", 0.0)) > 0.0)
            sample_details = list(eval_result.get("sample_details") or [])
            eval_result = {
                "pass@1": 1.0 if deterministic_pass else 0.0,
                "n_passed": requested_n_samples if deterministic_pass else 0,
                "n_total": requested_n_samples,
                "results": [deterministic_pass] * requested_n_samples,
                "sample_details": sample_details,
            }

        # Save to dataset only when generation completed without infra/API failures.
        # This keeps cache records clean and avoids replaying partially failed rows.
        if infra_failures == 0:
            dataset.save_from_evaluation(
                problem=problem,
                config=config,
                n_samples=requested_n_samples,
                eval_result=eval_result,
                tokens_in_total=total_tokens_in,
                tokens_out_total=total_tokens_out,
                num_calls_total=total_llm_calls,
                time_generation_s=total_generation_time,
                compile_errors=compile_errors,
                experiment_name=experiment_name,
                energy_J_total=total_energy_J,
            )
        else:
            print(
                f"  [skip-save] {problem.problem_id} {short_cfg} "
                f"infra_failures={infra_failures}/{requested_n_samples}",
                flush=True,
            )

        pass_at_1 = eval_result["pass@1"]
        tokens_total = total_tokens_in + total_tokens_out
        n_total_eval = int(eval_result.get("n_total", requested_n_samples) or requested_n_samples or 1)
        n_passed_eval = int(eval_result.get("n_passed", 0) or 0)
        if not first_failure_msg and pass_at_1 < 1.0:
            if compile_errors > 0:
                first_failure_msg = f"compile_errors={compile_errors}/{n_total_eval}"
            else:
                first_failure_msg = f"tests_failed n_passed={n_passed_eval}/{n_total_eval}"
        if cost_scaler is not None:
            scaled_cost = int(cost_scaler(total_tokens_in, total_tokens_out) * token_count_multiplier)
            scale_suffix = f" (io-scaled→{scaled_cost:,})"
        else:
            scaled_cost = int(tokens_total * token_count_multiplier * cost_multiplier)
            scale_suffix = (
                f" (×{cost_multiplier:.2f}→{scaled_cost:,})"
                if cost_multiplier != 1.0
                else ""
            )
        if temp0_single_sample_mode:
            scale_suffix += f" (temp0 cost×{token_count_multiplier})"
        print(
            f"  [save] {problem.problem_id} {short_cfg} pass={pass_at_1:.3f} cost={tokens_total:,}"
            + scale_suffix,
            flush=True,
        )
        if infra_failures > 0:
            print(
                f"  [infra-summary] {problem.problem_id} {short_cfg} "
                f"infra_failures={infra_failures}/{requested_n_samples} tokens={tokens_total:,} "
                f"calls={total_llm_calls}",
                flush=True,
            )
            if strict_infra:
                raise RuntimeError(
                    f"[INFRA_EVAL_ABORT] {problem.problem_id} {short_cfg} "
                    f"infra_failures={infra_failures}/{requested_n_samples}"
                )
        base = (pass_at_1, scaled_cost, total_llm_calls, total_generation_time, compile_errors)
        io_tokens = (int(total_tokens_in), int(total_tokens_out))
        if return_failure_trace:
            first_failure_detail = None
            sample_details = list(eval_result.get("sample_details") or [])
            results = list(eval_result.get("results") or [])
            for idx, detail in enumerate(sample_details):
                passed = bool(results[idx]) if idx < len(results) else False
                if not passed:
                    first_failure_detail = detail or {}
                    break
            if pass_at_1 < 1.0:
                synthesized = dict(first_failure_detail or {})
                synthesized.setdefault("fail_code", "UNKNOWN_FAIL")
                synthesized.setdefault("fail_kind", "unknown")
                if synthesized.get("fail_case_idx") is None:
                    synthesized["fail_case_idx"] = -1
                if not str(synthesized.get("fail_input_snippet") or "").strip():
                    synthesized["fail_input_snippet"] = ""
                if not any(
                    str(synthesized.get(k) or "").strip()
                    for k in (
                        "fail_input_snippet",
                        "expected_snippet",
                        "predicted_snippet",
                        "exception_type",
                        "exception_msg",
                    )
                ):
                    synthesized["exception_msg"] = str(first_failure_msg or "tests_failed")[:180]
                first_failure_detail = synthesized
            return base + (
                _build_trace(
                    generated_code=first_sample_code,
                    error_msg=first_failure_msg,
                    compile_errors_count=compile_errors,
                    from_cache=False,
                    failure_detail=first_failure_detail,
                ),
            ) + io_tokens
        return base + io_tokens

    return evaluate_fn


def _cached_offline_progress(
    dataset,
    *,
    experiment_name: str,
    problem_ids: Optional[set[str]] = None,
    n_samples: Optional[int] = None,
) -> dict:
    """Summarize cached offline evaluations for cache reuse reporting."""
    tokens_total = 0
    records = 0
    unique_configs: set[str] = set()
    split_counts: Counter[str] = Counter()

    for record in dataset.load_all_records():
        if record.experiment_name != experiment_name:
            continue
        if n_samples is not None and record.n_samples != n_samples:
            continue
        if problem_ids is not None and record.problem_id not in problem_ids:
            continue

        records += 1
        tokens_total += int(record.tokens_total)
        unique_configs.add(record.config_id)
        split_counts[str(record.split)] += 1

    return {
        "tokens_total": tokens_total,
        "records": records,
        "unique_configs": len(unique_configs),
        "split_counts": dict(split_counts),
    }


def _release_backend(backend_name: str, backend):
    """Release one model backend and free GPU cache."""
    if backend is None:
        return None
    print(f"Releasing {backend_name} backend from GPU memory...")
    sys.stdout.flush()
    try:
        if hasattr(backend, "model"):
            backend.model = None
        if hasattr(backend, "tokenizer"):
            backend.tokenizer = None
    except Exception:
        pass
    del backend
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return None


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in _TRUTHY_ENV_VALUES


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "_", str(value or "").strip().lower())


def _derive_test_problem_meta(test_problems: list[CodeProblem]) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    for problem in test_problems:
        pid = str(problem.problem_id or "")
        if not pid:
            continue
        diff = str(problem.difficulty or "Medium")
        if diff not in {"Easy", "Medium", "Hard"}:
            diff = "Medium"
        tt = str(problem.test_type or "").strip().lower()
        if tt not in {"functional", "stdin"}:
            tt = "functional" if problem.starter_code else "stdin"
        meta[pid] = {"difficulty": diff, "test_type": tt}
    return meta


def _merge_known_good_candidates(payload: dict, *, model_id: str, output_path: str) -> None:
    """Fold manually-curated known-good candidates (e.g. a baseline method's
    real winning config, with genuine per-problem training-pool evidence)
    into an auto-refreshed history pack, and re-persist the merged file.

    Auto-refresh (`build_pack`) only ever sees the *test* set's own cached
    outcomes, so it can never carry concrete evidence from another method's
    training-pool search. This gives that a permanent, durable path in --
    every future auto-refresh keeps re-including it, instead of a one-off
    manual file edit that the next `build_pack` call would silently
    overwrite. The candidates file, if present, is expected to look like
    `{source_kind: {group_id: [row, ...]}}` (see `extract_baseline_candidates.py`).
    """
    family = model_id.split("-")[0]
    known_good_path = os.path.join("results", "seed_history", f"known_good_candidates_{family}.json")
    if not os.path.isfile(known_good_path):
        return
    try:
        with open(known_good_path, "r", encoding="utf-8") as fh:
            known_good = json.load(fh)
    except Exception as exc:
        print(f"[Phase2-history] WARNING: failed to load {known_good_path}: {exc}", flush=True)
        return
    by_group = payload.setdefault("by_group", {})
    added = 0
    for source_kind, group_rows in known_good.items():
        if not isinstance(group_rows, dict):
            continue
        for group_id, rows in group_rows.items():
            if not isinstance(rows, list):
                continue
            by_group.setdefault(group_id, []).extend(rows)
            added += len(rows)
    if added:
        print(
            f"[Phase2-history] merged {added} known-good candidate rows from "
            f"{known_good_path} into the auto-refreshed pack",
            flush=True,
        )
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)


def _auto_refresh_phase2_history_pack(
    *,
    model_id: str,
    test_version: str,
    train_problem_meta: dict[str, dict[str, str]],
    dataset_glob: str = "results/**/*eval_dataset.jsonl",
    prompt_glob: str = "results/**/compas_offline/*.json",
    top_k: int = 5,
    extra_model_ids: Optional[list[str]] = None,
) -> tuple[Optional[str], Optional[dict]]:
    from scripts.build_compas_phase2_history_pack import build_pack, validate_pack_payload

    fallback_path = "results/seed_history/phase2_history_pack.json"
    all_model_ids = [model_id] + [
        m for m in (extra_model_ids or []) if m and m != model_id
    ]
    output_path = os.path.join(
        "results",
        "seed_history",
        f"phase2_history_pack_{'_'.join(_slug(m) for m in all_model_ids)}_{_slug(test_version)}.json",
    )
    expected_groups = {
        f"difficulty_{meta['difficulty']}__type_{meta['test_type']}"
        for meta in train_problem_meta.values()
        if isinstance(meta, dict)
    }

    merged_by_group: dict[str, list[dict]] = {}
    for mid in all_model_ids:
        per_model_path = os.path.join(
            "results", "seed_history", f"phase2_history_pack_{_slug(mid)}_{_slug(test_version)}.json",
        )
        payload = build_pack(
            dataset_path="",
            dataset_glob=dataset_glob,
            output_path=per_model_path,
            model_id=mid,
            top_k=top_k,
            prompt_glob=prompt_glob,
            target_problem_ids=set(train_problem_meta.keys()),
            target_problem_meta=train_problem_meta,
            source_split_label=test_version,
        )
        _merge_known_good_candidates(payload, model_id=mid, output_path=per_model_path)
        for gid, rows in (payload.get("by_group") or {}).items():
            merged_by_group.setdefault(gid, [])
            merged_by_group[gid].extend(rows if isinstance(rows, list) else [])

    merged_payload = {"by_group": merged_by_group}
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(merged_payload, fh, indent=2)

    summary = validate_pack_payload(merged_payload, expected_groups=expected_groups)
    if int(summary.get("total_rows", 0) or 0) == 0 and os.path.exists(fallback_path):
        print(
            "[Phase2-history] auto-refresh produced 0 rows; "
            f"using seeded fallback pack instead: {fallback_path}",
            flush=True,
        )
        try:
            with open(fallback_path, "r", encoding="utf-8") as fh:
                fallback_payload = json.load(fh)
            fallback_summary = validate_pack_payload(fallback_payload, expected_groups=expected_groups)
            fallback_summary["auto_refresh_empty_rows"] = True
            fallback_summary["auto_refresh_empty_summary"] = summary
            return fallback_path, fallback_summary
        except Exception as exc:
            summary["fallback_validation_error"] = str(exc)
            return fallback_path, summary
    return output_path, summary


def _maybe_reuse_compas_offline_artifacts(
    offline_dir: str,
    *,
    train_problems: list[CodeProblem],
    small_model_id: str,
    large_model_id: Optional[str],
    use_model_expansion: bool,
    n_samples: int,
    max_tokens: int,
    use_reported_design: bool,
) -> Optional[dict]:
    if not _env_flag("COMPAS_REUSE_OFFLINE"):
        return None

    metadata_file = os.path.join(offline_dir, "metadata.json")
    pareto_file = os.path.join(offline_dir, "pareto_fronts.json")
    if not (os.path.exists(metadata_file) and os.path.exists(pareto_file)):
        print(
            "  COMPAS_REUSE_OFFLINE=1 but COMPAS offline artifacts are incomplete; "
            "rerunning offline search."
        )
        return None

    with open(metadata_file, encoding="utf-8") as f:
        metadata = json.load(f)
    with open(pareto_file, encoding="utf-8") as f:
        json.load(f)

    # Backward-compatible field normalization for older offline metadata.
    meta_small_model_id = metadata.get("small_model_id") or metadata.get("base_model_id")
    meta_large_model_id = metadata.get("large_model_id")
    meta_use_model_expansion = metadata.get("use_model_expansion")
    if meta_use_model_expansion is None:
        meta_use_model_expansion = bool(metadata.get("phase3"))
    meta_n_samples = metadata.get("n_samples_all_fidelities")
    if meta_n_samples is None:
        meta_n_samples = metadata.get("n_samples")
    meta_reported_design = metadata.get("reported_design")
    if meta_reported_design is None:
        # Legacy metadata often has compas_version but not reported_design.
        meta_reported_design = str(metadata.get("compas_version") or "").lower() in {"v2", "v3"}

    mismatches = []
    expected_large = large_model_id if use_model_expansion else None
    train_problem_ids = [p.problem_id for p in train_problems]
    checks = [
        ("n_problems", metadata.get("n_problems"), len(train_problems)),
        ("train_problem_ids", metadata.get("train_problem_ids"), train_problem_ids),
        ("small_model_id", meta_small_model_id, small_model_id),
        ("large_model_id", meta_large_model_id, expected_large),
        ("use_model_expansion", bool(meta_use_model_expansion), bool(use_model_expansion)),
        ("n_samples_all_fidelities", meta_n_samples, n_samples),
        ("max_tokens", metadata.get("max_tokens"), max_tokens),
        ("reported_design", bool(meta_reported_design), bool(use_reported_design)),
    ]
    for field, actual, expected in checks:
        if actual != expected:
            mismatches.append(f"{field}={actual!r} (expected {expected!r})")

    if mismatches:
        print(
            "  Existing COMPAS offline artifacts do not match this run: "
            + "; ".join(mismatches)
        )
        print("  Rerunning offline search.")
        return None

    print(f"  Reusing existing COMPAS offline artifacts from {offline_dir}")
    return metadata


def _infer_n_passed(pass_at_1: float, n_total: int) -> int:
    """Infer integer successes from pass@1 and sample count."""
    return _infer_n_passed_shared(pass_at_1, n_total)


def _ensure_counts_and_pass_k(
    test_results: list[dict],
    n_samples_online: int,
) -> tuple[float, float, float, float]:
    """Attach protocol-v2 metrics and return mean pass@1/5/10 + avg@8."""
    return attach_protocol_v2_metrics(
        test_results,
        default_n_total=max(1, int(n_samples_online)),
        deterministic_repeats=10,
    )


def _save_hardware_info(output_dir: str) -> None:
    """Save reviewer-relevant GPU/CUDA information to hardware_info.json.

    Recorded fields:
        pytorch_version, cuda_version,
        gpu_count, gpu_0_name, gpu_0_memory_gb, gpu_0_compute_capability
    """
    info: dict = {}
    try:
        import torch
        info["pytorch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            info["gpu_0_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_0_memory_gb"] = round(props.total_memory / 1e9, 1)
            info["gpu_0_compute_capability"] = f"{props.major}.{props.minor}"
        else:
            info["gpu_available"] = False
    except Exception as e:
        info["hardware_query_error"] = str(e)

    path = os.path.join(output_dir, "hardware_info.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[INFO] Hardware info saved: {path}", flush=True)


def _initialize_shared_dataset_cache(dataset_path: str) -> str:
    from src.evaluation_dataset import EvaluationDataset, set_dataset

    cache_dataset_path = dataset_path
    cache_dataset_dir = os.path.dirname(cache_dataset_path)
    if cache_dataset_dir:
        os.makedirs(cache_dataset_dir, exist_ok=True)
    set_dataset(EvaluationDataset(cache_dataset_path))
    return cache_dataset_path


def _load_problem_splits(
    n_train: int,
    n_test: int,
    train_version: str,
    test_version: str,
    problem_type: str = "functional",
    seed: int = 42,
) -> tuple[list[CodeProblem], list[CodeProblem]]:
    _loader = load_livecodebench_all if problem_type == "all" else load_livecodebench_functional

    # Oracle solvability probe: when COMPAS_LCB_INCLUDE_IDS is set (a file path or
    # comma-separated ids), pin the split to exactly those problems as BOTH train
    # and test. This lets COMPAS search directly on a target set (e.g. the
    # default-failed problems) to measure whether they are solvable at all.
    # Diagnostic only (train==test => optimistic upper bound, not generalization).
    _include_raw = os.environ.get("COMPAS_LCB_INCLUDE_IDS", "").strip()
    if _include_raw:
        if os.path.isfile(_include_raw):
            with open(_include_raw) as _f:
                _ids = [ln.strip() for ln in _f if ln.strip()]
        else:
            _ids = [x.strip() for x in _include_raw.split(",") if x.strip()]
        _pool = _loader(test_version)
        _by_id = {p.problem_id: p for p in _pool}
        _picked = [_by_id[i] for i in _ids if i in _by_id]
        _missing = [i for i in _ids if i not in _by_id]
        if _missing:
            print(f"[LCB include-ids] {len(_missing)} ids not in {test_version} pool: {_missing[:5]}", flush=True)
        if not _picked:
            raise ValueError(f"COMPAS_LCB_INCLUDE_IDS matched 0 problems in {test_version}")
        print(f"[LCB include-ids] oracle solvability set: {len(_picked)} problems (train==test)", flush=True)
        return _picked, _picked

    random_pat = re.compile(r"^random(\d+)$")

    def _parse_random_split(version: str) -> int | None:
        m = random_pat.match(str(version).strip().lower())
        if not m:
            return None
        return int(m.group(1))

    def _stable_offset(tag: str) -> int:
        acc = 0
        for i, ch in enumerate(tag):
            acc += (i + 1) * ord(ch)
        return acc

    def _sample_by_difficulty(
        pool: list[CodeProblem],
        per_group: int,
        split_name: str,
        rng_seed: int,
        excluded_ids: Optional[set[str]] = None,
    ) -> list[CodeProblem]:
        excluded = excluded_ids or set()
        grouped: dict[str, list[CodeProblem]] = {"Easy": [], "Medium": [], "Hard": []}
        for p in pool:
            if p.problem_id in excluded:
                continue
            d = (p.difficulty or "").strip().capitalize()
            if d in grouped:
                grouped[d].append(p)
        out: list[CodeProblem] = []
        rng = random.Random(rng_seed)
        for d in ("Easy", "Medium", "Hard"):
            candidates = sorted(grouped[d], key=lambda x: x.problem_id)
            if len(candidates) < per_group:
                raise ValueError(
                    f"{split_name} requires {per_group} {d} problems, "
                    f"but only {len(candidates)} available."
                )
            out.extend(rng.sample(candidates, per_group))
        return out

    train_random_n = _parse_random_split(train_version)
    test_random_n = _parse_random_split(test_version)

    if train_random_n is not None or test_random_n is not None:
        # Random splits are sampled from the full release_v6 pool with deterministic seeds.
        base_pool = _loader("release_v6")
        train_problems: list[CodeProblem]
        test_problems: list[CodeProblem]

        if train_random_n is not None:
            train_problems = _sample_by_difficulty(
                base_pool,
                per_group=train_random_n,
                split_name=train_version,
                rng_seed=seed + _stable_offset(f"train:{train_version}:{problem_type}"),
            )
        else:
            train_problems = _loader(train_version)[:n_train]

        if test_random_n is not None:
            excluded_ids = {p.problem_id for p in train_problems} if train_random_n is not None else set()
            test_problems = _sample_by_difficulty(
                base_pool,
                per_group=test_random_n,
                split_name=test_version,
                rng_seed=seed + _stable_offset(f"test:{test_version}:{problem_type}"),
                excluded_ids=excluded_ids,
            )
        else:
            test_problems = _loader(test_version)[:n_test]

        return train_problems, test_problems

    train_problems = _loader(train_version)[:n_train]
    test_problems = _loader(test_version)[:n_test]
    return train_problems, test_problems


def _print_method_summary(results: dict, evaluation_mode: str) -> None:
    print("\n" + "=" * 80)
    print(f"Results Summary ({evaluation_mode})")
    print("=" * 80)
    for method_name, method_results in results.items():
        if method_results.get("skipped"):
            print(f"{method_name.upper()}: SKIPPED")
            continue
        print(f"\n{method_name.upper()}:")
        print(
            f"  Offline: {method_results.get('offline_time_s', 0):.1f}s, "
            f"{method_results.get('offline_tokens', 0):,} tokens"
        )
        print(
            f"  Online:  {method_results.get('online_time_s', 0):.1f}s, "
            f"{method_results.get('online_tokens', 0):,} tokens, "
            f"{method_results.get('online_calls', 0)} calls"
        )
        print(f"  Pass@1:  {method_results.get('mean_pass_at_1', 0):.3f}")
        print(f"  Pass@5:  {method_results.get('mean_pass_at_5', 0):.3f}")
        print(f"  Pass@10: {method_results.get('mean_pass_at_10', 0):.3f}")
        print(f"  Avg@8:   {method_results.get('mean_avg_at_8', 0):.3f}")


def _attach_meta_and_save_results(
    *,
    results: dict,
    output_dir: str,
    evaluation_mode: str,
    is_two_model: bool,
    small_model_id: str,
    large_model_id: str,
    resolved_model_expansion_model_ids: list[str],
    use_model_expansion: bool,
    max_tokens: int,
    model_probe_budget_ratio: float,
    group_refinement_budget_ratio: float,
    model_expansion_budget_ratio: float,
    enforce_model_probe_difficulty_split: bool,
    use_reported_design: bool,
    n_train: int,
    n_test: int,
    train_version: str,
    test_version: str,
    problem_type: str,
    n_samples_online: int,
    seed: int,
    experiment_tag: str,
    cache_dataset_path: str,
    progress: dict,
    effective_cost_normalization: str,
    large_model_cost_multiplier: float,
    price_ratio_meta: Optional[dict],
    model_expansion_model_cost_specs: dict,
) -> str:
    results["_meta"] = {
        "evaluation_mode": evaluation_mode,
        "is_two_model": is_two_model,
        "small_model_id": small_model_id,
        "large_model_id": large_model_id if is_two_model else None,
        "model_expansion_model_ids": resolved_model_expansion_model_ids if use_model_expansion else [],
        "max_tokens": max_tokens,
        "model_probe_budget_ratio": model_probe_budget_ratio,
        "group_refinement_budget_ratio": group_refinement_budget_ratio,
        "model_expansion_budget_ratio": model_expansion_budget_ratio,
        "enforce_model_probe_difficulty_split": enforce_model_probe_difficulty_split,
        "use_reported_design": bool(use_reported_design),
        "n_train": n_train,
        "n_test": n_test,
        "train_version": train_version,
        "test_version": test_version,
        "problem_format": problem_type,
        "n_samples_online": n_samples_online,
        "seed": seed,
        "experiment_tag": experiment_tag,
        "dataset_path": cache_dataset_path,
        "cache_reuse": "always_on",
        "cached_offline_records": progress["records"],
        "cached_offline_unique_configs": progress["unique_configs"],
        "cached_offline_tokens": progress["tokens_total"],
        "cost_normalization": effective_cost_normalization,
        "large_model_cost_multiplier": large_model_cost_multiplier,
        "price_ratio_meta": price_ratio_meta,
        "model_expansion_model_cost_modes": {
            mid: str(spec.get("mode", "unknown"))
            for mid, spec in model_expansion_model_cost_specs.items()
        },
    }

    results_file = os.path.join(output_dir, "lcb_results.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {results_file}")
    return results_file


def _release_workflow_backends(
    *,
    small_backend,
    large_backend,
    extra_compas_backends: dict,
    extra_compas_offline_eval_map: dict,
    extra_compas_online_eval_map: dict,
) -> None:
    extra_compas_offline_eval_map.clear()
    extra_compas_online_eval_map.clear()
    for model_key, backend in list(extra_compas_backends.items()):
        extra_compas_backends[model_key] = _release_backend(f"compas[{model_key}]", backend)
    extra_compas_backends.clear()
    _release_backend("small", small_backend)
    _release_backend("large", large_backend)


# Experimental Setup. Keep training and test splits separate throughout search and routing.
def run_lcb_workflow(
    n_train: int = 20,
    n_test: int = 10,
    train_version: str = "release_v5",
    test_version: str = "v6",
    dataset: str = "livecodebench",
    model_id: str = "qwen2.5-coder-7b",
    small_model_id: Optional[str] = None,
    large_model_id: Optional[str] = None,
    model_expansion_model_ids: Optional[list[str]] = None,
    n_samples: int = 1,  # For offline search
    n_samples_online: int = 10,  # For online evaluation
    max_tokens: int = 100000,  # Shared token budget B_train
    n_clusters: int = 5,
    model_probe_n_pop: int = 20,
    model_probe_n_gen: int = 10,
    group_refinement_n_gen: int = 10,
    output_dir: str = "results/lcb_v6_seed42_full",
    seed: int = 42,
    skip_compas: bool = False,
    skip_promisetune: bool = False,
    skip_ecotune: bool = False,
    skip_routellm: bool = False,
    use_model_expansion: bool = False,
    skip_group_refinement: bool = False,
    use_reported_design: bool = False,
    tune_model_size: bool = False,
    ecotune_min_problems: int = 18,
    ecotune_eta: int = 3,
    ecotune_threshold: float = 0.9,
    ecotune_candidates_per_iter: int = 256,
    large_quantization: Optional[str] = None,
    model_probe_budget_ratio: float = 0.0,
    group_refinement_budget_ratio: float = 0.0,
    model_expansion_budget_ratio: float = 0.0,
    enforce_model_probe_difficulty_split: bool = False,
    experiment_tag: str = "lcb_v6_seed42_full",
    resume: bool = False,
    dataset_path: str = "results/evaluation_dataset.jsonl",
    strict_cache_replay: bool = False,
    compas_online_force_sampling_id: str = "",
    compas_online_force_template_id: str = "",
    compas_online_force_strategy_id: str = "",
    compas_online_force_no_instruction_prefix: bool = False,
    large_model_cost_multiplier: float = 0.0,
    cost_normalization: str = "auto",
    problem_type: str = "functional",
    compas_version: str = "v2",
    # Default is True: routing uses the dataset-provided difficulty label
    # directly, same as SWE-bench (which never predicts difficulty, it only
    # ever uses the given Easy/Medium/Hard metadata). Set to False only for
    # the k-NN/classifier difficulty-prediction ablation.
    oracle_difficulty: bool = True,
    model_pool: Optional[list[str]] = None,
    phase2_mini_batch_size: int = 20,
    phase2_gate_batch_size: int = 8,
    phase2_gate_min_extra_solved: int = 1,
    phase2_reflect_max_failures: int = 10,
    phase2_reflect_max_successes: int = 10,
    phase2_reflect_leaderboard_size: int = 3,
    phase2_round_trace_dump: bool = True,
    phase2_round_trace_mode: str = "compact",
    phase2_round_trace_full_on_error: bool = True,
    phase2_history_pack_path: Optional[str] = "results/seed_history/phase2_history_pack.json",
    fix_instruction: bool = False,
    fix_sampling: bool = False,
    group_by_difficulty: bool = True,
    group_by_type: bool = True,
    router_strategy: str = "xgboost",
    fixed_history_pack: bool = False,
    joint_model_search: bool = False,
    router_raw_budget: bool = False,
):
    """Run full LiveCodeBench effectiveness workflow: COMPAS + all baselines with shared token budget.
    
    Args:
        n_train: Number of training problems from train_version
        n_test: Number of test problems from test_version
        train_version: LiveCodeBench split for offline search (functional-only)
        test_version: LiveCodeBench split for online evaluation (functional-only)
        model_id: Model for the global tuners (small model)
        small_model_id: Small model for RouteLLM and COMPAS (default: model_id)
        large_model_id: Large model for RouteLLM, COMPAS model expansion, and PromiseTune when
            tune_model_size=True (default: inferred from model_id)
        model_expansion_model_ids: Optional explicit list of COMPAS model expansion upgrade models.
            model probe and group refinement always run on small_model_id.
        n_samples: Samples per evaluation during offline search
        n_samples_online: Samples per evaluation during online test (n=10, or n=1 for temp=0)
        max_tokens: Token budget B_train shared across all methods (0 = no limit)
        n_clusters: Number of clusters for COMPAS
        model_probe_n_pop: model probe population size
        model_probe_n_gen: model probe generations
        group_refinement_n_gen: group refinement generations
        output_dir: Output directory
        seed: Random seed
        skip_compas: Skip COMPAS method
        skip_promisetune: Skip PromiseTune baseline
        skip_ecotune: Skip EcoTune baseline
        skip_routellm: Skip RouteLLM baseline
        use_model_expansion: Enable model expansion LARGE expansion for COMPAS
        skip_group_refinement: Skip group refinement difficulty refinement for COMPAS
        use_reported_design: Must be True for active COMPAS runtime (legacy mode is archived)
        tune_model_size: If True, PromiseTune includes model size as hyperparameter
            "promisetune" (Chen & Chen, ICSE'26)
        ecotune_min_problems: EcoTune minimum fidelity in #train problems
        ecotune_eta: EcoTune fidelity escalation factor
        ecotune_threshold: EcoTune full-fidelity jump threshold
        ecotune_candidates_per_iter: EcoTune candidates considered per iteration
        large_quantization: Quantization for large model (4bit or 8bit)
        model_probe_budget_ratio: Optional COMPAS budget ratio for model probe (0 = disabled)
        group_refinement_budget_ratio: Optional COMPAS budget ratio for group refinement (0 = disabled)
        model_expansion_budget_ratio: Optional COMPAS budget ratio for model expansion (0 = disabled)
        enforce_model_probe_difficulty_split: If True, split model probe budget across Easy/Medium/Hard
        experiment_tag: Unique tag used to scope dataset cache keys
        resume: Deprecated (cache reuse is always enabled)
        dataset_path: Shared evaluation cache JSONL path
        strict_cache_replay: If True, COMPAS offline aborts on any cache miss
        cost_normalization: Cost normalization mode for multi-model runs:
            auto|price_ratio|param_ratio|none
    """
    random.seed(seed)
    np.random.seed(seed)

    if small_model_id is None:
        small_model_id = model_id
    if large_model_id is None:
        large_model_id = model_id  # Default to same model

    if router_raw_budget or joint_model_search:
        cost_normalization = "none"
        large_model_cost_multiplier = 1.0
    requested_mode = (cost_normalization or "auto").lower()
    if requested_mode not in {"auto", "price_ratio", "param_ratio", "none"}:
        print(f"[WARN] Unknown cost normalization '{cost_normalization}', using 'auto'")
        requested_mode = "auto"

    resolved_model_expansion_model_ids: list[str] = []
    if model_expansion_model_ids:
        seen: set[str] = set()
        for mid in model_expansion_model_ids:
            if not mid or mid in seen or mid == small_model_id:
                continue
            seen.add(mid)
            resolved_model_expansion_model_ids.append(mid)

    if use_model_expansion and not resolved_model_expansion_model_ids and large_model_id != small_model_id:
        resolved_model_expansion_model_ids = [large_model_id]

    has_model_expansion_targets = bool(resolved_model_expansion_model_ids)

    # Record whether the configured pool contains one model or several.
    is_two_model = (small_model_id != large_model_id)
    is_multi_model = is_two_model or has_model_expansion_targets
    evaluation_mode = "multi-model" if is_multi_model else "single-model"

    # Adjustments when baselines requiring exactly two models are unavailable.
    if not is_two_model:
        if not skip_routellm:
            print("[AUTO] Single-model baseline mode: skipping RouteLLM (requires 2 fixed models)")
            skip_routellm = True
        if tune_model_size:
            print("[AUTO] Single-model baseline mode: disabling tune_model_size")
            tune_model_size = False

    if use_model_expansion and not has_model_expansion_targets:
        print("[AUTO] model expansion requested but no upgrade models resolved; disabling model expansion")
        use_model_expansion = False

    # Multi-model adjustment when two baseline models are available.
    if is_two_model:
        if not tune_model_size and not skip_promisetune:
            print("[AUTO] Multi-model mode: enabling PromiseTune tune_model_size for fair comparison")
            tune_model_size = True

    routellm_two_phase_mode = (
        is_two_model
        and (not skip_routellm)
        and skip_compas
        and skip_promisetune
        and skip_ecotune
    )
    compas_two_phase_mode = (
        is_two_model
        and (not skip_compas)
        and use_model_expansion
        and len(resolved_model_expansion_model_ids) == 1
        and resolved_model_expansion_model_ids[0] == large_model_id
        and skip_promisetune
        and skip_ecotune
        and skip_routellm
    )

    print("=" * 80)
    print(f"LiveCodeBench workflow: {evaluation_mode}")
    print("=" * 80)
    print(f"Training problems: {n_train} (v5)")
    print(f"Test problems: {n_test} (v6)")
    print(f"Small model: {small_model_id} ({MODEL_REGISTRY[small_model_id].param_size_b}B)")
    large_cost_scaler: Optional[Callable[[int, int], int]] = None
    price_ratio_meta: Optional[dict[str, float]] = None
    effective_cost_normalization = "none"
    model_expansion_model_cost_specs: dict[str, dict] = {}

    if is_two_model:
        print(f"Large model: {large_model_id} ({MODEL_REGISTRY[large_model_id].param_size_b}B)")
        large_spec = _resolve_cost_normalization_for_target(
            small_model_id,
            large_model_id,
            requested_mode=requested_mode,
            explicit_multiplier=large_model_cost_multiplier,
        )
        effective_cost_normalization = large_spec["mode"]
        large_model_cost_multiplier = float(large_spec["cost_multiplier"])
        large_cost_scaler = large_spec["cost_scaler"]
        price_ratio_meta = large_spec["price_ratio_meta"]

        if effective_cost_normalization == "price_ratio" and price_ratio_meta:
            print(
                "Large-model cost normalization: price-ratio "
                f"(input×{price_ratio_meta['input_ratio']:.4f}, "
                f"output×{price_ratio_meta['output_ratio']:.4f})"
            )
        elif effective_cost_normalization == "param_ratio":
            print(
                "Large-model cost normalization: param-ratio "
                f"({large_model_cost_multiplier:.4f}×)"
            )
        else:
            print("Large-model cost normalization: none (raw tokens)")
    else:
        large_model_cost_multiplier = 1.0
        effective_cost_normalization = "none"
        print(f"Model: {small_model_id} (single-model baseline mode)")

    if use_model_expansion:
        for mid in resolved_model_expansion_model_ids:
            explicit = large_model_cost_multiplier if mid == large_model_id else 0.0
            spec = _resolve_cost_normalization_for_target(
                small_model_id,
                mid,
                requested_mode=requested_mode,
                explicit_multiplier=explicit,
            )
            model_expansion_model_cost_specs[mid] = spec
        print("COMPAS model expansion models: " + ", ".join(resolved_model_expansion_model_ids))
    print(f"Token budget B_train: {max_tokens:,}" if max_tokens > 0 else "Token budget: unlimited")
    if max_tokens > 0 and (model_probe_budget_ratio > 0 or group_refinement_budget_ratio > 0 or model_expansion_budget_ratio > 0):
        print(
            "COMPAS budget ratios: "
            f"model probe={model_probe_budget_ratio:.2f}, group refinement={group_refinement_budget_ratio:.2f}, model expansion={model_expansion_budget_ratio:.2f}"
        )
        if enforce_model_probe_difficulty_split:
            print("model probe difficulty split: enabled")
    print("COMPAS design mode: v3")
    print(f"Offline search: n={n_samples} samples")
    print(f"Online evaluation: n={n_samples_online} samples")
    compas_online_force_sampling_id = (compas_online_force_sampling_id or "").strip()
    compas_online_force_template_id = (compas_online_force_template_id or "").strip()
    compas_online_force_strategy_id = (compas_online_force_strategy_id or "").strip()
    if compas_online_force_sampling_id:
        # Validate sampling ID with the same parser used by PipelineConfig.
        try:
            _ = PipelineConfig(
                model_id=small_model_id,
                template_id="zero_shot",
                strategy_id="single_pass",
                sampling_id=compas_online_force_sampling_id,
            ).sampling_params
        except KeyError as exc:
            raise ValueError(
                "Invalid --compas-online-force-sampling-id: "
                f"{compas_online_force_sampling_id!r}. "
                "Expected preset (e.g. low_temperature_decoding) or explicit form tX.X_pY.Y_fZ.Z."
            ) from exc
        print(
            "COMPAS online sampling override: "
            f"{compas_online_force_sampling_id} (replay-only)"
        )
    if compas_online_force_template_id:
        print(
            "COMPAS online template override: "
            f"{compas_online_force_template_id} (replay-only)"
        )
    if compas_online_force_strategy_id:
        print(
            "COMPAS online strategy override: "
            f"{compas_online_force_strategy_id} (replay-only)"
        )
    if compas_online_force_no_instruction_prefix:
        print("COMPAS online instruction_prefix override: <none> (replay-only)")
    if phase2_history_pack_path == "":
        phase2_history_pack_path = None
        print("Phase-2 history pack: disabled")
    print("Cache reuse: ON (always)")
    if strict_cache_replay:
        print("Strict cache replay: ON (COMPAS aborts on cache miss)")
    if compas_two_phase_mode:
        print("COMPAS two-phase memory mode: ON (small for model probe and group refinement, large for model expansion)")
    if routellm_two_phase_mode:
        print("RouteLLM two-phase memory mode: ON (small then large)")
    print()
    
    os.makedirs(output_dir, exist_ok=True)
    _save_hardware_info(output_dir)

    if resume:
        print("NOTE: --resume is deprecated. Cache reuse is always enabled.")
        print()

    # Shared evaluation dataset cache (cross-method, cross-run)
    cache_dataset_path = _initialize_shared_dataset_cache(dataset_path)
    print(f"Using shared dataset cache: {cache_dataset_path}")

    # Load problems
    print("Loading problems...")
    sys.stdout.flush()
    print(
        "  Problem split versions: "
        f"train={train_version}, test={test_version}, format={problem_type}"
    )
    train_problems, test_problems = _load_problem_splits(
        n_train,
        n_test,
        train_version=train_version,
        test_version=test_version,
        problem_type=problem_type,
        seed=seed,
    )
    print(f"  Loaded {len(train_problems)} training, {len(test_problems)} test problems")
    sys.stdout.flush()
    
    # Create evaluators
    # OFFLINE: All methods share experiment_name "lcb_v6_seed42_full" so the evaluation
    # cache is shared. When method B encounters a (problem, config) already
    # evaluated by method A, the cached result is returned — but recorded costs
    # still count toward method B's budget (simulating re-evaluation).
    # ONLINE: Each method gets its own experiment_name ("lcb_online_{method}")
    # so there are no cross-method cache hits — every method does its own LLM
    # inference, giving accurate wall-clock times for deployment comparison.
    # Model backends are shared to avoid loading the same model multiple times.
    print("\nCreating evaluators...")
    sys.stdout.flush()
    few_shot_examples = load_mbpp_few_shot_examples(n=3)

    from src.generate import create_backend

    # Load model backends once (shared across evaluators for the same model)
    small_backend = create_backend(model_id=small_model_id)
    large_backend = None
    need_large_backend = is_two_model and (
        ((not skip_compas and use_model_expansion) and (not compas_two_phase_mode))
        or (not skip_promisetune and tune_model_size)
        or (not skip_ecotune)
        or ((not skip_routellm) and (not routellm_two_phase_mode))
    )
    if need_large_backend:
        large_backend = create_backend(
            model_id=large_model_id,
            use_quantization=large_quantization,
        )

    from src.evaluation_dataset import get_dataset as _get_ds
    _ds = _get_ds()

    # Shared experiment_name for OFFLINE: all methods share the same cache.
    # When method B encounters a (problem, config) already evaluated by method A,
    # the cached result is returned — but recorded costs still count toward budget.
    shared_exp_name = experiment_tag
    count_cached_offline_tokens = True

    progress = _cached_offline_progress(
        _ds,
        experiment_name=shared_exp_name,
        problem_ids={p.problem_id for p in train_problems},
        n_samples=n_samples,
    )
    print(
        "Cached offline records="
        f"{progress['records']:,}, unique configs={progress['unique_configs']:,}, "
        f"tokens={progress['tokens_total']:,}, splits={progress['split_counts']}"
    )

    initial_offline_tokens = 0

    # Offline evaluators: shared cache across methods
    offline_eval_small = _make_eval_fn(
        small_backend,
        small_model_id,
        few_shot_examples,
        _ds,
        shared_exp_name,
        count_cached_tokens=count_cached_offline_tokens,
    )
    # COMPAS phase-2 offline path needs testcase-level failure traces for reflection.
    offline_eval_small_with_trace = _make_eval_fn(
        small_backend,
        small_model_id,
        few_shot_examples,
        _ds,
        shared_exp_name,
        count_cached_tokens=count_cached_offline_tokens,
        return_failure_trace=True,
    )
    baseline_evaluate_func = offline_eval_small
    promisetune_evaluate_func = offline_eval_small
    routellm_evaluate_func = offline_eval_small

    # Online evaluators: per-method experiment names to prevent cross-method caching.
    # Each method must do its own LLM inference during online evaluation so that
    # wall-clock time reflects real deployment performance.
    online_eval_compas = None
    if not skip_compas:
        online_eval_compas = _make_eval_fn(
            small_backend,
            small_model_id,
            few_shot_examples,
            _ds,
            f"{experiment_tag}_online_compas",
        )


    online_eval_promisetune = None
    if not skip_promisetune:
        online_eval_promisetune = _make_eval_fn(
            small_backend,
            small_model_id,
            few_shot_examples,
            _ds,
            f"{experiment_tag}_online_promisetune",
        )


    online_eval_ecotune = None
    if not skip_ecotune:
        online_eval_ecotune = _make_eval_fn(
            small_backend,
            small_model_id,
            few_shot_examples,
            _ds,
            f"{experiment_tag}_online_ecotune",
        )

    online_eval_routellm = None
    if not skip_routellm and not routellm_two_phase_mode:
        online_eval_routellm = _make_eval_fn(
            small_backend,
            small_model_id,
            few_shot_examples,
            _ds,
            f"{experiment_tag}_online_routellm",
        )

    large_evaluator = None
    online_large_compas = None
    online_large_promisetune = None
    online_large_ecotune = None
    online_large_routellm = None
    if large_backend:
        large_evaluator = _make_eval_fn(
            large_backend,
            large_model_id,
            few_shot_examples,
            _ds,
            shared_exp_name,
            count_cached_tokens=count_cached_offline_tokens,
            cost_multiplier=large_model_cost_multiplier,
            cost_scaler=large_cost_scaler,
        )
        if not skip_compas:
            online_large_compas = _make_eval_fn(
                large_backend,
                large_model_id,
                few_shot_examples,
                _ds,
                f"{experiment_tag}_online_compas",
                cost_multiplier=large_model_cost_multiplier,
                cost_scaler=large_cost_scaler,
            )
        if not skip_promisetune:
            online_large_promisetune = _make_eval_fn(
                large_backend,
                large_model_id,
                few_shot_examples,
                _ds,
                f"{experiment_tag}_online_promisetune",
                cost_multiplier=large_model_cost_multiplier,
                cost_scaler=large_cost_scaler,
            )
        if not skip_ecotune:
            online_large_ecotune = _make_eval_fn(
                large_backend,
                large_model_id,
                few_shot_examples,
                _ds,
                f"{experiment_tag}_online_ecotune",
                cost_multiplier=large_model_cost_multiplier,
                cost_scaler=large_cost_scaler,
            )
        if not skip_routellm and not routellm_two_phase_mode:
            online_large_routellm = _make_eval_fn(
                large_backend,
                large_model_id,
                few_shot_examples,
                _ds,
                f"{experiment_tag}_online_routellm",
                cost_multiplier=large_model_cost_multiplier,
                cost_scaler=large_cost_scaler,
            )

    extra_compas_backends: dict[str, object] = {}
    extra_compas_offline_eval_map: dict[str, Callable] = {}
    extra_compas_online_eval_map: dict[str, Callable] = {}

    def _get_compas_cost_spec(target_model_id: str) -> dict:
        if target_model_id == large_model_id:
            return {
                "cost_multiplier": large_model_cost_multiplier,
                "cost_scaler": large_cost_scaler,
            }
        spec = model_expansion_model_cost_specs.get(target_model_id)
        if spec is None:
            spec = _resolve_cost_normalization_for_target(
                small_model_id,
                target_model_id,
                requested_mode=requested_mode,
            )
            model_expansion_model_cost_specs[target_model_id] = spec
        return {
            "cost_multiplier": float(spec["cost_multiplier"]),
            "cost_scaler": spec["cost_scaler"],
        }

    def _get_compas_eval_fn(target_model_id: str, *, online: bool) -> Callable:
        nonlocal small_backend
        nonlocal large_backend
        nonlocal baseline_evaluate_func
        nonlocal offline_eval_small_with_trace
        nonlocal online_eval_compas
        nonlocal large_evaluator
        nonlocal online_large_compas

        if target_model_id == small_model_id:
            if online:
                if online_eval_compas is None:
                    if small_backend is None:
                        small_backend = create_backend(model_id=small_model_id)
                    online_eval_compas = _make_eval_fn(
                        small_backend,
                        small_model_id,
                        few_shot_examples,
                        _ds,
                        f"{experiment_tag}_online_compas",
                    )
                return online_eval_compas
            return offline_eval_small_with_trace

        if target_model_id == large_model_id:
            spec = _get_compas_cost_spec(target_model_id)
            if online:
                if online_large_compas is None:
                    if large_backend is None:
                        large_backend = create_backend(
                            model_id=large_model_id,
                            use_quantization=large_quantization,
                        )
                    online_large_compas = _make_eval_fn(
                        large_backend,
                        large_model_id,
                        few_shot_examples,
                        _ds,
                        f"{experiment_tag}_online_compas",
                        cost_multiplier=spec["cost_multiplier"],
                        cost_scaler=spec["cost_scaler"],
                    )
                return online_large_compas
            if large_evaluator is None:
                if large_backend is None:
                    large_backend = create_backend(
                        model_id=large_model_id,
                        use_quantization=large_quantization,
                    )
                large_evaluator = _make_eval_fn(
                    large_backend,
                    large_model_id,
                    few_shot_examples,
                    _ds,
                    shared_exp_name,
                    count_cached_tokens=count_cached_offline_tokens,
                    cost_multiplier=spec["cost_multiplier"],
                    cost_scaler=spec["cost_scaler"],
                    return_failure_trace=True,
                )
            return large_evaluator

        eval_map = extra_compas_online_eval_map if online else extra_compas_offline_eval_map
        if target_model_id in eval_map:
            return eval_map[target_model_id]

        backend = extra_compas_backends.get(target_model_id)
        if backend is None:
            backend = create_backend(model_id=target_model_id)
            extra_compas_backends[target_model_id] = backend

        spec = _get_compas_cost_spec(target_model_id)
        eval_map[target_model_id] = _make_eval_fn(
            backend,
            target_model_id,
            few_shot_examples,
            _ds,
            f"{experiment_tag}_online_compas" if online else shared_exp_name,
            count_cached_tokens=count_cached_offline_tokens if not online else True,
            cost_multiplier=spec["cost_multiplier"],
            cost_scaler=spec["cost_scaler"],
            return_failure_trace=(not online),
        )
        return eval_map[target_model_id]

    promisetune_eval_map = {small_model_id: promisetune_evaluate_func}
    ecotune_eval_map = {small_model_id: baseline_evaluate_func}
    if large_evaluator and large_model_id:
        promisetune_eval_map[large_model_id] = large_evaluator
        ecotune_eval_map[large_model_id] = large_evaluator

    print("  Evaluators created")
    sys.stdout.flush()

    # Create embedding model (needed by both COMPAS and RouteLLM)
    embedding_model = EmbeddingModel()

    results = {}
    
    # ============================================================================
    # OFFLINE PHASE: All methods share token budget B_train
    # ============================================================================
    print("\n" + "=" * 80)
    print("OFFLINE PHASE: Token Budget B_train =", max_tokens if max_tokens > 0 else "unlimited")
    print("=" * 80)
    
    # Method 1: COMPAS
    if not skip_compas:
        print("\n" + "-" * 80)
        print("Method 1: COMPAS")
        print("-" * 80)
        sys.stdout.flush()

        offline_start = time.time()
        compas_offline_dir = os.path.join(output_dir, "compas_offline")
        os.makedirs(compas_offline_dir, exist_ok=True)
        resolved_phase2_history_pack_path = phase2_history_pack_path
        v3_pool = list(model_pool) if model_pool else [small_model_id]

        # Full force-replay: every online problem is forced to one fixed
        # config (see _full_force_replay below), so the offline search result
        # is never consulted. Skip search entirely instead of spending the
        # token budget on a search whose output gets thrown away — this is
        # the "run default through the same harness, no search" control mode.
        _full_force_replay = (
            bool(compas_online_force_template_id)
            and bool(compas_online_force_strategy_id)
            and bool(compas_online_force_sampling_id)
            and compas_online_force_no_instruction_prefix
        )
        if _full_force_replay:
            print(
                "[COMPAS] Full force-replay mode: skipping offline search, "
                f"forcing every problem to {small_model_id}__"
                f"{compas_online_force_template_id}__{compas_online_force_strategy_id}__"
                f"{compas_online_force_sampling_id}",
                flush=True,
            )
            compas_metadata = {
                "compas_version": compas_version,
                "n_problems": len(train_problems),
                "train_problem_ids": [p.problem_id for p in train_problems],
                "model_pool": v3_pool,
                "base_model_id": v3_pool[0] if v3_pool else small_model_id,
                "problem_type": problem_type,
                "grouping": {
                    "group_by_difficulty": bool(group_by_difficulty),
                    "group_by_type": bool(group_by_type),
                    "active_group_ids": [],
                },
                "n_samples": n_samples,
                "seed": seed,
                "max_tokens": max_tokens,
                "initial_tokens": initial_offline_tokens,
                "offline_search_time_s": 0.0,
                "offline_tokens": 0,
                "problem_assignments": {},
                "phase1": {},
                "phase2": {},
            }
            reused_compas_offline = False
        elif compas_version == "v3" and fixed_history_pack:
            if not phase2_history_pack_path or not os.path.isfile(phase2_history_pack_path):
                raise FileNotFoundError("The selected training history pack is missing")
        elif compas_version == "v3" and phase2_history_pack_path is not None:
            v3_base_model = v3_pool[0]
            try:
                pack_path, pack_summary = _auto_refresh_phase2_history_pack(
                    model_id=v3_base_model,
                    test_version=test_version,
                    train_problem_meta=_derive_test_problem_meta(train_problems),
                    # Multi-model pools route each group to a possibly
                    # different model (Phase 1 selection) -- build/merge a
                    # pack for every model in the pool, not just the first,
                    # so a group assigned to any of them can find its own
                    # model's real evidence instead of silently finding none.
                    extra_model_ids=list(v3_pool[1:]) if len(v3_pool) > 1 else None,
                )
                if pack_path and isinstance(pack_summary, dict):
                    resolved_phase2_history_pack_path = pack_path
                    if pack_summary.get("auto_refresh_empty_rows"):
                        # Loud and impossible to confuse with the real-data
                        # success line below: a prior glob bug (never
                        # matching setup-prefixed dataset caches) could let
                        # this exact situation print a plain "success"
                        # message every single time, with no error and
                        # nothing visually distinct to catch on a log skim.
                        print(
                            "[Phase2-history] " + "!" * 8 + " FALLBACK IN USE " + "!" * 8 + " "
                            "auto-refresh found ZERO real rows for this run's own "
                            f"training pool -- reflection is seeded from the generic "
                            f"static pack ({pack_path}), not this model/setup's own "
                            "evidence. If this is unexpected, check dataset_glob "
                            "against the actual cache filenames under results/.",
                            flush=True,
                        )
                    print(
                        "[Phase2-history] auto-refresh success: "
                        f"path={pack_path}, rows={pack_summary.get('total_rows', 0)}, "
                        f"invalid={pack_summary.get('invalid_rows', 0)}, "
                        f"missing_groups={len(pack_summary.get('missing_groups', []))}"
                    )
                    top1_by_group = pack_summary.get("top1_by_group", {})
                    for gid in sorted(top1_by_group.keys()):
                        top1 = top1_by_group[gid]
                        print(
                            f"  [Phase2-history] top1 {gid}: {top1.get('config_id', '')} "
                            f"(pass={float(top1.get('test_pass_ratio', 0.0)):.3f}, "
                            f"t={top1.get('temperature')}, p={top1.get('top_p')}, f={top1.get('frequency_penalty')})"
                        )
            except Exception as exc:
                print(
                    "[Phase2-history] WARNING: auto-refresh failed; "
                    f"falling back to static path. error={exc}"
                )
        if not _full_force_replay:
            compas_metadata = _maybe_reuse_compas_offline_artifacts(
                compas_offline_dir,
                train_problems=train_problems,
                small_model_id=small_model_id,
                large_model_id=None,
                use_model_expansion=False,
                n_samples=n_samples,
                max_tokens=max_tokens,
                use_reported_design=use_reported_design,
            )
            reused_compas_offline = compas_metadata is not None
        if not _full_force_replay and compas_metadata is None:
            from src.compas_offline_runner import run_compas_search
            # Reflection model is standardized to DeepSeek V4 Pro across all
            # COMPAS runs: the task model is optimized, but the reflection
            # LLM that proposes prompt/config edits is held fixed so search
            # quality is not confounded by the task model. Reuse
            # small_backend when the task model already IS the reflection
            # model. Override with COMPAS_REFLECTION_MODEL_ID.
            _reflection_model_id = os.environ.get(
                "COMPAS_REFLECTION_MODEL_ID", "deepseek-v4-pro"
            )
            if _reflection_model_id == small_model_id:
                _reflection_backend = small_backend
                _reflection_backend_owned = False
            else:
                _reflection_backend = create_backend(model_id=_reflection_model_id)
                _reflection_backend_owned = True
            print(
                f"[COMPAS] reflection_model={_reflection_model_id}",
                flush=True,
            )
            v3_eval_map = {mid: _get_compas_eval_fn(mid, online=False) for mid in v3_pool}
            _, compas_metadata = run_compas_search(
                train_problems=train_problems,
                joint_model_search=joint_model_search,
                model_pool=v3_pool,
                n_samples=n_samples,
                output_dir=compas_offline_dir,
                seed=seed,
                max_tokens=max_tokens,
                stage1_budget_share=model_probe_budget_ratio if model_probe_budget_ratio > 0 else 0.10,
                experiment_name=shared_exp_name,
                evaluate_func_map=v3_eval_map,
                initial_tokens=initial_offline_tokens,
                count_cached_tokens=count_cached_offline_tokens,
                strict_cache_replay=strict_cache_replay,
                problem_type=problem_type,
                phase2_mini_batch_size=phase2_mini_batch_size,
                phase2_gate_batch_size=phase2_gate_batch_size,
                phase2_gate_min_extra_solved=phase2_gate_min_extra_solved,
                phase2_reflect_max_failures=phase2_reflect_max_failures,
                phase2_reflect_max_successes=phase2_reflect_max_successes,
                phase2_reflect_leaderboard_size=phase2_reflect_leaderboard_size,
                phase2_round_trace_dump=phase2_round_trace_dump,
                phase2_round_trace_mode=phase2_round_trace_mode,
                phase2_round_trace_full_on_error=phase2_round_trace_full_on_error,
                phase2_history_pack_path=resolved_phase2_history_pack_path,
                fix_instruction=fix_instruction,
                fix_sampling=fix_sampling,
                group_by_difficulty=group_by_difficulty,
                group_by_type=group_by_type,
                backend=_reflection_backend,
            )
            if _reflection_backend_owned:
                _reflection_backend = _release_backend(
                    "reflection", _reflection_backend
                )

        offline_wall_time = 0.0 if reused_compas_offline else (time.time() - offline_start)
        offline_sim_time = float(compas_metadata.get("offline_simulated_time_s", 0.0))
        offline_time = max(offline_wall_time, offline_sim_time)
        results["compas"] = {
            "method": "COMPAS",
            "offline_time_s": offline_time,
            "offline_wall_time_s": offline_wall_time,
            "offline_simulated_time_s": offline_sim_time,
            "offline_tokens": compas_metadata.get("offline_tokens", 0),
            "metadata": compas_metadata,
        }
        print(
            f"  COMPAS offline complete: wall={offline_wall_time:.1f}s, sim={offline_sim_time:.1f}s, "
            f"reported={offline_time:.1f}s, {compas_metadata.get('offline_tokens', 0):,} tokens"
        )
        sys.stdout.flush()
    else:
        print("\n" + "-" * 80)
        print("Method 1: COMPAS (SKIPPED)")
        print("-" * 80)
        results["compas"] = {"method": "COMPAS", "skipped": True}


    if not skip_promisetune:
        print("\n" + "-" * 80)
        print(f"Method 3: PromiseTune")
        print("-" * 80)
        sys.stdout.flush()

        offline_start = time.time()
        promisetune_pareto, promisetune_metadata = promisetune_offline(
            problems=train_problems,
            model_id=model_id,
            evaluate_func=promisetune_evaluate_func,
            n_samples=n_samples,
            budget=1000,  # Upper bound, actual limit is max_tokens
            seed=seed,
            tune_model_size=tune_model_size,
            large_model_id=large_model_id if tune_model_size else None,
            large_evaluate_func=promisetune_eval_map.get(large_model_id) if tune_model_size else None,
            max_tokens=max_tokens,
            initial_tokens=initial_offline_tokens,
            dataset=_ds,
            experiment_name=shared_exp_name,
            count_cached_tokens=False,
            progress_path=os.path.join(output_dir, "promisetune_offline_progress.jsonl"),
        )
        
        offline_wall_time = time.time() - offline_start
        offline_sim_time = float(promisetune_metadata.get("offline_simulated_time_s", 0.0))
        offline_time = max(offline_wall_time, offline_sim_time)
        results["promisetune"] = {
            "method": "PromiseTune",
            "offline_time_s": offline_time,
            "offline_wall_time_s": offline_wall_time,
            "offline_simulated_time_s": offline_sim_time,
            "offline_tokens": promisetune_metadata.get("offline_tokens", 0),
            "n_pareto": len(promisetune_pareto.configs),
            "metadata": promisetune_metadata,
        }
        print(
            f"  PromiseTune offline complete: wall={offline_wall_time:.1f}s, sim={offline_sim_time:.1f}s, "
            f"reported={offline_time:.1f}s, {promisetune_metadata.get('offline_tokens', 0):,} tokens, "
            f"{len(promisetune_pareto.configs)} Pareto configs"
        )
        sys.stdout.flush()
    else:
        print("\n" + "-" * 80)
        print(f"Method 3: PromiseTune (SKIPPED)")
        print("-" * 80)
        results["promisetune"] = {"method": "PromiseTune", "skipped": True}


    # Method 5: EcoTune
    if not skip_ecotune:
        print("\n" + "-" * 80)
        print("Method 5: EcoTune")
        print("-" * 80)
        sys.stdout.flush()

        offline_start = time.time()
        ecotune_best_config, ecotune_metadata = ecotune_offline(
            problems=train_problems,
            model_id=small_model_id,
            evaluate_func=baseline_evaluate_func,
            n_samples=n_samples,
            seed=seed,
            tune_model_size=is_two_model,
            large_model_id=large_model_id if is_two_model else None,
            large_evaluate_func=ecotune_eval_map.get(large_model_id) if is_two_model else None,
            max_tokens=max_tokens,
            initial_tokens=initial_offline_tokens,
            dataset=_ds,
            experiment_name=shared_exp_name,
            count_cached_tokens=False,
            min_problems=ecotune_min_problems,
            eta=ecotune_eta,
            threshold=ecotune_threshold,
            candidates_per_iter=ecotune_candidates_per_iter,
            evaluate_func_map=ecotune_eval_map,
            progress_path=os.path.join(output_dir, "ecotune_offline_progress.jsonl"),
        )

        offline_wall_time = time.time() - offline_start
        offline_sim_time = float(ecotune_metadata.get("offline_simulated_time_s", 0.0))
        offline_time = max(offline_wall_time, offline_sim_time)
        results["ecotune"] = {
            "method": "EcoTune",
            "offline_time_s": offline_time,
            "offline_wall_time_s": offline_wall_time,
            "offline_simulated_time_s": offline_sim_time,
            "offline_tokens": ecotune_metadata.get("offline_tokens", 0),
            "best_config_id": ecotune_best_config.config_id,
            "metadata": ecotune_metadata,
        }
        print(
            f"  EcoTune offline complete: wall={offline_wall_time:.1f}s, sim={offline_sim_time:.1f}s, "
            f"reported={offline_time:.1f}s, {ecotune_metadata.get('offline_tokens', 0):,} tokens, "
            f"best={ecotune_best_config.config_id}"
        )
        sys.stdout.flush()
    else:
        print("\n" + "-" * 80)
        print("Method 5: EcoTune (SKIPPED)")
        print("-" * 80)
        results["ecotune"] = {"method": "EcoTune", "skipped": True}

    # Method 6: RouteLLM
    if not skip_routellm:
        print("\n" + "-" * 80)
        print("Method 6: RouteLLM")
        print("-" * 80)
        sys.stdout.flush()
        
        offline_start = time.time()
        
        # Build embedding function (uses shared embedding_model)
        def embed_problem(problem: CodeProblem):
            return embedding_model.embed_problem(
                problem.prompt,
                problem.signature,
                dataset="livecodebench"
            )

        routellm_large_eval = large_evaluator
        if routellm_two_phase_mode:
            print("  RouteLLM memory mode: SMALL phase -> unload -> LARGE phase")
            sys.stdout.flush()

            def _routellm_large_eval(problem, config, n_eval):
                nonlocal small_backend
                nonlocal large_backend
                nonlocal offline_eval_small
                nonlocal baseline_evaluate_func
                nonlocal promisetune_evaluate_func
                nonlocal routellm_evaluate_func
                nonlocal large_evaluator
                if large_evaluator is None:
                    # Drop all closures that still reference SMALL backend.
                    offline_eval_small = None
                    baseline_evaluate_func = None
                    promisetune_evaluate_func = None
                    routellm_evaluate_func = None
                    small_backend = _release_backend("small", small_backend)
                    print("  Loading LARGE backend for RouteLLM phase 2...")
                    sys.stdout.flush()
                    large_backend = create_backend(
                        model_id=large_model_id,
                        use_quantization=large_quantization,
                    )
                    large_evaluator = _make_eval_fn(
                        large_backend,
                        large_model_id,
                        few_shot_examples,
                        _ds,
                        shared_exp_name,
                        count_cached_tokens=count_cached_offline_tokens,
                        cost_multiplier=large_model_cost_multiplier,
                        cost_scaler=large_cost_scaler,
                    )
                return large_evaluator(problem, config, n_eval)

            routellm_large_eval = _routellm_large_eval

        routellm_data, routellm_metadata = routellm_offline(
            problems=train_problems,
            small_model_id=small_model_id,
            large_model_id=large_model_id,
            embedding_func=embed_problem,
            evaluate_func=routellm_evaluate_func,
            large_evaluate_func=routellm_large_eval,
            dataset=_ds,
            experiment_name=shared_exp_name,
            count_cached_tokens=router_raw_budget,
            n_samples=n_samples,
            k=5,
            seed=seed,
            max_tokens=max_tokens,
            progress_path=os.path.join(output_dir, "routellm_offline_progress.jsonl"),
        )

        offline_wall_time = time.time() - offline_start
        offline_sim_time = float(routellm_metadata.get("offline_simulated_time_s", 0.0))
        offline_time = max(offline_wall_time, offline_sim_time)
        results["routellm"] = {
            "method": "RouteLLM",
            "offline_time_s": offline_time,
            "offline_wall_time_s": offline_wall_time,
            "offline_simulated_time_s": offline_sim_time,
            "offline_tokens": routellm_metadata.get("offline_tokens", 0),
            "metadata": routellm_metadata,
        }
        print(
            f"  RouteLLM offline complete: wall={offline_wall_time:.1f}s, sim={offline_sim_time:.1f}s, "
            f"reported={offline_time:.1f}s, {routellm_metadata.get('offline_tokens', 0):,} tokens"
        )
        sys.stdout.flush()
    else:
        print("\n" + "-" * 80)
        print("Method 6: RouteLLM (SKIPPED)")
        print("-" * 80)
        results["routellm"] = {"method": "RouteLLM", "skipped": True}
    
    # ============================================================================
    # ONLINE PHASE: Evaluate selected configs on test problems (n=10 samples)
    # ============================================================================
    print("\n" + "=" * 80)
    print("ONLINE PHASE: Test Evaluation (n=" + str(n_samples_online) + " samples)")
    print("=" * 80)
    
    # Method 1: COMPAS
    if not skip_compas and "compas" in results and not results["compas"].get("skipped"):
        print("\n" + "-" * 80)
        print("Method 1: COMPAS (Online)")
        print("-" * 80)
        sys.stdout.flush()
        
        online_start = time.time()
        
        # Load router
        compas_offline_dir = os.path.join(output_dir, "compas_offline")

        # Load config registry (v3 phase-2 configs need instruction_prefix to reconstruct PipelineConfig)
        _config_registry: dict[str, PipelineConfig] = {}
        _registry_path = os.path.join(compas_offline_dir, "config_registry.json")
        if os.path.exists(_registry_path):
            with open(_registry_path) as _rf:
                for _cid, _cdata in json.load(_rf).items():
                    _config_registry[_cid] = PipelineConfig(
                        model_id=_cdata["model_id"],
                        template_id=_cdata["template_id"],
                        strategy_id=_cdata["strategy_id"],
                        sampling_id=_cdata["sampling_id"],
                        instruction_prefix=_cdata.get("instruction_prefix"),
                    )

        # Also load prompt_library.json as fallback — resolves instruction_prefix from hash
        # when config_registry.json is missing or from a prior run.
        _prompt_library: dict[str, str] = {}
        _library_path = os.path.join(compas_offline_dir, "prompt_library.json")
        if os.path.exists(_library_path):
            try:
                with open(_library_path) as _lf:
                    _prompt_library = json.load(_lf)
            except Exception:
                pass

        router = None
        if not _full_force_replay:
            # Force-replay mode never calls router.route_with_selection() (see
            # the online loop below), and load_compas_router() requires a real
            # pareto_fronts.json on disk — which doesn't exist when search was
            # skipped. So skip building the router entirely in that mode.
            train_embeddings = []
            train_groups = []
            train_difficulties = []
            train_test_types = []
            train_prompts = []
            train_signatures = []
            problem_assignments = compas_metadata.get("problem_assignments", {})
            typed_v3_groups = bool(compas_metadata.get("phase2", {}).get("by_group"))

            for problem in train_problems:
                emb = embedding_model.embed_problem(
                    problem.prompt,
                    problem.signature,
                    dataset="livecodebench"
                )
                train_embeddings.append(emb)
                assignment = problem_assignments.get(problem.problem_id, {})
                difficulty = assignment.get("difficulty", problem.difficulty or "Medium")
                test_type = assignment.get("test_type") or problem.test_type or ("functional" if problem.starter_code else "stdin")
                # v3 pareto keys use "difficulty_X"; v2 uses "cluster_N_difficulty_X"
                default_group = assignment.get("group_id") or (
                    (
                        f"difficulty_{difficulty}__type_{test_type}"
                        if compas_metadata.get("compas_version") == "v3" and typed_v3_groups
                        else f"difficulty_{difficulty}"
                        if compas_metadata.get("compas_version") == "v3"
                        else f"cluster_0_difficulty_{difficulty}"
                    )
                )
                train_groups.append(default_group)
                train_difficulties.append(difficulty)
                train_test_types.append(test_type)
                train_prompts.append(problem.prompt)
                train_signatures.append(problem.signature or "")

            train_embeddings = np.array(train_embeddings)

            preferred_fallback_model_id = None
            _pool_for_fallback = list(compas_metadata.get("model_pool") or [])
            if len(_pool_for_fallback) >= 2:
                # Convention: model_pool is ordered from base/smaller -> stronger/larger.
                preferred_fallback_model_id = _pool_for_fallback[-1]

            router = load_compas_router(
                offline_dir=compas_offline_dir,
                train_embeddings=train_embeddings,
                train_groups=train_groups,
                train_difficulties=train_difficulties,
                train_test_types=train_test_types,
                use_classifier=(router_strategy == "xgboost"),
                train_prompts=train_prompts if router_strategy == "xgboost" else None,
                train_signatures=train_signatures if router_strategy == "xgboost" else None,
                preferred_fallback_model_id=preferred_fallback_model_id,
                default_fallback_model_id=small_model_id,
            )
        
        # Evaluate on test problems
        compas_test_results: list[Optional[dict]] = [None] * len(test_problems)
        total_tokens = 0
        total_calls = 0
        total_generation_time = 0.0
        completed = 0
        routing_plan = []
        routing_method_counts = Counter()
        routing_group_counts = Counter()
        routing_confidences = []
        # _full_force_replay computed earlier, before offline search

        for idx, problem in enumerate(test_problems, start=1):
            emb = embedding_model.embed_problem(
                problem.prompt,
                problem.signature,
                dataset="livecodebench"
            )

            if _full_force_replay:
                # All config components are force-overridden; skip router (no pareto fronts needed).
                effective_config = PipelineConfig(
                    model_id=small_model_id,
                    template_id=compas_online_force_template_id,
                    strategy_id=compas_online_force_strategy_id,
                    sampling_id=compas_online_force_sampling_id,
                    instruction_prefix=None,
                )
                routing_plan.append((idx, problem, effective_config.config_id, effective_config.config_id, effective_config))
                routing_method_counts["forced"] += 1
                routing_group_counts["forced"] += 1
                routing_confidences.append(1.0)
                continue

            decision = router.route_with_selection(
                emb,
                selection="alpha",
                known_difficulty=problem.difficulty if oracle_difficulty else None,
                known_test_type=problem.test_type or ("functional" if problem.starter_code else "stdin"),
                prompt=problem.prompt,
                signature=problem.signature or "",
            )
            routing_method_counts[decision.method] += 1
            routing_group_counts[decision.selected_group_id] += 1
            routing_confidences.append(float(decision.confidence))
            
            # Parse config — use registry for phase-2 configs that have instruction_prefix.
            # Fall back to prompt_library for cross-run hash resolution.
            config_id_str = decision.selected_config_id
            if config_id_str in _config_registry:
                selected_config = _config_registry[config_id_str]
            else:
                config_parts = config_id_str.split("__")
                if len(config_parts) < 4:
                    print(f"  ERROR: Invalid config_id: {config_id_str}")
                    continue
                # Resolve instruction_prefix from prompt_library if hash suffix present
                ip_text = None
                if len(config_parts) >= 5 and config_parts[4].startswith("ip"):
                    ip_text = _prompt_library.get(config_parts[4][2:])
                selected_config = PipelineConfig(
                    model_id=config_parts[0],
                    template_id=config_parts[1],
                    strategy_id=config_parts[2],
                    sampling_id=config_parts[3],
                    instruction_prefix=ip_text,
                )

            effective_config = selected_config
            if (
                compas_online_force_sampling_id
                or compas_online_force_template_id
                or compas_online_force_strategy_id
                or compas_online_force_no_instruction_prefix
            ):
                # Replay override: keep selected model, optionally force prompt/scaffold/sampling.
                effective_config = PipelineConfig(
                    model_id=selected_config.model_id,
                    template_id=(
                        compas_online_force_template_id
                        if compas_online_force_template_id
                        else selected_config.template_id
                    ),
                    strategy_id=(
                        compas_online_force_strategy_id
                        if compas_online_force_strategy_id
                        else selected_config.strategy_id
                    ),
                    sampling_id=(
                        compas_online_force_sampling_id
                        if compas_online_force_sampling_id
                        else selected_config.sampling_id
                    ),
                    instruction_prefix=(
                        None
                        if compas_online_force_no_instruction_prefix
                        else selected_config.instruction_prefix
                    ),
                )

            routing_plan.append(
                (
                    idx,
                    problem,
                    decision.selected_config_id,
                    effective_config.config_id,
                    effective_config,
                )
            )

        def _record_compas_result(idx, problem, selected_config_id, effective_config_id, result):
            nonlocal completed
            nonlocal total_tokens
            nonlocal total_calls
            nonlocal total_generation_time
            pass_at_1, tokens_total, num_calls, time_gen, _, tokens_in, tokens_out = result
            n_total = max(1, int(n_samples_online))
            n_passed = _infer_n_passed(pass_at_1, n_total)
            compas_test_results[idx - 1] = {
                "problem_id": problem.problem_id,
                "config_id": selected_config_id,
                "effective_config_id": effective_config_id,
                "pass_at_1": pass_at_1,
                "n_passed": n_passed,
                "n_total": n_total,
                "tokens": tokens_total,
                "calls": num_calls,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
            }
            total_tokens += tokens_total
            total_calls += num_calls
            total_generation_time += time_gen
            completed += 1
            if completed == 1 or completed % 5 == 0 or completed == len(routing_plan):
                print(
                    f"  [COMPAS online] {completed}/{len(routing_plan)} "
                    f"problem={problem.problem_id} "
                    f"selected={selected_config_id} effective={effective_config_id} "
                    f"pass={pass_at_1:.3f} tokens_total={total_tokens:,}"
                )
                sys.stdout.flush()

        if compas_two_phase_mode:
            large_plan = [item for item in routing_plan if item[4].model_id == large_model_id]
            small_plan = [item for item in routing_plan if item[4].model_id != large_model_id]

            if large_plan:
                if online_large_compas is None:
                    if large_backend is None:
                        print("  Loading LARGE backend for COMPAS online...")
                        sys.stdout.flush()
                        large_backend = create_backend(
                            model_id=large_model_id,
                            use_quantization=large_quantization,
                        )
                    online_large_compas = _make_eval_fn(
                        large_backend,
                        large_model_id,
                        few_shot_examples,
                        _ds,
                        f"{experiment_tag}_online_compas",
                        cost_multiplier=large_model_cost_multiplier,
                        cost_scaler=large_cost_scaler,
                    )
                for idx, problem, selected_config_id, effective_config_id, effective_config in large_plan:
                    try:
                        result = online_large_compas(problem, effective_config, n_samples_online)
                    except Exception as exc:
                        print(f"  [EVAL_ERROR] {problem.problem_id} {effective_config_id}: {exc}", flush=True)
                        result = (0.0, 0, 0, 0.0, 0, 0, 0)
                    _record_compas_result(idx, problem, selected_config_id, effective_config_id, result)

            online_large_compas = None
            large_evaluator = None
            large_backend = _release_backend("large", large_backend)

            if small_plan:
                if online_eval_compas is None:
                    print("  Loading SMALL backend for COMPAS online...")
                    sys.stdout.flush()
                    small_backend = create_backend(model_id=small_model_id)
                    online_eval_compas = _make_eval_fn(
                        small_backend,
                        small_model_id,
                        few_shot_examples,
                        _ds,
                        f"{experiment_tag}_online_compas",
                    )
                for idx, problem, selected_config_id, effective_config_id, effective_config in small_plan:
                    try:
                        result = online_eval_compas(problem, effective_config, n_samples_online)
                    except Exception as exc:
                        print(f"  [EVAL_ERROR] {problem.problem_id} {effective_config_id}: {exc}", flush=True)
                        result = (0.0, 0, 0, 0.0, 0, 0, 0)
                    _record_compas_result(idx, problem, selected_config_id, effective_config_id, result)
        else:
            for idx, problem, selected_config_id, effective_config_id, effective_config in routing_plan:
                eval_func = _get_compas_eval_fn(effective_config.model_id, online=True)
                try:
                    result = eval_func(problem, effective_config, n_samples_online)
                except Exception as exc:
                    print(f"  [EVAL_ERROR] {problem.problem_id} {effective_config_id}: {exc}", flush=True)
                    result = (0.0, 0, 0, 0.0, 0, 0, 0)
                _record_compas_result(idx, problem, selected_config_id, effective_config_id, result)

        # online_time = LLM generation time only (excludes test execution overhead).
        # time_generation_s is measured per-sample inside generate_code(), before eval.
        online_time = total_generation_time
        compas_test_results = [r for r in compas_test_results if r is not None]
        mean_pass, mean_pass5, mean_pass10, mean_avg8 = _ensure_counts_and_pass_k(
            compas_test_results, n_samples_online
        )
        
        router_info = {
            "version": getattr(router, "version", "v2"),
            "selection": "alpha",
            "k": int(getattr(router, "k", 5)),
            "tau": float(getattr(router, "tau", 0.3)),
            "alpha_easy": float(getattr(router, "alpha_easy", 0.2)),
            "alpha_medium": float(getattr(router, "alpha_medium", 0.5)),
            "alpha_hard": float(getattr(router, "alpha_hard", 0.8)),
            "method_counts": dict(routing_method_counts),
            "group_counts_top10": dict(routing_group_counts.most_common(10)),
            "mean_confidence": (
                float(np.mean(routing_confidences)) if routing_confidences else 0.0
            ),
        }
        results["compas"]["metadata"]["router"] = router_info
        results["compas"]["metadata"]["online_sampling_override"] = (
            compas_online_force_sampling_id or None
        )
        results["compas"]["metadata"]["online_template_override"] = (
            compas_online_force_template_id or None
        )
        results["compas"]["metadata"]["online_strategy_override"] = (
            compas_online_force_strategy_id or None
        )
        results["compas"]["metadata"]["online_instruction_prefix_override"] = (
            "none" if compas_online_force_no_instruction_prefix else None
        )

        results["compas"]["online_time_s"] = online_time
        results["compas"]["online_tokens"] = total_tokens
        results["compas"]["online_calls"] = total_calls
        results["compas"]["mean_pass_at_1"] = mean_pass
        results["compas"]["mean_pass_at_5"] = mean_pass5
        results["compas"]["mean_pass_at_10"] = mean_pass10
        results["compas"]["mean_avg_at_8"] = mean_avg8
        results["compas"]["test_results"] = compas_test_results
        
        print(
            "  COMPAS online: "
            f"pass@1={mean_pass:.3f}, pass@5={mean_pass5:.3f}, pass@10={mean_pass10:.3f}, avg@8={mean_avg8:.3f}, "
            f"tokens={total_tokens:,}, calls={total_calls}"
        )
        sys.stdout.flush()

    
    # Method 3: global configuration tuner
    if not skip_promisetune and "promisetune" in results and not results["promisetune"].get("skipped"):
        print("\n" + "-" * 80)
        print(f"Method 3: PromiseTune (Online)")
        print("-" * 80)
        sys.stdout.flush()
        
        online_start = time.time()
        
        # Select config from Pareto front (α=0.5)
        selected_config = promisetune_online(pareto_front=promisetune_pareto, alpha=0.5)
        
        promisetune_test_results = []
        total_tokens = 0
        total_calls = 0
        total_generation_time = 0.0
        
        for idx, problem in enumerate(test_problems, start=1):
            # Always use n_samples_online for fair comparison across methods
            n_eval = n_samples_online

            # Use appropriate evaluator based on model_id (per-method online evaluator)
            eval_func = online_large_promisetune if (online_large_promisetune and selected_config.model_id == large_model_id) else online_eval_promisetune

            try:
                result = eval_func(problem, selected_config, n_eval)
            except Exception as exc:
                print(f"  [EVAL_ERROR] {problem.problem_id} {selected_config.config_id}: {exc}", flush=True)
                result = (0.0, 0, 0, 0.0, 0, 0, 0)
            pass_at_1, tokens_total, num_calls, time_gen, _, tokens_in, tokens_out = result
            n_total = max(1, int(n_eval))
            n_passed = _infer_n_passed(pass_at_1, n_total)

            promisetune_test_results.append({
                "problem_id": problem.problem_id,
                "config_id": selected_config.config_id,
                "pass_at_1": pass_at_1,
                "n_passed": n_passed,
                "n_total": n_total,
                "tokens": tokens_total,
                "calls": num_calls,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
            })
            total_tokens += tokens_total
            total_calls += num_calls
            total_generation_time += time_gen
            if idx == 1 or idx % 5 == 0 or idx == len(test_problems):
                print(
                    f"  [PromiseTune online] {idx}/{len(test_problems)} "
                    f"problem={problem.problem_id} config={selected_config.config_id} "
                    f"pass={pass_at_1:.3f} tokens_total={total_tokens:,}"
                )
                sys.stdout.flush()
        
        # online_time = LLM generation time only (excludes test execution overhead).
        # time_generation_s is measured per-sample inside generate_code(), before eval.
        online_time = total_generation_time
        mean_pass, mean_pass5, mean_pass10, mean_avg8 = _ensure_counts_and_pass_k(
            promisetune_test_results, n_samples_online
        )
        
        results["promisetune"]["online_time_s"] = online_time
        results["promisetune"]["online_tokens"] = total_tokens
        results["promisetune"]["online_calls"] = total_calls
        results["promisetune"]["mean_pass_at_1"] = mean_pass
        results["promisetune"]["mean_pass_at_5"] = mean_pass5
        results["promisetune"]["mean_pass_at_10"] = mean_pass10
        results["promisetune"]["mean_avg_at_8"] = mean_avg8
        results["promisetune"]["test_results"] = promisetune_test_results
        
        print(
            f"  PromiseTune online: "
            f"pass@1={mean_pass:.3f}, pass@5={mean_pass5:.3f}, pass@10={mean_pass10:.3f}, avg@8={mean_avg8:.3f}, "
            f"tokens={total_tokens:,}, calls={total_calls}"
        )
        sys.stdout.flush()


    # Method 5: EcoTune
    if not skip_ecotune and "ecotune" in results and not results["ecotune"].get("skipped"):
        print("\n" + "-" * 80)
        print("Method 5: EcoTune (Online)")
        print("-" * 80)
        sys.stdout.flush()

        config_parts = results["ecotune"]["best_config_id"].split("__")
        selected_config = PipelineConfig(
            model_id=config_parts[0],
            template_id=config_parts[1],
            strategy_id=config_parts[2],
            sampling_id=config_parts[3],
        )
        ecotune_test_results = []
        total_tokens = 0
        total_calls = 0
        total_generation_time = 0.0

        for idx, problem in enumerate(test_problems, start=1):
            eval_func = (
                online_large_ecotune
                if (online_large_ecotune and selected_config.model_id == large_model_id)
                else online_eval_ecotune
            )
            try:
                result = eval_func(problem, selected_config, n_samples_online)
            except Exception as exc:
                print(f"  [EVAL_ERROR] {problem.problem_id} {selected_config.config_id}: {exc}", flush=True)
                result = (0.0, 0, 0, 0.0, 0, 0, 0)
            pass_at_1, tokens_total, num_calls, time_gen, _, tokens_in, tokens_out = result
            n_total = max(1, int(n_samples_online))
            n_passed = _infer_n_passed(pass_at_1, n_total)
            ecotune_test_results.append(
                {
                    "problem_id": problem.problem_id,
                    "config_id": selected_config.config_id,
                    "pass_at_1": pass_at_1,
                    "n_passed": n_passed,
                    "n_total": n_total,
                    "tokens": tokens_total,
                    "calls": num_calls,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                }
            )
            total_tokens += tokens_total
            total_calls += num_calls
            total_generation_time += time_gen
            if idx == 1 or idx % 5 == 0 or idx == len(test_problems):
                print(
                    f"  [EcoTune online] {idx}/{len(test_problems)} "
                    f"problem={problem.problem_id} config={selected_config.config_id} "
                    f"pass={pass_at_1:.3f} tokens_total={total_tokens:,}",
                    flush=True,
                )

        online_time = total_generation_time
        mean_pass, mean_pass5, mean_pass10, mean_avg8 = _ensure_counts_and_pass_k(
            ecotune_test_results, n_samples_online
        )
        results["ecotune"]["online_time_s"] = online_time
        results["ecotune"]["online_tokens"] = total_tokens
        results["ecotune"]["online_calls"] = total_calls
        results["ecotune"]["mean_pass_at_1"] = mean_pass
        results["ecotune"]["mean_pass_at_5"] = mean_pass5
        results["ecotune"]["mean_pass_at_10"] = mean_pass10
        results["ecotune"]["mean_avg_at_8"] = mean_avg8
        results["ecotune"]["test_results"] = ecotune_test_results
        print(
            "  EcoTune online: "
            f"pass@1={mean_pass:.3f}, pass@5={mean_pass5:.3f}, pass@10={mean_pass10:.3f}, avg@8={mean_avg8:.3f}, "
            f"tokens={total_tokens:,}, calls={total_calls}"
        )
        sys.stdout.flush()

    # Method 6: RouteLLM
    if not skip_routellm and "routellm" in results and not results["routellm"].get("skipped"):
        print("\n" + "-" * 80)
        print("Method 6: RouteLLM (Online)")
        print("-" * 80)
        sys.stdout.flush()
        
        online_start = time.time()
        
        test_embeddings = []
        for problem in test_problems:
            emb = embedding_model.embed_problem(
                problem.prompt,
                problem.signature,
                dataset="livecodebench"
            )
            test_embeddings.append(emb)
        test_embeddings = np.array(test_embeddings)
        
        routellm_test_results = [None] * len(test_problems)
        total_tokens = 0
        total_calls = 0
        total_generation_time = 0.0
        
        def embed_problem_for_routing(problem: CodeProblem):
            """Embedding function for routing (uses pre-computed embeddings)."""
            idx = test_problems.index(problem)
            return test_embeddings[idx]
        
        routing_plan = []
        for idx, problem in enumerate(test_problems):
            selected_model_id, selected_config = routellm_online(
                test_problem=problem,
                routing_data=routellm_data,
                embedding_func=embed_problem_for_routing,
            )
            routing_plan.append((idx, problem, selected_model_id, selected_config))

        small_plan = [x for x in routing_plan if x[2] == small_model_id]
        large_plan = [x for x in routing_plan if x[2] == large_model_id]
        print(
            f"  Route decisions: SMALL={len(small_plan)}, LARGE={len(large_plan)}",
            flush=True,
        )

        # Online Testing Phase. Record the outcome of applying the selected configuration to this task.
        def _record_route_result(
            index: int,
            problem: CodeProblem,
            selected_model_id: str,
            selected_config: PipelineConfig,
            result_tuple,
            done: int,
        ):
            nonlocal total_tokens, total_calls, total_generation_time
            pass_at_1, tokens_total, num_calls, time_gen, _, tokens_in, tokens_out = result_tuple
            n_total = max(1, int(n_samples_online))
            n_passed = _infer_n_passed(pass_at_1, n_total)
            routellm_test_results[index] = {
                "problem_id": problem.problem_id,
                "model_id": selected_model_id,
                "config_id": selected_config.config_id,
                "pass_at_1": pass_at_1,
                "n_passed": n_passed,
                "n_total": n_total,
                "tokens": tokens_total,
                "calls": num_calls,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
            }
            total_tokens += tokens_total
            total_calls += num_calls
            total_generation_time += time_gen
            if done == 1 or done % 5 == 0 or done == len(test_problems):
                print(
                    f"  [RouteLLM online] {done}/{len(test_problems)} "
                    f"problem={problem.problem_id} model={selected_model_id} "
                    f"pass={pass_at_1:.3f} tokens_total={total_tokens:,}"
                )
                sys.stdout.flush()

        completed = 0
        if routellm_two_phase_mode:
            # Keep one model in memory at a time: LARGE batch, then SMALL batch.
            if large_plan:
                if online_large_routellm is None:
                    if large_backend is None:
                        print("  Loading LARGE backend for RouteLLM online...")
                        sys.stdout.flush()
                        large_backend = create_backend(
                            model_id=large_model_id,
                            use_quantization=large_quantization,
                        )
                    online_large_routellm = _make_eval_fn(
                        large_backend,
                        large_model_id,
                        few_shot_examples,
                        _ds,
                        f"{experiment_tag}_online_routellm",
                        cost_multiplier=large_model_cost_multiplier,
                        cost_scaler=large_cost_scaler,
                    )
                for index, problem, selected_model_id, selected_config in large_plan:
                    completed += 1
                    n_eval = n_samples_online
                    try:
                        result = online_large_routellm(problem, selected_config, n_eval)
                    except Exception as exc:
                        print(f"  [EVAL_ERROR] {problem.problem_id} {selected_config.config_id}: {exc}", flush=True)
                        result = (0.0, 0, 0, 0.0, 0, 0, 0)
                    _record_route_result(
                        index, problem, selected_model_id, selected_config, result, completed
                    )

            online_large_routellm = None
            large_evaluator = None
            large_backend = _release_backend("large", large_backend)

            if small_plan:
                if online_eval_routellm is None:
                    print("  Loading SMALL backend for RouteLLM online...")
                    sys.stdout.flush()
                    small_backend = create_backend(model_id=small_model_id)
                    online_eval_routellm = _make_eval_fn(
                        small_backend,
                        small_model_id,
                        few_shot_examples,
                        _ds,
                        f"{experiment_tag}_online_routellm",
                    )
                for index, problem, selected_model_id, selected_config in small_plan:
                    completed += 1
                    n_eval = n_samples_online
                    try:
                        result = online_eval_routellm(problem, selected_config, n_eval)
                    except Exception as exc:
                        print(f"  [EVAL_ERROR] {problem.problem_id} {selected_config.config_id}: {exc}", flush=True)
                        result = (0.0, 0, 0, 0.0, 0, 0, 0)
                    _record_route_result(
                        index, problem, selected_model_id, selected_config, result, completed
                    )
        else:
            for index, problem, selected_model_id, selected_config in routing_plan:
                completed += 1
                n_eval = n_samples_online
                eval_func = (
                    online_large_routellm
                    if (online_large_routellm and selected_model_id == large_model_id)
                    else online_eval_routellm
                )
                try:
                    result = eval_func(problem, selected_config, n_eval)
                except Exception as exc:
                    print(f"  [EVAL_ERROR] {problem.problem_id} {selected_config.config_id}: {exc}", flush=True)
                    result = (0.0, 0, 0, 0.0, 0, 0, 0)
                _record_route_result(
                    index, problem, selected_model_id, selected_config, result, completed
                )
        
        # online_time = LLM generation time only (excludes test execution overhead).
        # time_generation_s is measured per-sample inside generate_code(), before eval.
        online_time = total_generation_time
        routellm_test_results = [r for r in routellm_test_results if r is not None]
        mean_pass, mean_pass5, mean_pass10, mean_avg8 = _ensure_counts_and_pass_k(
            routellm_test_results, n_samples_online
        )
        total_tokens = sum(r["tokens"] for r in routellm_test_results)
        total_calls = sum(r["calls"] for r in routellm_test_results)
        
        results["routellm"]["online_time_s"] = online_time
        results["routellm"]["online_tokens"] = total_tokens
        results["routellm"]["online_calls"] = total_calls
        results["routellm"]["mean_pass_at_1"] = mean_pass
        results["routellm"]["mean_pass_at_5"] = mean_pass5
        results["routellm"]["mean_pass_at_10"] = mean_pass10
        results["routellm"]["mean_avg_at_8"] = mean_avg8
        results["routellm"]["test_results"] = routellm_test_results
        
        print(
            "  RouteLLM online: "
            f"pass@1={mean_pass:.3f}, pass@5={mean_pass5:.3f}, pass@10={mean_pass10:.3f}, avg@8={mean_avg8:.3f}, "
            f"tokens={total_tokens:,}, calls={total_calls}"
        )
        sys.stdout.flush()
    
    _print_method_summary(results, evaluation_mode)
    _attach_meta_and_save_results(
        results=results,
        output_dir=output_dir,
        evaluation_mode=evaluation_mode,
        is_two_model=is_two_model,
        small_model_id=small_model_id,
        large_model_id=large_model_id,
        resolved_model_expansion_model_ids=resolved_model_expansion_model_ids,
        use_model_expansion=use_model_expansion,
        max_tokens=max_tokens,
        model_probe_budget_ratio=model_probe_budget_ratio,
        group_refinement_budget_ratio=group_refinement_budget_ratio,
        model_expansion_budget_ratio=model_expansion_budget_ratio,
        enforce_model_probe_difficulty_split=enforce_model_probe_difficulty_split,
        use_reported_design=use_reported_design,
        n_train=n_train,
        n_test=n_test,
        train_version=train_version,
        test_version=test_version,
        problem_type=problem_type,
        n_samples_online=n_samples_online,
        seed=seed,
        experiment_tag=experiment_tag,
        cache_dataset_path=cache_dataset_path,
        progress=progress,
        effective_cost_normalization=effective_cost_normalization,
        large_model_cost_multiplier=large_model_cost_multiplier,
        price_ratio_meta=price_ratio_meta,
        model_expansion_model_cost_specs=model_expansion_model_cost_specs,
    )

    _release_workflow_backends(
        small_backend=small_backend,
        large_backend=large_backend,
        extra_compas_backends=extra_compas_backends,
        extra_compas_offline_eval_map=extra_compas_offline_eval_map,
        extra_compas_online_eval_map=extra_compas_online_eval_map,
    )
    
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LiveCodeBench effectiveness Full Workflow")
    parser.add_argument("--dataset", type=str, default="livecodebench",
                        choices=["livecodebench"],
                        help="Benchmark dataset (default: livecodebench)")
    parser.add_argument("--n-train", type=int, default=20, help="Number of training problems")
    parser.add_argument("--n-test", type=int, default=10, help="Number of test problems")
    parser.add_argument(
        "--train-version",
        type=str,
        default="release_v5",
        help="LiveCodeBench split for training/offline search (functional-only)",
    )
    parser.add_argument(
        "--test-version",
        type=str,
        default="v6",
        help="LiveCodeBench split for test/online evaluation (functional-only)",
    )
    parser.add_argument(
        "--problem-type",
        type=str,
        default="functional",
        choices=["functional", "all"],
        help="Problem types to use for train and test: 'functional' (LeetCode only) or 'all' (functional + stdin)",
    )
    parser.add_argument("--model-id", type=str, default="deepseek-v4-flash", help="Model for global baselines")
    parser.add_argument("--small-model-id", type=str, default=None, help="Small model for RouteLLM/COMPAS")
    parser.add_argument("--large-model-id", type=str, default=None, help="Large model for RouteLLM/PromiseTune")
    parser.add_argument("--n-samples", type=int, default=1, help="Samples per evaluation (offline)")
    parser.add_argument("--n-samples-online", type=int, default=10, help="Samples per evaluation (online)")
    parser.add_argument("--max-tokens", type=int, default=100000, help="Token budget B_train (shared)")
    parser.add_argument("--output-dir", type=str, default="results/lcb_v6_seed42_full", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip-compas", action="store_true", help="Skip COMPAS method")
    parser.add_argument(
        "--oracle-difficulty",
        dest="oracle_difficulty",
        action="store_true",
        default=True,
        help=(
            "Use the dataset-provided difficulty label for routing (DEFAULT: on). "
            "This matches SWE-bench, which always routes by the given Easy/Medium/Hard "
            "label and never predicts it."
        ),
    )
    parser.add_argument(
        "--predict-difficulty",
        dest="oracle_difficulty",
        action="store_false",
        help=(
            "Ablation only: predict difficulty via k-NN/classifier instead of using "
            "the given label, to isolate routing-prediction error from config quality. "
            "Not the default; SWE-bench has no equivalent of this ablation."
        ),
    )
    parser.add_argument(
        "--model-pool",
        type=str,
        default="",
        help="Comma-separated model IDs for COMPAS pool (first model = base for Stage 1). "
             "If empty, falls back to --small-model-id.",
    )
    parser.add_argument("--phase2-mini-batch-size", type=int, default=20,
                        help="Phase2: problems per iteration mini-batch")
    parser.add_argument("--phase2-gate-batch-size", type=int, default=20,
                        help="Phase2: holdout gate batch size")
    parser.add_argument("--phase2-gate-min-extra-solved", type=int, default=1,
                        help="Phase2: minimum additional solved gate problems required for acceptance")
    parser.add_argument("--phase2-reflect-max-failures", type=int, default=10,
                        help="Phase2: max failure examples passed to reflection model")
    parser.add_argument("--phase2-reflect-max-successes", type=int, default=10,
                        help="Phase2: max success examples passed to reflection model")
    parser.add_argument("--phase2-reflect-leaderboard-size", type=int, default=3,
                        help="Phase2: number of historical leaderboard entries passed to reflection model")
    parser.add_argument("--phase2-round-trace-dump", action="store_true", default=True,
                        help="Phase2: dump round-level trace jsonl files")
    parser.add_argument("--no-phase2-round-trace-dump", dest="phase2_round_trace_dump", action="store_false",
                        help="Phase2: disable round-level trace dumps")
    parser.add_argument("--phase2-round-trace-mode", type=str, default="compact", choices=["compact", "full"],
                        help="Phase2: round trace verbosity mode")
    parser.add_argument("--no-phase2-round-trace-full-on-error", dest="phase2_round_trace_full_on_error", action="store_false",
                        help="Phase2: in compact mode, do not include full prompt/raw snapshot on error")
    parser.add_argument("--phase2-round-trace-full-on-error", dest="phase2_round_trace_full_on_error", action="store_true",
                        help="Phase2: in compact mode, include full prompt/raw snapshot on error")
    parser.set_defaults(phase2_round_trace_full_on_error=True)
    parser.add_argument("--phase2-history-pack-path", type=str, default="results/seed_history/phase2_history_pack.json",
                        help="Phase2: path to manual difficulty+type phase-2 history pack JSON")
    parser.add_argument("--skip-promisetune", action="store_true", help="Skip PromiseTune")
    parser.add_argument("--skip-ecotune", action="store_true", help="Skip EcoTune")
    parser.add_argument("--skip-routellm", action="store_true", help="Skip RouteLLM")
    parser.add_argument("--tune-model-size", action="store_true", help="Include model size in PromiseTune")
    parser.add_argument("--ecotune-min-problems", type=int, default=18,
                        help="EcoTune minimum fidelity in #train problems")
    parser.add_argument("--ecotune-eta", type=int, default=3,
                        help="EcoTune fidelity escalation factor")
    parser.add_argument("--ecotune-threshold", type=float, default=0.9,
                        help="EcoTune full-fidelity jump threshold")
    parser.add_argument("--ecotune-candidates-per-iter", type=int, default=256,
                        help="EcoTune candidate configs considered per iteration")
    parser.add_argument("--large-quantization", type=str, default=None, choices=["4bit", "8bit"],
                        help="Quantization for large model")
    parser.add_argument("--model-probe-budget-ratio", type=float, default=0.0,
                        help="COMPAS phase-1 model-selection budget ratio; 0 uses the reported 10%% default")
    parser.add_argument("--experiment-tag", type=str, default="lcb_v6_seed42_full",
                        help="Unique experiment tag for dataset cache scoping")
    parser.add_argument("--resume", action="store_true", help="Deprecated: cache reuse is always on")
    parser.add_argument("--dataset-path", type=str, default="results/evaluation_dataset.jsonl",
                        help="Shared evaluation cache JSONL path")
    parser.add_argument("--strict-cache-replay", action="store_true",
                        help="COMPAS only: abort offline search on first cache miss")
    parser.add_argument(
        "--compas-online-force-sampling-id",
        type=str,
        default="",
        help=(
            "Replay-only: override online COMPAS sampling_id while keeping selected "
            "model/template/strategy/instruction_prefix (e.g. t1.0_p1.0_f0.0)"
        ),
    )
    parser.add_argument(
        "--compas-online-force-template-id",
        type=str,
        default="",
        help="Replay-only: override online COMPAS template_id (e.g. zero_shot)",
    )
    parser.add_argument(
        "--compas-online-force-strategy-id",
        type=str,
        default="",
        help="Replay-only: override online COMPAS strategy_id (e.g. single_pass)",
    )
    parser.add_argument(
        "--compas-online-force-no-instruction-prefix",
        action="store_true",
        help="Replay-only: clear online COMPAS instruction_prefix",
    )
    parser.add_argument(
        "--router-strategy",
        type=str,
        default="xgboost",
        choices=["knn", "xgboost"],
        help="Online routing strategy: 'knn' (k-NN difficulty prediction) or "
             "'xgboost' (default; per-type XGBoost classifier trained on train difficulties)",
    )
    parser.add_argument("--router-raw-budget", action="store_true",
                        help="Charge both models and cache hits by raw input and output tokens")
    parser.add_argument("--large-model-cost-multiplier", type=float, default=0.0,
                        help="FLOPs-normalised cost multiplier for large-model evaluations "
                             "(0 = auto-compute as large_params/small_params; default 0 = auto)")
    parser.add_argument(
        "--cost-normalization",
        type=str,
        default="auto",
        choices=["auto", "price_ratio", "param_ratio", "none"],
        help="Cost normalization strategy for multi-model runs",
    )
    args = parser.parse_args()
    model_pool_list = [mid.strip() for mid in args.model_pool.split(",") if mid.strip()] or None

    run_lcb_workflow(
        n_train=args.n_train,
        n_test=args.n_test,
        train_version=args.train_version,
        test_version=args.test_version,
        dataset=args.dataset,
        model_id=args.model_id,
        small_model_id=args.small_model_id,
        large_model_id=args.large_model_id,
        model_expansion_model_ids=None,
        n_samples=args.n_samples,
        n_samples_online=args.n_samples_online,
        max_tokens=args.max_tokens,
        n_clusters=5,
        model_probe_n_pop=20,
        model_probe_n_gen=10,
        group_refinement_n_gen=10,
        output_dir=args.output_dir,
        seed=args.seed,
        skip_compas=args.skip_compas,
        skip_promisetune=args.skip_promisetune,
        skip_ecotune=args.skip_ecotune,
        skip_routellm=args.skip_routellm,
        use_model_expansion=False,
        skip_group_refinement=False,
        use_reported_design=True,
        tune_model_size=args.tune_model_size,
        ecotune_min_problems=args.ecotune_min_problems,
        ecotune_eta=args.ecotune_eta,
        ecotune_threshold=args.ecotune_threshold,
        ecotune_candidates_per_iter=args.ecotune_candidates_per_iter,
        large_quantization=args.large_quantization,
        model_probe_budget_ratio=args.model_probe_budget_ratio,
        group_refinement_budget_ratio=0.0,
        model_expansion_budget_ratio=0.0,
        enforce_model_probe_difficulty_split=False,
        experiment_tag=args.experiment_tag,
        resume=args.resume,
        dataset_path=args.dataset_path,
        strict_cache_replay=args.strict_cache_replay,
        compas_online_force_sampling_id=args.compas_online_force_sampling_id,
        compas_online_force_template_id=args.compas_online_force_template_id,
        compas_online_force_strategy_id=args.compas_online_force_strategy_id,
        compas_online_force_no_instruction_prefix=args.compas_online_force_no_instruction_prefix,
        large_model_cost_multiplier=args.large_model_cost_multiplier,
        cost_normalization=args.cost_normalization,
        router_raw_budget=args.router_raw_budget,
        problem_type=args.problem_type,
        compas_version="v3",
        oracle_difficulty=args.oracle_difficulty,
        model_pool=model_pool_list,
        phase2_mini_batch_size=args.phase2_mini_batch_size,
        phase2_gate_batch_size=args.phase2_gate_batch_size,
        phase2_gate_min_extra_solved=args.phase2_gate_min_extra_solved,
        phase2_reflect_max_failures=args.phase2_reflect_max_failures,
        phase2_reflect_max_successes=args.phase2_reflect_max_successes,
        phase2_reflect_leaderboard_size=args.phase2_reflect_leaderboard_size,
        phase2_round_trace_dump=args.phase2_round_trace_dump,
        phase2_round_trace_mode=args.phase2_round_trace_mode,
        phase2_round_trace_full_on_error=args.phase2_round_trace_full_on_error,
        phase2_history_pack_path=args.phase2_history_pack_path,
        router_strategy=args.router_strategy,
    )
