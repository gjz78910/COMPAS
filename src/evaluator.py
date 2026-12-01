"""Shared evaluation function for all experiments.

Provides a unified interface for evaluating code generation configs with:
- Dataset caching (check before evaluate, save after)
- Consistent return format
- Support for all model optimizations (flash attention, quantization)
"""

import json
import time
import textwrap
import os
from typing import Optional, Callable

from src.config import PipelineConfig
from src.costing import cost_trace_fields
from src.data import CodeProblem
from src.evaluate import (
    batch_evaluate_direct,
    batch_evaluate_livecodebench,
)
from src.evaluation_dataset import EvaluationDataset, get_dataset
from src.failure_log import append_compile_failure
from src.utils import compile_check


def _expects_solution_class(problem: CodeProblem) -> bool:
    """True when functional evaluation expects methods under class Solution."""
    signature = (problem.signature or "").strip()
    starter = problem.starter_code or ""
    return (
        starter != ""
        and "class Solution" in starter
        and signature.startswith("def ")
        and "(self" in signature
    )


def _combine_starter_code(problem: CodeProblem, generated_code: str) -> str:
    """Combine function signature with generated code for functional problems.
    
    LiveCodeBench starter_code can include class wrappers. For synthesis, we only
    need a callable function body/signature pair for compile/eval.
    
    Args:
        problem: Code problem (may have starter_code)
        generated_code: Generated code from model
        
    Returns:
        Complete code (starter_code + generated_code if starter_code exists, else generated_code)
    """
    if not problem.signature:
        return generated_code

    stripped = generated_code.strip()
    if stripped.startswith("class "):
        return stripped

    if stripped.startswith("def "):
        # Functional LCB problems may require `class Solution` wrappers.
        # If model returns a bare `def foo(self, ...)`, wrap it as a class method.
        first_line = stripped.splitlines()[0].strip()
        if _expects_solution_class(problem) and "(self" in first_line:
            indented = "\n".join(
                ("    " + line) if line.strip() else "" for line in stripped.split("\n")
            )
            return f"class Solution:\n{indented}"
        return stripped

    starter = problem.signature.strip().rstrip(":")
    if not starter.startswith("def "):
        return stripped

    body = textwrap.dedent(stripped).strip("\n") or "pass"

    if _expects_solution_class(problem):
        method_body = "\n".join(
            ("        " + line) if line.strip() else "" for line in body.split("\n")
        )
        return f"class Solution:\n    {starter}:\n{method_body}"

    function_body = "\n".join(
        ("    " + line) if line.strip() else "" for line in body.split("\n")
    )
    return f"{starter}:\n{function_body}"


def _sanitize_path_component(value: str) -> str:
    """Convert arbitrary IDs to filesystem-safe path components."""
    safe = [
        ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_"
        for ch in (value or "")
    ]
    out = "".join(safe).strip("._")
    return out[:120] if out else "unknown"


def _save_failed_case_artifacts(
    base_dir: str,
    problem: CodeProblem,
    config: PipelineConfig,
    model_id: str,
    n_samples: int,
    pass_at_1: float,
    compile_errors: int,
    sample_records: list[dict],
    experiment_name: Optional[str],
) -> None:
    """Save failed generated samples for debugging and manual replay."""
    ts_ms = int(time.time() * 1000)
    case_dir = os.path.join(
        base_dir,
        _sanitize_path_component(model_id),
        _sanitize_path_component(problem.problem_id),
        _sanitize_path_component(config.config_id),
        str(ts_ms),
    )
    os.makedirs(case_dir, exist_ok=True)

    metadata = {
        "problem_id": problem.problem_id,
        "dataset": problem.dataset,
        "split": problem.split,
        "model_id": model_id,
        "config_id": config.config_id,
        "template_id": config.template_id,
        "strategy_id": config.strategy_id,
        "sampling_id": config.sampling_id,
        "entry_point": problem.entry_point,
        "signature": problem.signature,
        "lcb_func_name": problem.lcb_func_name,
        "n_samples": n_samples,
        "pass_at_1": pass_at_1,
        "compile_errors": compile_errors,
        "experiment_name": experiment_name,
        "saved_at_unix_ms": ts_ms,
        "samples": [
            {
                "sample_index": rec.get("sample_index"),
                "compile_ok": rec.get("compile_ok"),
                "passed": rec.get("passed"),
                "generation_error": rec.get("generation_error"),
                "extracted_code_file": f"sample_{rec.get('sample_index')}_extracted.py",
                "combined_code_file": f"sample_{rec.get('sample_index')}_combined.py",
            }
            for rec in sample_records
        ],
    }

    with open(os.path.join(case_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    for rec in sample_records:
        sample_index = rec.get("sample_index", 0)
        extracted_code = rec.get("extracted_code", "") or ""
        combined_code = rec.get("combined_code", "") or ""
        with open(
            os.path.join(case_dir, f"sample_{sample_index}_extracted.py"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(extracted_code)
        with open(
            os.path.join(case_dir, f"sample_{sample_index}_combined.py"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(combined_code)


def create_evaluator(
    model_id: str,
    few_shot_examples: Optional[list[dict]] = None,
    use_flash_attention: bool = True,
    use_quantization: Optional[str] = None,
    dataset: Optional[EvaluationDataset] = None,
    experiment_name: Optional[str] = None,
    save_failed_samples_dir: Optional[str] = None,
) -> Callable:
    """Create an evaluation function for a given model.

    Args:
        model_id: Model ID
        few_shot_examples: Few-shot examples for chain_of_thought template
        use_flash_attention: If True, use Flash Attention 2 (for large models)
        use_quantization: If "4bit" or "8bit", use quantization (for large models)
        dataset: EvaluationDataset instance (if None, uses global dataset)
        experiment_name: Name of experiment for dataset records
        save_failed_samples_dir: If set, save extracted+combined code for failed evaluations

    Returns:
        Function (problem, config, n_samples) -> (pass_at_1, tokens_total, num_calls_total, time_generation_s, compile_errors)
        or (problem, config_tuple, n_samples) -> (pass_at_1, tokens_total, num_calls_total) for backward compatibility
    """
    # Import local backend lazily to avoid heavy torch import at module import time.
    from src.generate import create_backend, generate_code

    backend = create_backend(
        model_id=model_id,
        use_flash_attention=use_flash_attention,
        use_quantization=use_quantization,
    )
    
    if dataset is None:
        dataset = get_dataset()
    failure_log_path = os.path.join(
        os.path.dirname(dataset.dataset_path),
        "compile_failures.jsonl",
    )
    # Read generation cap from env (same source as generate.py uses at inference time)
    _max_new_tokens: Optional[int] = None
    _mnt_env = os.environ.get("COMPAS_MAX_NEW_TOKENS", "").strip()
    if _mnt_env:
        try:
            _parsed = int(_mnt_env)
            if _parsed > 0:
                _max_new_tokens = _parsed
        except ValueError:
            pass
    # When set, cache lookups accept any cached result regardless of token cap.
    # Generation still uses COMPAS_MAX_NEW_TOKENS. Useful when re-running on a
    # different GPU where prior results used a different cap.
    _cache_ignore_mnt = bool(os.environ.get("COMPAS_CACHE_IGNORE_MAX_TOKENS", "").strip())
    _cache_max_new_tokens = None if _cache_ignore_mnt else _max_new_tokens

    max_retries = 3
    retry_backoff_s = 10.0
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
    
    def evaluate_fn(problem: CodeProblem, config_or_tuple, n_samples: int):
        """Evaluate a config on a problem.
        
        Args:
            problem: Code problem to evaluate
            config_or_tuple: Either PipelineConfig or (template_id, strategy_id, sampling_id) tuple
            n_samples: Number of samples to generate
            
        Returns:
            Tuple of (pass_at_1, tokens_total, num_calls_total, time_generation_s, compile_errors)
            or (pass_at_1, tokens_total, num_calls_total) if config is a tuple (backward compat)
        """
        # Handle both PipelineConfig and tuple format
        if isinstance(config_or_tuple, PipelineConfig):
            actual_config = config_or_tuple
            return_tuple = False
        else:
            # Tuple format: (template_id, strategy_id, sampling_id)
            template_id, strategy_id, sampling_id = config_or_tuple
            actual_config = PipelineConfig(
                model_id=model_id,
                template_id=template_id,
                strategy_id=strategy_id,
                sampling_id=sampling_id,
            )
            return_tuple = True
        
        # Respect model's minimum n_samples only for thinking models (n>=10 needed for
        # meaningful pass@k estimates). Non-thinking greedy models: honour the caller's
        # n_samples exactly so n=1 runs don't silently expand to default_n_samples.
        if actual_config.model_info.enable_thinking:
            n_samples = max(n_samples, actual_config.model_info.default_n_samples)
        requested_n_samples = max(1, int(n_samples))
        effective_n_samples = requested_n_samples
        temp0_single_sample_mode = False
        try:
            temperature = float(actual_config.sampling_params.temperature)
        except Exception:
            temperature = None
        if (
            requested_n_samples > 1
            and temperature is not None
            and abs(temperature) < 1e-12
        ):
            effective_n_samples = 1
            temp0_single_sample_mode = True

        def _mk_trace_from_sample_records(
            *,
            pass_at_1_value: float,
            compile_errors_value: int,
            sample_records_value: list[dict],
            generation_time_s: float,
        ) -> dict:
            first_failure = next((r for r in sample_records_value if not bool(r.get("passed"))), None)
            first_success = next((r for r in sample_records_value if bool(r.get("passed"))), None)
            focus = first_failure or first_success or {}
            fail_code = str((first_failure or {}).get("fail_code") or "")
            err_msg = str((first_failure or {}).get("failure_detail", {}).get("exception_msg") or "").strip()
            if first_failure is None:
                error_msg = "passed"
            elif fail_code:
                error_msg = fail_code if not err_msg else f"{fail_code}: {err_msg}"
            else:
                error_msg = "tests_failed"
            failure_detail = (first_failure or {}).get("failure_detail") or {}
            return {
                "test_pass_ratio": float(pass_at_1_value),
                "runtime_s": float(generation_time_s),
                **cost_trace_fields(
                    actual_config.model_id,
                    total_tokens_in,
                    total_tokens_out,
                    runtime_s=generation_time_s,
                    fallback_source="tokens",
                ),
                "generated_code": (focus.get("combined_code") or focus.get("extracted_code") or ""),
                "error_msg": error_msg,
                "compile_errors": int(compile_errors_value or 0),
                "fail_code": str(failure_detail.get("fail_code") or ("PASSED" if first_failure is None else "UNKNOWN_FAIL")),
                "fail_kind": str(failure_detail.get("fail_kind") or ""),
                "fail_case_idx": failure_detail.get("fail_case_idx"),
                "fail_input_snippet": str(failure_detail.get("fail_input_snippet") or ""),
                "expected_snippet": str(failure_detail.get("expected_snippet") or ""),
                "predicted_snippet": str(failure_detail.get("predicted_snippet") or ""),
                "exception_type": str(failure_detail.get("exception_type") or ""),
                "exception_msg": str(failure_detail.get("exception_msg") or ""),
                "failed_cases": list(failure_detail.get("failed_cases") or [])[:10],
            }

        cache_disabled = bool(os.environ.get("COMPAS_DISABLE_DATASET_CACHE", "").strip())
        # Check dataset first (with experiment_name filter to avoid mixing setups)
        record = None
        if not cache_disabled:
            record = dataset.get_evaluation(
                problem_id=problem.problem_id,
                config_id=actual_config.config_id,
                model_id=model_id,
                n_samples=requested_n_samples,
                experiment_name=experiment_name,
                dataset=problem.dataset,
                max_new_tokens=_cache_max_new_tokens,
            )
        if record:
            if return_tuple:
                return record.pass_at_1, record.tokens_total, record.num_calls_total
            else:
                compile_errors = record.compile_errors
                trace = {
                    "test_pass_ratio": float(record.pass_at_1),
                    "runtime_s": float(record.time_generation_s or 0.0),
                    **cost_trace_fields(
                        record.model_id,
                        record.tokens_in_total,
                        record.tokens_out_total,
                        runtime_s=record.time_generation_s or 0.0,
                        fallback_source=getattr(record, "cost_source", None) or "tokens",
                    ),
                    "generated_code": "",
                    "error_msg": "passed" if float(record.pass_at_1 or 0.0) >= 0.999 else "tests_failed",
                    "compile_errors": int(compile_errors or 0),
                    "fail_code": "PASSED" if float(record.pass_at_1 or 0.0) >= 0.999 else "UNKNOWN_FAIL",
                    "fail_kind": "unknown",
                    "fail_case_idx": None,
                    "fail_input_snippet": "",
                    "expected_snippet": "",
                    "predicted_snippet": "",
                    "exception_type": "",
                    "exception_msg": "",
                }
                return record.pass_at_1, record.tokens_total, record.num_calls_total, record.time_generation_s, compile_errors, trace
        
        # Not in dataset, need to evaluate
        samples = []
        total_tokens_in = 0
        total_tokens_out = 0
        total_llm_calls = 0
        total_generation_time = 0.0
        total_energy_J: Optional[float] = None
        compile_errors = 0
        sample_records: list[dict] = []
        infra_failures = 0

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
                        config=actual_config,
                        backend=backend,
                        few_shot_examples=few_shot_examples,
                    )
                    t1 = time.time()

                    # Combine starter_code with generated code for functional problems
                    complete_code = _combine_starter_code(problem, result.final_code)
                    samples.append(complete_code)
                    total_tokens_in += result.total_tokens_in
                    total_tokens_out += result.total_tokens_out
                    total_llm_calls += result.num_calls
                    total_generation_time += (t1 - t0)
                    if result.energy_J_total is not None:
                        total_energy_J = (total_energy_J or 0.0) + result.energy_J_total

                    # Check compile on complete code
                    compile_ok = compile_check(complete_code)
                    sample_records.append({
                        "sample_index": sample_index,
                        "extracted_code": result.final_code,
                        "combined_code": complete_code,
                        "compile_ok": compile_ok,
                        "generation_error": None,
                    })

                    if attempts > 1:
                        print(
                            f"[retry-ok] {problem.problem_id} cfg={actual_config.config_id} "
                            f"sample={sample_index} attempt={attempts}/{max_attempts}",
                            flush=True,
                        )

                    if not compile_ok:
                        compile_errors += 1
                        append_compile_failure(
                            failure_log_path,
                            problem_id=problem.problem_id,
                            config_id=actual_config.config_id,
                            model_id=model_id,
                            dataset=problem.dataset,
                            split=problem.split,
                            sample_index=sample_index,
                            extracted_code=result.final_code,
                            combined_code=complete_code,
                        )
                    sample_succeeded = True
                    break
                except Exception as e:
                    last_exception = e
                    err_str = str(e).replace("\n", " ").strip()
                    non_retryable = "NON_RETRYABLE_CAP_BREACH" in err_str
                    print(
                        f"[retry] {problem.problem_id} cfg={actual_config.config_id} "
                        f"sample={sample_index} attempt={attempts}/{max_attempts} "
                        f"type={type(e).__name__} err={err_str[:220]}",
                        flush=True,
                    )
                    if non_retryable:
                        print(
                            f"[retry-stop] {problem.problem_id} cfg={actual_config.config_id} "
                            f"sample={sample_index} reason=cap_breach_non_retryable",
                            flush=True,
                        )
                        break
                    if attempts >= max_attempts:
                        break
                    if retry_backoff_s > 0.0:
                        time.sleep(retry_backoff_s)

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
            sample_records.append({
                "sample_index": sample_index,
                "extracted_code": "",
                "combined_code": "",
                "compile_ok": False,
                "generation_error": infra_msg,
            })
            append_compile_failure(
                failure_log_path,
                problem_id=problem.problem_id,
                config_id=actual_config.config_id,
                model_id=model_id,
                dataset=problem.dataset,
                split=problem.split,
                sample_index=sample_index,
                extracted_code="",
                combined_code="",
                error_message=infra_msg,
            )
            print(
                f"[infra-fail] {problem.problem_id} cfg={actual_config.config_id} "
                f"sample={sample_index} attempts={attempts}/{max_attempts}",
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
            # No test cases available
            eval_result = {"pass@1": 0.0, "n_passed": 0, "n_total": effective_n_samples, "results": [False] * effective_n_samples}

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
        
        if infra_failures == 0:
            dataset.save_from_evaluation(
                problem=problem,
                config=actual_config,
                n_samples=requested_n_samples,
                eval_result=eval_result,
                tokens_in_total=total_tokens_in,
                tokens_out_total=total_tokens_out,
                num_calls_total=total_llm_calls,
                time_generation_s=total_generation_time,
                compile_errors=compile_errors,
                experiment_name=experiment_name,
                energy_J_total=total_energy_J,
                max_new_tokens=_cache_max_new_tokens,
            )
        else:
            print(
                f"[skip-save] {problem.problem_id} cfg={actual_config.config_id} "
                f"infra_failures={infra_failures}/{requested_n_samples}",
                flush=True,
            )
        
        pass_at_1 = eval_result["pass@1"]
        tokens_total = total_tokens_in + total_tokens_out

        sample_details = eval_result.get("sample_details", []) if isinstance(eval_result, dict) else []
        if sample_records:
            per_sample_pass = eval_result.get("results", [])
            for i, rec in enumerate(sample_records):
                rec["passed"] = bool(per_sample_pass[i]) if i < len(per_sample_pass) else False
                detail = sample_details[i] if i < len(sample_details) and isinstance(sample_details[i], dict) else {}
                rec["failure_detail"] = {
                    "fail_code": str(detail.get("fail_code") or ("PASSED" if rec["passed"] else "UNKNOWN_FAIL")),
                    "fail_case_idx": detail.get("fail_case_idx"),
                    "expected_snippet": str(detail.get("expected_snippet") or ""),
                    "predicted_snippet": str(detail.get("predicted_snippet") or ""),
                    "exception_type": str(detail.get("exception_type") or ""),
                    "exception_msg": str(detail.get("exception_msg") or ""),
                    "failed_cases": list(detail.get("failed_cases") or [])[:10],
                }
                rec["fail_code"] = rec["failure_detail"]["fail_code"]

        if save_failed_samples_dir and (pass_at_1 <= 0.0 or compile_errors > 0):
            try:
                _save_failed_case_artifacts(
                    base_dir=save_failed_samples_dir,
                    problem=problem,
                    config=actual_config,
                    model_id=model_id,
                    n_samples=requested_n_samples,
                    pass_at_1=pass_at_1,
                    compile_errors=compile_errors,
                    sample_records=sample_records,
                    experiment_name=experiment_name,
                )
            except Exception:
                # Debug artifact saving must never block evaluation.
                pass
        
        if infra_failures > 0:
            print(
                f"[infra-summary] {problem.problem_id} cfg={actual_config.config_id} "
                f"infra_failures={infra_failures}/{n_samples} "
                f"tokens={tokens_total} calls={total_llm_calls}",
                flush=True,
            )
            if strict_infra:
                raise RuntimeError(
                    f"[INFRA_EVAL_ABORT] {problem.problem_id} cfg={actual_config.config_id} "
                    f"infra_failures={infra_failures}/{n_samples}"
                )

        if return_tuple:
            return pass_at_1, tokens_total, total_llm_calls
        else:
            trace = _mk_trace_from_sample_records(
                pass_at_1_value=pass_at_1,
                compile_errors_value=compile_errors,
                sample_records_value=sample_records,
                generation_time_s=total_generation_time,
            )
            return pass_at_1, tokens_total, total_llm_calls, total_generation_time, compile_errors, trace
    
    return evaluate_fn
