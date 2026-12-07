"""Execution-based correctness evaluation for LiveCodeBench-style code samples."""

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Optional
try:
    import resource
except ImportError:  # pragma: no cover
    resource = None


def _parse_per_test_timeout() -> int:
    """Parse per-test timeout in seconds from env EVAL_PER_TEST_TIMEOUT (default 6)."""
    raw = os.getenv("EVAL_PER_TEST_TIMEOUT", "6").strip()
    try:
        val = int(raw)
        return max(1, val)
    except (TypeError, ValueError):
        return 6


_EVAL_PER_TEST_TIMEOUT = _parse_per_test_timeout()


def _parse_subprocess_mem_limit_mb() -> Optional[int]:
    """Parse subprocess RAM limit in MB from env.

    Set EVAL_SUBPROC_MEM_MB<=0 to disable the limit.
    """
    raw = os.getenv("EVAL_SUBPROC_MEM_MB", "4096").strip()
    try:
        mb = int(raw)
    except (TypeError, ValueError):
        mb = 4096
    if mb <= 0:
        return None
    return mb


_EVAL_SUBPROC_MEM_MB = _parse_subprocess_mem_limit_mb()
_EVAL_SUBPROC_MEM_BYTES = (
    int(_EVAL_SUBPROC_MEM_MB * 1024 * 1024)
    if _EVAL_SUBPROC_MEM_MB is not None
    else None
)

def _apply_subprocess_limits():
    """Apply memory limits in child eval subprocess."""
    if _EVAL_SUBPROC_MEM_BYTES is None or resource is None:
        return
    try:
        resource.setrlimit(
            resource.RLIMIT_AS,
            (_EVAL_SUBPROC_MEM_BYTES, _EVAL_SUBPROC_MEM_BYTES),
        )
    except Exception:
        pass
    try:
        resource.setrlimit(
            resource.RLIMIT_DATA,
            (_EVAL_SUBPROC_MEM_BYTES, _EVAL_SUBPROC_MEM_BYTES),
        )
    except Exception:
        pass


def _subprocess_limit_kwargs() -> dict:
    """Subprocess kwargs for memory limits (Unix only)."""
    if os.name == "nt" or resource is None or _EVAL_SUBPROC_MEM_BYTES is None:
        return {}
    return {"preexec_fn": _apply_subprocess_limits}


@dataclass
class EvalResult:
    """Result from evaluating a single code sample."""
    passed: bool
    time_eval_s: float
    error_message: Optional[str] = None


def evaluate_code_sample(
    code: str,
    problem_id: str,
    dataset: str,
    entry_point: str,
    test_code: str,
) -> EvalResult:
    """Evaluate a single code sample by executing it against tests.

    For the demo, we use direct execution. For the full experiment,
    use EvalPlus (see evaluate_with_evalplus).
    """
    t0 = time.time()

    # Combine code + tests
    full_code = f"{code}\n\n{test_code}"

    try:
        result = subprocess.run(
            [sys.executable, "-c", full_code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            **_subprocess_limit_kwargs(),
        )
        passed = result.returncode == 0
        error_msg = "Runtime error" if not passed else None
    except subprocess.TimeoutExpired:
        passed = False
        error_msg = "Timeout (10s)"
    except Exception as e:
        passed = False
        error_msg = str(e)

    return EvalResult(
        passed=passed,
        time_eval_s=time.time() - t0,
        error_message=error_msg,
    )


def batch_evaluate_direct(
    problem_id: str,
    code_samples: list[str],
    test_code: str,
    entry_point: str,
) -> dict:
    """Evaluate multiple samples for a single problem using direct execution.

    Returns: {"pass@1": float, "n_passed": int, "n_total": int, "results": list[bool], "sample_details": list[dict]}
    """
    results = []
    sample_details: list[dict] = []
    for code in code_samples:
        er = evaluate_code_sample(
            code=code,
            problem_id=problem_id,
            dataset="",
            entry_point=entry_point,
            test_code=test_code,
        )
        results.append(er.passed)
        sample_details.append(
            _build_failure_detail(
                fail_code="PASSED" if er.passed else "DIRECT_EVAL_FAILED",
                fail_case_idx=None,
                exception_msg=er.error_message,
                error_msg=er.error_message or "",
            )
        )

    n_passed = sum(results)
    n_total = len(results)
    pass_at_1 = n_passed / n_total if n_total > 0 else 0.0

    return {
        "pass@1": pass_at_1,
        "n_passed": n_passed,
        "n_total": n_total,
        "results": results,
        "sample_details": sample_details,
    }


_LCB_IMPORT_STRING = (
    "from string import *\n"
    "from re import *\n"
    "from datetime import *\n"
    "from collections import *\n"
    "from heapq import *\n"
    "from bisect import *\n"
    "from copy import *\n"
    "from math import *\n"
    "from random import *\n"
    "from statistics import *\n"
    "from itertools import *\n"
    "from functools import *\n"
    "from operator import *\n"
    "from io import *\n"
    "from sys import *\n"
    "from json import *\n"
    "from builtins import *\n"
    "from typing import *\n"
    "import string\n"
    "import re\n"
    "import datetime\n"
    "import collections\n"
    "import heapq\n"
    "import bisect\n"
    "import copy\n"
    "import math\n"
    "import random\n"
    "import statistics\n"
    "import itertools\n"
    "import functools\n"
    "import operator\n"
    "import io\n"
    "import sys\n"
    "import json\n"
    "sys.setrecursionlimit(50000)\n"
)


def _lcb_decimal_line(line: str) -> tuple[bool, list[Decimal]]:
    """Parse a whitespace-delimited line into decimals."""
    try:
        return True, [Decimal(elem) for elem in line.split()]
    except Exception:
        return False, []


def _lcb_normalized_lines(text: str) -> list[str]:
    """Normalize multiline text like LiveCodeBench checker."""
    stripped = text.strip()
    return [line.strip() for line in stripped.split("\n")]


def _clip_snippet(text: object, max_chars: int = 180) -> str:
    s = str(text or "").strip().replace("\n", "\\n")
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 3] + "..."


_BALANCED_INPUT_MAX_CHARS = 140
_BALANCED_TEXT_MAX_CHARS = 180
_BALANCED_EXC_TYPE_MAX_CHARS = 80
_MAX_FAILED_CASES_DETAIL = 10


def _normalize_fail_kind(fail_code: object, error_msg: object = "") -> str:
    raw = str(fail_code or "").strip().upper()
    if raw in {"WA_MISMATCH", "WA_LINE_COUNT"}:
        return "wrong_answer"
    if raw in {"RUNTIME_EXCEPTION", "RUNNER_EXCEPTION"}:
        return "runtime_exception"
    if raw == "TIMEOUT":
        return "timeout"
    if raw in {"COMPILE_ERROR", "COMPILE_ERRORS"}:
        return "compile_error"

    msg = str(error_msg or "").strip().lower()
    if "timeout" in msg:
        return "timeout"
    if "compile" in msg or "syntax" in msg or "indent" in msg:
        return "compile_error"
    if "wrong answer" in msg or "tests_failed" in msg:
        return "wrong_answer"
    if "runtime" in msg or "exception" in msg:
        return "runtime_exception"
    return "unknown"


def _build_failure_detail(
    *,
    fail_code: object,
    fail_case_idx: object,
    expected_snippet: object = "",
    predicted_snippet: object = "",
    exception_type: object = "",
    exception_msg: object = "",
    fail_input_snippet: object = "",
    error_msg: object = "",
    failed_cases: Optional[list[dict]] = None,
) -> dict:
    normalized_code = str(fail_code or "").strip().upper()
    normalized_failed_cases: list[dict] = []
    for case in (failed_cases or [])[:_MAX_FAILED_CASES_DETAIL]:
        if not isinstance(case, dict):
            continue
        normalized_failed_cases.append(
            {
                "fail_code": str(case.get("fail_code") or "").strip().upper(),
                "fail_case_idx": case.get("fail_case_idx"),
                "fail_input_snippet": _clip_snippet(case.get("fail_input_snippet"), _BALANCED_INPUT_MAX_CHARS),
                "expected_snippet": _clip_snippet(case.get("expected_snippet"), _BALANCED_TEXT_MAX_CHARS),
                "predicted_snippet": _clip_snippet(case.get("predicted_snippet"), _BALANCED_TEXT_MAX_CHARS),
                "exception_type": _clip_snippet(case.get("exception_type"), _BALANCED_EXC_TYPE_MAX_CHARS),
                "exception_msg": _clip_snippet(case.get("exception_msg"), _BALANCED_TEXT_MAX_CHARS),
            }
        )
    return {
        "fail_code": normalized_code,
        "fail_kind": _normalize_fail_kind(normalized_code, error_msg=error_msg),
        "fail_case_idx": fail_case_idx,
        "fail_input_snippet": _clip_snippet(fail_input_snippet, _BALANCED_INPUT_MAX_CHARS),
        "expected_snippet": _clip_snippet(expected_snippet, _BALANCED_TEXT_MAX_CHARS),
        "predicted_snippet": _clip_snippet(predicted_snippet, _BALANCED_TEXT_MAX_CHARS),
        "exception_type": _clip_snippet(exception_type, _BALANCED_EXC_TYPE_MAX_CHARS),
        "exception_msg": _clip_snippet(exception_msg, _BALANCED_TEXT_MAX_CHARS),
        "failed_cases": normalized_failed_cases,
    }


def _lcb_run_functional(
    code: str,
    fn_name: str,
    tests: list[dict],
    timeout: int,
    return_detail: bool = False,
):
    """Run functional (call-based) tests using LiveCodeBench semantics."""
    if not return_detail:
        payload = [
            {
                "input": str(test.get("input", "")),
                "output": str(test.get("output", "")),
            }
            for test in tests
        ]
        payload_json = json.dumps(payload)

        import_prelude = _LCB_IMPORT_STRING + "\n\n"

        check_program = f"""
import json
from types import ModuleType

{_LCB_IMPORT_STRING}

code = {code!r}
tests = json.loads({payload_json!r})
fn_name = {fn_name!r}
import_prelude = {import_prelude!r}

tmp_sol = ModuleType("tmp_sol", "")
exec(import_prelude + code, tmp_sol.__dict__)

if "class Solution" in code:
    compiled_sol = tmp_sol.Solution()
else:
    compiled_sol = tmp_sol

if not hasattr(compiled_sol, fn_name):
    raise RuntimeError("missing function")

method = getattr(compiled_sol, fn_name)
all_inputs = [[json.loads(line) for line in test["input"].split("\\n")] for test in tests]
all_outputs = [json.loads(test["output"]) for test in tests]

for case_idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
    prediction = method(*gt_inp)
    if isinstance(prediction, tuple):
        prediction = list(prediction)
    if prediction != gt_out:
        raise AssertionError("wrong answer")
"""

        try:
            result = subprocess.run(
                [sys.executable, "-c", check_program],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(timeout, 1) * max(len(tests), 1) + 5,
                **_subprocess_limit_kwargs(),
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        except Exception:
            return False

    payload = [
        {
            "input": str(test.get("input", "")),
            "output": str(test.get("output", "")),
        }
        for test in tests
    ]
    payload_json = json.dumps(payload)

    import_prelude = _LCB_IMPORT_STRING + "\n\n"

    check_program = f"""
import json
from types import ModuleType

{_LCB_IMPORT_STRING}

code = {code!r}
tests = json.loads({payload_json!r})
fn_name = {fn_name!r}
import_prelude = {import_prelude!r}

tmp_sol = ModuleType("tmp_sol", "")
exec(import_prelude + code, tmp_sol.__dict__)

if "class Solution" in code:
    compiled_sol = tmp_sol.Solution()
else:
    compiled_sol = tmp_sol

if not hasattr(compiled_sol, fn_name):
    raise RuntimeError("missing function")

method = getattr(compiled_sol, fn_name)
all_inputs = [[json.loads(line) for line in test["input"].split("\\n")] for test in tests]
all_outputs = [json.loads(test["output"]) for test in tests]
failed_cases = []

for case_idx, (gt_inp, gt_out) in enumerate(zip(all_inputs, all_outputs)):
    try:
        prediction = method(*gt_inp)
        if isinstance(prediction, tuple):
            prediction = list(prediction)
        if prediction != gt_out:
            failed_cases.append({{
                "fail_code": "WA_MISMATCH",
                "fail_case_idx": case_idx,
                "fail_input_snippet": str(tests[case_idx]["input"])[:140],
                "expected_snippet": str(gt_out)[:180],
                "predicted_snippet": str(prediction)[:180],
                "exception_type": "",
                "exception_msg": "",
            }})
    except Exception as e:
        failed_cases.append({{
            "fail_code": "RUNTIME_EXCEPTION",
            "fail_case_idx": case_idx,
            "fail_input_snippet": str(tests[case_idx]["input"])[:140],
            "expected_snippet": str(gt_out)[:180],
            "predicted_snippet": "",
            "exception_type": type(e).__name__,
            "exception_msg": str(e)[:180],
        }})
    if len(failed_cases) >= 10:
        break

if not failed_cases:
    print(json.dumps({{"passed": True}}))
else:
    first = failed_cases[0]
    print(json.dumps({{
        "passed": False,
        "fail_code": first.get("fail_code", "UNKNOWN_FAIL"),
        "fail_case_idx": first.get("fail_case_idx"),
        "fail_input_snippet": first.get("fail_input_snippet", ""),
        "expected_snippet": first.get("expected_snippet", ""),
        "predicted_snippet": first.get("predicted_snippet", ""),
        "exception_type": first.get("exception_type", ""),
        "exception_msg": first.get("exception_msg", ""),
        "failed_cases": failed_cases,
    }}))
"""

    try:
        result = subprocess.run(
            [sys.executable, "-c", check_program],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=max(timeout, 1) * max(len(tests), 1) + 5,
            **_subprocess_limit_kwargs(),
        )
        lines = [ln for ln in (result.stdout or "").splitlines() if ln.strip()]
        payload_obj = None
        if lines:
            try:
                payload_obj = json.loads(lines[-1])
            except Exception:
                payload_obj = None
        if isinstance(payload_obj, dict):
            passed = bool(payload_obj.get("passed", False))
            detail = _build_failure_detail(
                fail_code=payload_obj.get("fail_code") or ("PASSED" if passed else "UNKNOWN_FAIL"),
                fail_case_idx=payload_obj.get("fail_case_idx"),
                fail_input_snippet=payload_obj.get("fail_input_snippet"),
                expected_snippet=payload_obj.get("expected_snippet"),
                predicted_snippet=payload_obj.get("predicted_snippet"),
                exception_type=payload_obj.get("exception_type"),
                exception_msg=payload_obj.get("exception_msg"),
                error_msg=payload_obj.get("exception_msg"),
                failed_cases=payload_obj.get("failed_cases"),
            )
            return passed, detail
        detail = _build_failure_detail(
            fail_code="PASSED" if result.returncode == 0 else "UNKNOWN_FAIL",
            fail_case_idx=None if result.returncode == 0 else -1,
            exception_msg=(result.stderr or "subprocess_failed"),
            error_msg=(result.stderr or "subprocess_failed"),
        )
        return bool(result.returncode == 0), detail
    except subprocess.TimeoutExpired:
        return False, _build_failure_detail(
            fail_code="TIMEOUT",
            fail_case_idx=-1,
            exception_type="TimeoutExpired",
            exception_msg=f"timeout>{max(timeout, 1) * max(len(tests), 1) + 5}s",
            error_msg="timeout",
        )
    except Exception as e:
        return False, _build_failure_detail(
            fail_code="RUNNER_EXCEPTION",
            fail_case_idx=-1,
            exception_type=type(e).__name__,
            exception_msg=str(e),
            error_msg=str(e),
        )


def _lcb_run_stdio(code: str, tests: list[dict], timeout: int, return_detail: bool = False):
    """Run stdin/stdout tests with LCB-style output comparison.

    Matches evalscope's grade_stdio semantics:
    - Prepends import_string so models need not import standard library explicitly
      (evalscope achieves this via make_function which includes import_string)
    - Uses subprocess with piped stdin (equivalent to evalscope's call_method mock)
    - Subprocess runs with __name__=='__main__', so if-main guards work naturally
      (evalscope removes them via clean_if_name because its exec context differs)
    - Output comparison: strip lines + decimal tolerance (identical to evalscope)
    """
    full_code = _LCB_IMPORT_STRING + "\n\n" + code
    failed_cases: list[dict] = []
    for idx, test in enumerate(tests):
        test_input = str(test.get("input", ""))
        expected_output = str(test.get("output", ""))
        try:
            proc = subprocess.run(
                [sys.executable, "-c", full_code],
                input=test_input,
                stdout=subprocess.PIPE,
                stderr=(subprocess.PIPE if return_detail else subprocess.DEVNULL),
                text=True,
                timeout=timeout,
                **_subprocess_limit_kwargs(),
            )
        except subprocess.TimeoutExpired:
            if return_detail:
                failed_cases.append(
                    {
                        "fail_code": "TIMEOUT",
                        "fail_case_idx": idx,
                        "fail_input_snippet": test_input,
                        "expected_snippet": expected_output,
                        "predicted_snippet": "",
                        "exception_type": "TimeoutExpired",
                        "exception_msg": f"timeout>{timeout}s",
                    }
                )
                if len(failed_cases) >= _MAX_FAILED_CASES_DETAIL:
                    break
                continue
            return False
        except Exception as e:
            if return_detail:
                failed_cases.append(
                    {
                        "fail_code": "RUNNER_EXCEPTION",
                        "fail_case_idx": idx,
                        "fail_input_snippet": test_input,
                        "expected_snippet": expected_output,
                        "predicted_snippet": "",
                        "exception_type": type(e).__name__,
                        "exception_msg": str(e),
                    }
                )
                if len(failed_cases) >= _MAX_FAILED_CASES_DETAIL:
                    break
                continue
            return False

        if proc.returncode != 0:
            if return_detail:
                failed_cases.append(
                    {
                        "fail_code": "RUNTIME_EXCEPTION",
                        "fail_case_idx": idx,
                        "fail_input_snippet": test_input,
                        "expected_snippet": expected_output,
                        "predicted_snippet": proc.stdout,
                        "exception_type": "NonZeroExit",
                        "exception_msg": proc.stderr,
                    }
                )
                if len(failed_cases) >= _MAX_FAILED_CASES_DETAIL:
                    break
                continue
            return False

        pred_lines = _lcb_normalized_lines(proc.stdout)
        gt_lines = _lcb_normalized_lines(expected_output)
        if len(pred_lines) != len(gt_lines):
            if return_detail:
                failed_cases.append(
                    {
                        "fail_code": "WA_LINE_COUNT",
                        "fail_case_idx": idx,
                        "fail_input_snippet": test_input,
                        "expected_snippet": expected_output,
                        "predicted_snippet": proc.stdout,
                        "exception_type": "",
                        "exception_msg": "",
                    }
                )
                if len(failed_cases) >= _MAX_FAILED_CASES_DETAIL:
                    break
                continue
            return False

        mismatch_found = False
        for pred_line, gt_line in zip(pred_lines, gt_lines):
            if pred_line == gt_line:
                continue
            ok_pred, dec_pred = _lcb_decimal_line(pred_line)
            ok_gt, dec_gt = _lcb_decimal_line(gt_line)
            if not ok_pred or not ok_gt or dec_pred != dec_gt:
                if return_detail:
                    failed_cases.append(
                        {
                            "fail_code": "WA_MISMATCH",
                            "fail_case_idx": idx,
                            "fail_input_snippet": test_input,
                            "expected_snippet": gt_line,
                            "predicted_snippet": pred_line,
                            "exception_type": "",
                            "exception_msg": "",
                        }
                    )
                    mismatch_found = True
                    break
                return False
        if return_detail and len(failed_cases) >= _MAX_FAILED_CASES_DETAIL:
            break
        if return_detail and mismatch_found:
            continue

    if return_detail:
        if failed_cases:
            first = failed_cases[0]
            return False, _build_failure_detail(
                fail_code=first.get("fail_code"),
                fail_case_idx=first.get("fail_case_idx"),
                fail_input_snippet=first.get("fail_input_snippet"),
                expected_snippet=first.get("expected_snippet"),
                predicted_snippet=first.get("predicted_snippet"),
                exception_type=first.get("exception_type"),
                exception_msg=first.get("exception_msg"),
                error_msg=first.get("exception_msg") or "tests_failed",
                failed_cases=failed_cases,
            )
        return True, _build_failure_detail(
            fail_code="PASSED",
            fail_case_idx=None,
        )
    return True


def batch_evaluate_livecodebench(
    problem_id: str,
    code_samples: list[str],
    public_test_cases: list[dict],
    entry_point: Optional[str] = None,
    max_test_cases: Optional[int] = None,
    private_test_cases: Optional[list[dict]] = None,
    fn_name: Optional[str] = None,
    timeout: int = _EVAL_PER_TEST_TIMEOUT,
    exact: bool = True,
) -> dict:
    """Evaluate LiveCodeBench problems.
    
    Args:
        problem_id: Problem identifier
        code_samples: List of generated code strings
        public_test_cases: Public test cases
        entry_point: Function name fallback for functional tests
        max_test_cases: Optional cap for approximate mode only
        private_test_cases: Private test cases (used in exact mode)
        fn_name: Preferred function name from LiveCodeBench metadata
        timeout: Per-test timeout in seconds
        exact: If True, follow LiveCodeBench semantics with public+private tests

    Test case dict format:
            - "testtype": "stdin" or "functional" (optional, defaults to "stdin")
            - "input": input string (for stdin) or list/tuple (for functional)
            - "output": expected output string
    
    Returns: {"pass@1": float, "n_passed": int, "n_total": int, "results": list[bool], "sample_details": list[dict]}
    """
    tests: list[dict] = list(public_test_cases or [])
    if exact and private_test_cases:
        tests.extend(private_test_cases)

    if not tests:
        return {
            "pass@1": 0.0,
            "n_passed": 0,
            "n_total": len(code_samples),
            "results": [False] * len(code_samples),
            "sample_details": [
                _build_failure_detail(
                    fail_code="NO_TESTS",
                    fail_case_idx=-1,
                    exception_msg="no tests available",
                    error_msg="no tests",
                )
                for _ in code_samples
            ],
            "test_pass_ratios": [0.0] * len(code_samples),
            "mean_test_pass_ratio": 0.0,
        }

    # Approximate mode keeps the previous behavior of capping tests.
    if not exact and max_test_cases is not None and max_test_cases > 0:
        tests = tests[:max_test_cases]

    test_type = str(tests[0].get("testtype", "stdin")).lower()
    is_functional = test_type == "functional"
    lcb_fn_name = fn_name or entry_point

    results = []
    sample_details: list[dict] = []
    for code in code_samples:
        if not code or not code.strip():
            results.append(False)
            sample_details.append(
                _build_failure_detail(
                    fail_code="EMPTY_CODE",
                    fail_case_idx=-1,
                    exception_msg="empty code sample",
                    error_msg="empty code",
                )
            )
            continue

        if is_functional:
            if not lcb_fn_name:
                results.append(False)
                sample_details.append(
                    _build_failure_detail(
                        fail_code="MISSING_FN_NAME",
                        fail_case_idx=-1,
                        exception_msg="missing function name",
                        error_msg="missing function name",
                    )
                )
                continue
            passed, detail = _lcb_run_functional(
                code=code,
                fn_name=lcb_fn_name,
                tests=tests,
                timeout=timeout,
                return_detail=True,
            )
        else:
            passed, detail = _lcb_run_stdio(code=code, tests=tests, timeout=timeout, return_detail=True)

        results.append(passed)
        sample_details.append(detail)

    n_passed = sum(results)
    n_total = len(results)
    pass_at_1 = n_passed / n_total if n_total > 0 else 0.0

    # Additive, non-breaking: per-sample fraction of *test cases* passed,
    # not just whether the sample passed every test. The runner already
    # tracks exactly which test cases failed (`detail["failed_cases"]`,
    # capped at _MAX_FAILED_CASES_DETAIL) for reflection's failure
    # snippets -- this was being computed and then discarded down to a
    # single True/False. A candidate that passes 7/8 tests looked
    # identical (0.0) to one that passes 0/8; this exposes the real
    # signal without changing pass@1/n_passed/results/anything existing
    # callers read. Capped failed_cases means the ratio is a safe lower
    # bound (never overstates quality) once >= the cap actually failed.
    n_test_cases = len(tests)
    test_pass_ratios: list[float] = []
    for sample_passed, sample_detail in zip(results, sample_details):
        if n_test_cases <= 0:
            test_pass_ratios.append(0.0)
        elif sample_passed:
            test_pass_ratios.append(1.0)
        else:
            n_failed = len(sample_detail.get("failed_cases") or [])
            test_pass_ratios.append(max(0.0, (n_test_cases - n_failed) / n_test_cases))
    mean_test_pass_ratio = (
        sum(test_pass_ratios) / len(test_pass_ratios) if test_pass_ratios else 0.0
    )

    return {
        "pass@1": pass_at_1,
        "n_passed": n_passed,
        "n_total": n_total,
        "results": results,
        "sample_details": sample_details,
        "test_pass_ratios": test_pass_ratios,
        "mean_test_pass_ratio": mean_test_pass_ratio,
    }
