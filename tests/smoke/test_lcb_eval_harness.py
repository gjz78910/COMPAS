"""Smoke test: the functional-problem eval harness correctly passes/fails
hand-written code, with no network access, API keys, or downloaded dataset.
"""
import pytest

from src.evaluate import batch_evaluate_direct

pytestmark = pytest.mark.smoke

_TEST_CODE = (
    "def check(candidate):\n"
    "    assert candidate(2, 3) == 5\n"
    "    assert candidate(-1, 1) == 0\n"
    "check(add)\n"
)


def test_correct_solution_passes():
    result = batch_evaluate_direct(
        problem_id="smoke_add",
        code_samples=["def add(a, b):\n    return a + b\n"],
        test_code=_TEST_CODE,
        entry_point="add",
    )
    assert result["pass@1"] == 1.0
    assert result["n_passed"] == 1
    assert result["results"] == [True]


def test_wrong_solution_fails():
    result = batch_evaluate_direct(
        problem_id="smoke_add",
        code_samples=["def add(a, b):\n    return a - b\n"],
        test_code=_TEST_CODE,
        entry_point="add",
    )
    assert result["pass@1"] == 0.0
    assert result["results"] == [False]
    assert result["sample_details"][0]["fail_code"] != "PASSED"


def test_mixed_batch_computes_partial_pass_at_1():
    result = batch_evaluate_direct(
        problem_id="smoke_add",
        code_samples=[
            "def add(a, b):\n    return a + b\n",  # correct
            "def add(a, b):\n    return 0\n",       # wrong
        ],
        test_code=_TEST_CODE,
        entry_point="add",
    )
    assert result["n_total"] == 2
    assert result["n_passed"] == 1
    assert result["pass@1"] == 0.5


def test_syntax_error_counts_as_failure_not_crash():
    result = batch_evaluate_direct(
        problem_id="smoke_add",
        code_samples=["def add(a, b)\n    return a + b\n"],  # missing colon
        test_code=_TEST_CODE,
        entry_point="add",
    )
    assert result["pass@1"] == 0.0
    assert result["results"] == [False]
