from src.evaluate import batch_evaluate_livecodebench


def _run(code: str, test_input, expected_output):
    return batch_evaluate_livecodebench(
        problem_id="debug",
        code_samples=[code],
        public_test_cases=[
            {
                "testtype": "functional",
                "input": test_input,
                "output": expected_output,
            }
        ],
        entry_point="solve",
    )


def test_functional_input_newline_becomes_multiple_args():
    code = "def solve(a, b):\n    return a + b + 1"
    result = _run(code, "4\n1", "6")
    assert result["results"] == [True]
    assert result["pass@1"] == 1.0


def test_functional_input_list_stays_single_arg():
    code = "def solve(arr):\n    return len(arr)"
    result = _run(code, "[1, 2, 3]", "3")
    assert result["results"] == [True]
    assert result["pass@1"] == 1.0


def test_functional_input_mixed_list_and_scalar():
    code = "def solve(arr, k):\n    return arr[k - 1]"
    result = _run(code, "[1, 2, 2]\n3", "2")
    assert result["results"] == [True]
    assert result["pass@1"] == 1.0


def test_functional_output_list_string_parses_to_list():
    code = "def solve(nums):\n    return [2 * n - 5 for n in nums]"
    result = _run(code, "[1, 2, 3, 4, 5]", "[-3, -1, 1, 3, 5]")
    assert result["results"] == [True]
    assert result["pass@1"] == 1.0


def test_functional_typing_annotations_work_without_local_imports():
    code = "def solve(nums: List[int]) -> int:\n    return sum(nums)"
    result = _run(code, "[1, 2, 3]", "6")
    assert result["results"] == [True]
    assert result["pass@1"] == 1.0


def test_functional_failure_detail_includes_case_idx_and_mismatch_snippets():
    code = "def solve(a, b):\n    return a + b + 1"
    result = _run(code, "4\n1", "5")
    assert result["results"] == [False]
    detail = result["sample_details"][0]
    assert detail["fail_case_idx"] == 0
    assert detail["fail_kind"] == "wrong_answer"
    assert str(detail["fail_input_snippet"]) != ""
    assert str(detail["expected_snippet"]) != ""
    assert str(detail["predicted_snippet"]) != ""


def test_functional_failure_detail_includes_case_idx_on_runtime_exception():
    code = "def solve(a, b):\n    return a / 0"
    result = _run(code, "4\n1", "5")
    assert result["results"] == [False]
    detail = result["sample_details"][0]
    assert detail["fail_case_idx"] == 0
    assert detail["fail_kind"] == "runtime_exception"
    assert str(detail["fail_input_snippet"]) != ""
    assert str(detail["exception_type"]) != ""
