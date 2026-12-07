from src.data import CodeProblem
from src.evaluator import _combine_starter_code


def _functional_problem() -> CodeProblem:
    return CodeProblem(
        problem_id="lcb_test",
        dataset="livecodebench",
        split="v5",
        prompt="stub",
        signature="def solve(self, x)",
        entry_point="solve",
        test_code="",
        starter_code="class Solution:\n    def solve(self, x):\n        pass",
        test_type="functional",
    )


def test_combine_starter_code_wraps_self_method_into_solution_class():
    problem = _functional_problem()
    generated = "def solve(self, x):\n    return x + 1"
    combined = _combine_starter_code(problem, generated)

    assert combined.startswith("class Solution:\n    def solve(self, x):")
    assert "return x + 1" in combined


def test_combine_starter_code_builds_method_body_from_plain_body_text():
    problem = _functional_problem()
    generated = "return x + 1"
    combined = _combine_starter_code(problem, generated)

    assert combined.startswith("class Solution:\n    def solve(self, x):")
    assert "return x + 1" in combined
