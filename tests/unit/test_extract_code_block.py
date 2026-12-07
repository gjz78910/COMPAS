from src.templates import extract_code_block


def test_extract_code_block_recovers_unclosed_fence_with_trailing_partial_line():
    text = (
        "```python\n"
        "def solve(x):\n"
        "    y = x + 1\n"
        "    return y\n"
        "    broken(\n"
    )
    code = extract_code_block(text)
    assert code == "def solve(x):\n    y = x + 1\n    return y"


def test_extract_code_block_skips_leading_explanation_lines():
    text = (
        "Here is the solution.\n"
        "Use this function:\n"
        "def solve(x):\n"
        "    return x * 2\n"
    )
    code = extract_code_block(text)
    assert code == "def solve(x):\n    return x * 2"


def test_extract_code_block_strips_python_language_hint_in_unparseable_fence():
    text = (
        "```python\n"
        "python\n"
        "class Solution:\n"
        "    def solve(self, x):\n"
    )
    code = extract_code_block(text)
    assert code.startswith("class Solution:\n    def solve(self, x):")
    assert not code.startswith("python")


def test_extract_code_block_skips_narrative_prefix_in_fence_fallback():
    text = (
        "```python\n"
        "To solve this problem, follow these steps.\n"
        "class Solution:\n"
        "    def solve(self, x):\n"
    )
    code = extract_code_block(text)
    assert code.startswith("class Solution:\n    def solve(self, x):")
