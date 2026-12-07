"""Generation strategies: single_pass (single-pass), self_reflection (self-reflection), test_driven (test-driven).

Strategies align with the research plan:
  single_pass: Single-pass       — Generate code once (1 call)
  self_reflection: Self-Reflection   — Generate → review → refine (2 calls, Madaan et al. NeurIPS 2023)
  test_driven: Test-Driven       — Generate tests → generate code (2 calls, Mathews et al. 2024)
"""

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.templates import extract_code_block


@dataclass
class GenerationResult:
    """Result from running a strategy."""
    final_code: str
    all_outputs: list[str]       # raw LLM outputs per call
    num_calls: int
    total_tokens_in: int
    total_tokens_out: int
    time_generation_s: float
    compile_error: bool = False
    strategy_id: str = ""
    energy_J_total: Optional[float] = None


@dataclass
class LLMCallResult:
    """Result from a single LLM call."""
    text: str
    tokens_in: int
    tokens_out: int
    time_s: float
    energy_J: Optional[float] = None


# Type alias for the LLM call function
# Signature: (messages: list[dict], sampling_params: dict) -> LLMCallResult
LLMCallFn = Callable


def run_strategy(
    strategy_id: str,
    prompt_system: Optional[str],
    prompt_user: str,
    is_chat: bool,
    llm_call_fn: LLMCallFn,
    sampling_params: dict,
) -> GenerationResult:
    """Run a generation strategy and return the result."""
    strategies = {
        "single_pass": _run_single_pass,
        "self_reflection": _run_self_reflection,
        "test_driven": _run_test_driven,
    }
    if strategy_id not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_id}")

    t0 = time.time()
    result = strategies[strategy_id](
        prompt_system, prompt_user, is_chat, llm_call_fn, sampling_params
    )
    result.time_generation_s = time.time() - t0
    result.strategy_id = strategy_id
    return result


def _build_messages(system: Optional[str], user: str, is_chat: bool) -> list[dict]:
    """Build message list for chat or completion format."""
    messages = []
    if is_chat and system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return messages


def _run_single_pass(
    system: Optional[str],
    user: str,
    is_chat: bool,
    llm_call_fn: LLMCallFn,
    sampling_params: dict,
) -> GenerationResult:
    """single_pass: Single-pass — 1 LLM call."""
    messages = _build_messages(system, user, is_chat)
    result = llm_call_fn(messages, sampling_params)
    code = extract_code_block(result.text)

    return GenerationResult(
        final_code=code,
        all_outputs=[result.text],
        num_calls=1,
        total_tokens_in=result.tokens_in,
        total_tokens_out=result.tokens_out,
        time_generation_s=0.0,  # set by caller
        energy_J_total=result.energy_J,
    )


def _run_self_reflection(
    system: Optional[str],
    user: str,
    is_chat: bool,
    llm_call_fn: LLMCallFn,
    sampling_params: dict,
) -> GenerationResult:
    """self_reflection: Self-reflection — 2 LLM calls (1 fixed reflection round)."""
    # Call 1: generate draft
    messages = _build_messages(system, user, is_chat)
    draft_result = llm_call_fn(messages, sampling_params)
    draft_code = extract_code_block(draft_result.text)

    # Call 2: reflect and improve (include original problem so model can verify correctness)
    reflection_prompt = (
        f"Original problem:\n\n"
        f"{user}\n\n"
        f"Draft solution:\n\n"
        f"```python\n{draft_code}\n```\n\n"
        f"Review whether this solution correctly solves the problem above. "
        f"Check for correctness, edge cases, and bugs. "
        f"Then output an improved version of the function.\n"
        f"Rules:\n"
        f"- Return only syntactically valid Python code\n"
        f"- Do not use markdown fences\n"
        f"- Do not include explanations\n"
        f"- Return a full implementation (not only a function signature)"
    )
    reflect_messages = _build_messages(system, reflection_prompt, is_chat)
    reflect_result = llm_call_fn(reflect_messages, sampling_params)
    final_code = extract_code_block(reflect_result.text)

    e1, e2 = draft_result.energy_J, reflect_result.energy_J
    return GenerationResult(
        final_code=final_code,
        all_outputs=[draft_result.text, reflect_result.text],
        num_calls=2,
        total_tokens_in=draft_result.tokens_in + reflect_result.tokens_in,
        total_tokens_out=draft_result.tokens_out + reflect_result.tokens_out,
        time_generation_s=0.0,
        energy_J_total=e1 + e2 if (e1 is not None and e2 is not None) else None,
    )


def _run_test_driven(
    system: Optional[str],
    user: str,
    is_chat: bool,
    llm_call_fn: LLMCallFn,
    sampling_params: dict,
) -> GenerationResult:
    """test_driven: Test-driven — 2 LLM calls (generate tests, then generate code).

    Ref: Mathews et al. 2024
    Call 1: Generate test cases from the problem description.
    Call 2: Generate code that passes the generated tests.
    """
    # Call 1: generate test cases
    test_gen_prompt = (
        f"Given the following problem description, write a set of Python "
        f"assert-based test cases that verify a correct implementation.\n\n"
        f"{user}\n\n"
        f"Output only Python assert statements.\n"
        f"Do not include markdown fences or explanation text."
    )
    test_messages = _build_messages(system, test_gen_prompt, is_chat)
    test_result = llm_call_fn(test_messages, sampling_params)
    generated_tests = extract_code_block(test_result.text)

    # Call 2: generate code that passes the tests
    code_gen_prompt = (
        f"{user}\n\n"
        f"The function must pass the following test cases:\n\n"
        f"```python\n{generated_tests}\n```\n\n"
        f"Output only the complete Python implementation.\n"
        f"Do not use markdown fences or explanation text.\n"
        f"Return a full implementation (not only a function signature)."
    )
    code_messages = _build_messages(system, code_gen_prompt, is_chat)
    code_result = llm_call_fn(code_messages, sampling_params)
    final_code = extract_code_block(code_result.text)

    e1, e2 = test_result.energy_J, code_result.energy_J
    return GenerationResult(
        final_code=final_code,
        all_outputs=[test_result.text, code_result.text],
        num_calls=2,
        total_tokens_in=test_result.tokens_in + code_result.tokens_in,
        total_tokens_out=test_result.tokens_out + code_result.tokens_out,
        time_generation_s=0.0,
        energy_J_total=e1 + e2 if (e1 is not None and e2 is not None) else None,
    )
