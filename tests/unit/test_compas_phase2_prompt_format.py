"""Tests that phase-2 prompts are complete and seed == zero_shot."""
from __future__ import annotations

from src.templates import ZERO_SHOT_INSTRUCTION, format_compas_phase2_prompt, format_prompt


def test_phase2_seed_matches_zero_shot_exactly_functional():
    """Seed instruction must produce 100% identical prompt to zero_shot (functional problem)."""
    problem = "Given n, return n*(n+1)//2."
    signature = "def triangular(n: int) -> int:"

    seed_prompt = format_prompt("zero_shot", problem, signature, is_instruct=True)
    phase2_prompt = format_compas_phase2_prompt(ZERO_SHOT_INSTRUCTION, problem, signature, is_instruct=True)

    assert seed_prompt.system_message == phase2_prompt.system_message, (
        f"system_message mismatch:\nzero_shot: {seed_prompt.system_message}\nPhase2: {phase2_prompt.system_message}"
    )
    assert seed_prompt.user_message == phase2_prompt.user_message, (
        f"user_message mismatch:\nzero_shot: {seed_prompt.user_message}\nPhase2: {phase2_prompt.user_message}"
    )


def test_phase2_seed_matches_zero_shot_exactly_stdin():
    """Seed instruction must produce 100% identical prompt to zero_shot (stdin problem)."""
    problem = "Read n integers and print their sum."
    signature = ""

    seed_prompt = format_prompt("zero_shot", problem, signature, is_instruct=True)
    phase2_prompt = format_compas_phase2_prompt(ZERO_SHOT_INSTRUCTION, problem, signature, is_instruct=True)

    assert seed_prompt.system_message == phase2_prompt.system_message
    assert seed_prompt.user_message == phase2_prompt.user_message


def test_phase2_prompt_includes_format_block_functional():
    """Phase-2 prompt must include the starter-code format block."""
    signature = "def foo(x: int) -> int:"
    result = format_compas_phase2_prompt(ZERO_SHOT_INSTRUCTION, "problem", signature)
    assert "starter code" in result.user_message


def test_phase2_prompt_includes_format_block_stdin():
    """Phase-2 prompt must include stdin format instructions."""
    result = format_compas_phase2_prompt(ZERO_SHOT_INSTRUCTION, "problem", signature="")
    lower = result.user_message.lower()
    assert "stdin" in lower or "standard input" in lower


def test_phase2_prompt_expert_system_message():
    """Phase-2 prompt must use the expert system message, not the generic one."""
    result = format_compas_phase2_prompt(ZERO_SHOT_INSTRUCTION, "problem", "def f():", is_instruct=True)
    assert "expert" in result.system_message.lower()
    assert "helpful coding assistant" not in result.system_message


def test_phase2_prompt_evolved_instruction_differs_from_t1():
    """An evolved instruction should change the user_message while keeping the system_message."""
    evolved = "Carefully analyze constraints and edge cases, then implement a correct Python solution."
    signature = "def foo(x: int) -> int:"
    t1 = format_prompt("zero_shot", "problem", signature, is_instruct=True)
    phase2_prompt = format_compas_phase2_prompt(evolved, "problem", signature, is_instruct=True)

    # System message stays the same.
    assert t1.system_message == phase2_prompt.system_message
    # User message differs only in the intro text.
    assert evolved in phase2_prompt.user_message
    assert "starter code" in phase2_prompt.user_message  # format block still present
