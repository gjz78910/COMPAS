"""Prompt-family formatters for code generation.

Templates align with the research plan:
  zero_shot: Zero-shot          — Problem only (Jain et al. ICLR 2025)
  few_shot: Few-shot           — 3 solved examples + problem (Xu et al. 2024)
  chain_of_thought: CoT                — "Think step by step, then write code" (Yang et al. TSE 2024)
  structured_chain_of_thought: Structured CoT     — Algorithm steps → pseudocode → Python (Li et al. TOSEM 2025)
  self_planning: Self-Planning      — "First plan subtasks, then implement each" (Jiang et al. TOSEM 2024)
"""

import ast
import re
from dataclasses import dataclass
from typing import Optional


CODE_ONLY_RULES = (
    "Enclose your complete solution in a single Python code block:\n"
    "```python\n"
    "# your solution here\n"
    "```"
)

# zero_shot's exact introductory instruction — used as the phase-2 seed so seed == zero_shot.
ZERO_SHOT_INSTRUCTION = (
    "You will be given a problem specification and will generate a correct Python "
    "solution that matches the specification and passes all tests."
)

# Matches evalscope's FORMATTING_WITHOUT_STARTER_CODE constant
_STDIN_FORMAT_INSTRUCTION = (
    "Please read the inputs from stdin solve the problem and write the answer to stdout. "
    "You only need to write the solution."
)


def _is_stdin(signature: str) -> bool:
    """Return True when no starter code/signature is present (stdin-style problem)."""
    return not signature or not signature.strip()


def _stdin_format_block() -> str:
    """Format block shown to the model for stdin problems (matches evalscope's format_prompt)."""
    return (
        f"### Format: {_STDIN_FORMAT_INSTRUCTION}\n"
        "```python\n"
        "# YOUR CODE HERE\n"
        "```\n"
    )


def _functional_format_block(signature: str) -> str:
    """Format block shown to the model for functional (starter-code) problems."""
    return (
        "You will use the following starter code to write the solution to the problem "
        "and enclose your code within delimiters.\n"
        f"```python\n{signature}\n```\n"
    )


@dataclass
class FormattedPrompt:
    """A formatted prompt ready to send to the model."""
    template_id: str
    system_message: Optional[str]
    user_message: str
    is_chat: bool  # True = chat/instruct format, False = completion format


def format_compas_phase2_prompt(
    instruction: str,
    prompt: str,
    signature: str,
    is_instruct: bool = True,
) -> FormattedPrompt:
    """Format prompt using a phase-2-evolved instruction.

    Produces a complete prompt identical in structure to zero_shot: same expert system
    message, same format block (functional or stdin), same CODE_ONLY_RULES.
    Only the introductory instruction text differs from zero_shot's static intro.
    When instruction == ZERO_SHOT_INSTRUCTION the output is 100% identical to zero_shot.
    """
    if is_instruct:
        system_msg = (
            "You are an expert Python programmer. You will be given a question "
            "(problem specification) and will generate a correct Python program that "
            "matches the specification and passes all tests. "
            "You will NOT return anything except for the program."
        )
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        user_msg = (
            f"{instruction}\n\n"
            f"Problem:\n{prompt}\n\n"
            f"{fmt_block}\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(template_id="phase2", system_message=system_msg, user_message=user_msg, is_chat=True)
    else:
        return FormattedPrompt(
            template_id="phase2",
            system_message=None,
            user_message=f"{prompt}\n\n{signature}\n",
            is_chat=False,
        )


def format_prompt(
    template_id: str,
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]] = None,
    is_instruct: bool = True,
) -> FormattedPrompt:
    """Format a problem into a prompt using the specified template."""
    if template_id == "phase2":
        raise ValueError(
            "template_id='phase2' requires an instruction_prefix — use format_compas_phase2_prompt() instead"
        )
    formatters = {
        "zero_shot": _format_zero_shot,
        "few_shot": _format_few_shot,
        "chain_of_thought": _format_chain_of_thought,
        "structured_chain_of_thought": _format_structured_chain_of_thought,
        "self_planning": _format_self_planning,
        "expert_zero_shot": _format_expert_zero_shot,
        "trace_through": _format_trace_through,
        "constraint_first": _format_constraint_first,
        "pattern_match": _format_pattern_match,
        "expert_few_shot": _format_expert_few_shot,
    }
    if template_id not in formatters:
        raise ValueError(f"Unknown template: {template_id}")
    return formatters[template_id](prompt, signature, few_shot_examples, is_instruct)


def _format_zero_shot(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """zero_shot: Zero-shot — Problem only.

    Ref: Jain et al. ICLR 2025 (LiveCodeBench)
    Matches evalscope's default prompt format for both functional and stdin problems.
    """
    if is_instruct:
        system_msg = (
            "You are an expert Python programmer. You will be given a question "
            "(problem specification) and will generate a correct Python program that "
            "matches the specification and passes all tests. "
            "You will NOT return anything except for the program."
        )
        if _is_stdin(signature):
            fmt_block = _stdin_format_block()
        else:
            fmt_block = _functional_format_block(signature)
        user_msg = (
            f"You will be given a problem specification and will generate a correct Python "
            f"solution that matches the specification and passes all tests.\n\n"
            f"Problem:\n{prompt}\n\n"
            f"{fmt_block}\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="zero_shot",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        # Completion-style for base models (e.g. StarCoder2)
        user_msg = (
            f"{prompt}\n\n"
            f"{signature}\n"
        )
        return FormattedPrompt(
            template_id="zero_shot",
            system_message=None,
            user_message=user_msg,
            is_chat=False,
        )


def _format_few_shot(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """few_shot: Few-shot — 3 solved examples + problem.

    Ref: Xu et al. 2024
    """
    examples_text = ""
    if few_shot_examples:
        for i, ex in enumerate(few_shot_examples[:3], 1):
            examples_text += (
                f"# Example {i}\n"
                f"# Task: {ex['prompt']}\n"
                f"{ex['code']}\n\n"
            )

    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        if _is_stdin(signature):
            fmt_block = _stdin_format_block()
            task_intro = "Now write a Python solution for the following task:\n\n"
        else:
            fmt_block = _functional_format_block(signature)
            task_intro = "Now write a Python function for the following task:\n\n"
        user_msg = (
            f"Here are some example Python functions:\n\n"
            f"{examples_text}"
            f"{task_intro}"
            f"# Task: {prompt}\n\n"
            f"{fmt_block}\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="few_shot",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        # Completion-style for base models
        user_msg = f"{examples_text}# Task: {prompt}\n{signature}\n"
        return FormattedPrompt(
            template_id="few_shot",
            system_message=None,
            user_message=user_msg,
            is_chat=False,
        )


def _format_chain_of_thought(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """chain_of_thought: Chain-of-Thought (CoT) — "Think step by step, then write code."

    Ref: Yang et al. TSE 2024
    """
    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"Think step by step silently about how to solve this problem.\n"
            f"Then write the final Python code.\n"
            f"Do not output your reasoning.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="chain_of_thought",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        # Base model: CoT as code comments before the function signature
        user_msg = (
            f"# Task: {prompt}\n"
            f"# Let's think step by step:\n"
            f"# 1. Understand the input and output\n"
            f"# 2. Plan the algorithm\n"
            f"# 3. Implement the solution\n\n"
            f"{signature}\n"
        )
        return FormattedPrompt(
            template_id="chain_of_thought",
            system_message=None,
            user_message=user_msg,
            is_chat=False,
        )


def _format_structured_chain_of_thought(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """structured_chain_of_thought: Structured CoT (SCoT) — Algorithm steps → pseudocode → Python.

    Ref: Li et al. TOSEM 2025
    """
    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"First, plan your solution using sequence, branch, and loop structures. "
            f"For example:\n"
            f"- Sequence: step1, then step2, then step3\n"
            f"- Branch: if condition then ... else ...\n"
            f"- Loop: for each element in collection do ...\n\n"
            f"Do this planning silently, then write the final Python code.\n"
            f"Do not output the plan text.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="structured_chain_of_thought",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        # Base model: structured plan as code comments before the function
        user_msg = (
            f"# Task: {prompt}\n"
            f"# Algorithm:\n"
            f"# - Sequence: process inputs, compute result, return output\n"
            f"# - Branch: handle edge cases with if/else\n"
            f"# - Loop: iterate over elements as needed\n\n"
            f"{signature}\n"
        )
        return FormattedPrompt(
            template_id="structured_chain_of_thought",
            system_message=None,
            user_message=user_msg,
            is_chat=False,
        )


def _format_self_planning(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """self_planning: Self-Planning — "First plan subtasks, then implement each."

    Ref: Jiang et al. TOSEM 2024
    """
    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"First, decompose the problem into a list of subtasks. "
            f"For each subtask, describe what it should accomplish.\n\n"
            f"Do this decomposition silently, then implement the complete function.\n"
            f"Do not output the subtask list.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="self_planning",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        # Base model: subtask plan as code comments before the function
        user_msg = (
            f"# Task: {prompt}\n"
            f"# Subtasks:\n"
            f"# 1. Parse and validate the input\n"
            f"# 2. Implement the core logic\n"
            f"# 3. Return the result\n\n"
            f"{signature}\n"
        )
        return FormattedPrompt(
            template_id="self_planning",
            system_message=None,
            user_message=user_msg,
            is_chat=False,
        )


def _format_expert_zero_shot(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """expert_zero_shot: Expert zero-shot — expert role priming + efficiency focus."""
    if is_instruct:
        system_msg = "You are an expert competitive programmer specializing in efficient algorithms."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"Implement the most efficient correct solution.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="expert_zero_shot",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        user_msg = f"{prompt}\n\n{signature}\n"
        return FormattedPrompt(template_id="expert_zero_shot", system_message=None, user_message=user_msg, is_chat=False)


def _format_trace_through(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """trace_through: Trace-through — mentally trace I/O before coding."""
    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"Before coding, mentally trace what the {'program outputs' if _is_stdin(signature) else 'function returns'} for one simple input.\n"
            f"Then write the {'solution' if _is_stdin(signature) else 'function'}.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="trace_through",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        user_msg = f"{prompt}\n\n{signature}\n"
        return FormattedPrompt(template_id="trace_through", system_message=None, user_message=user_msg, is_chat=False)


def _format_constraint_first(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """constraint_first: Constraint-first — identify constraints and edge cases before implementing."""
    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"Note the input constraints and edge cases (empty input, boundary values).\n"
            f"Then implement the {'solution' if _is_stdin(signature) else 'function'}.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="constraint_first",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        user_msg = f"{prompt}\n\n{signature}\n"
        return FormattedPrompt(template_id="constraint_first", system_message=None, user_message=user_msg, is_chat=False)


def _format_pattern_match(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """pattern_match: Pattern-match — identify the algorithmic pattern, then implement."""
    if is_instruct:
        system_msg = "You are a helpful coding assistant."
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        task_verb = "solution" if _is_stdin(signature) else "function"
        user_msg = (
            f"Write a Python {task_verb} that satisfies the following requirement:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"Identify the algorithmic pattern (sorting, BFS, DP, two-pointers, etc.) "
            f"that applies to this problem, then implement the {'solution' if _is_stdin(signature) else 'function'}.\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="pattern_match",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        user_msg = f"{prompt}\n\n{signature}\n"
        return FormattedPrompt(template_id="pattern_match", system_message=None, user_message=user_msg, is_chat=False)


def _format_expert_few_shot(
    prompt: str,
    signature: str,
    few_shot_examples: Optional[list[dict]],
    is_instruct: bool,
) -> FormattedPrompt:
    """expert_few_shot: Expert few-shot — expert role + 2 demos from few_shot_examples."""
    if is_instruct:
        system_msg = "You are an expert competitive programmer."
        examples_text = ""
        if few_shot_examples:
            for i, ex in enumerate(few_shot_examples[:2], 1):
                examples_text += (
                    f"# Example {i}\n"
                    f"# Task: {ex['prompt']}\n"
                    f"{ex['code']}\n\n"
                )
        fmt_block = _stdin_format_block() if _is_stdin(signature) else _functional_format_block(signature)
        user_msg = (
            f"{examples_text}"
            f"Solve this problem:\n\n"
            f"{prompt}\n\n"
            f"{fmt_block}\n"
            f"{CODE_ONLY_RULES}"
        )
        return FormattedPrompt(
            template_id="expert_few_shot",
            system_message=system_msg,
            user_message=user_msg,
            is_chat=True,
        )
    else:
        user_msg = f"{prompt}\n\n{signature}\n"
        return FormattedPrompt(template_id="expert_few_shot", system_message=None, user_message=user_msg, is_chat=False)


def extract_code_block(text: str) -> str:
    """Extract Python code from model output.

    Handles:
    - ```python ... ``` blocks
    - ``` ... ``` blocks
    - Raw code (no fences)
    """
    if not text:
        return ""

    def _parse_ok(code: str) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _is_trivial_identifier(code: str) -> bool:
        lines = [line.strip() for line in code.splitlines() if line.strip()]
        if len(lines) != 1:
            return False
        token = lines[0]
        if token.lower() in ("python", "py"):
            return True
        return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token))

    def _normalize_lines(code: str) -> list[str]:
        lines = [line.rstrip() for line in code.strip().split("\n")]
        while lines and (not lines[-1].strip() or lines[-1].strip().startswith("```")):
            lines.pop()
        return lines

    def _candidate_start_indices(lines: list[str]) -> list[int]:
        starts = [0]
        for i, line in enumerate(lines):
            token = line.strip()
            if token.startswith(("def ", "class ", "@", "import ", "from ")):
                starts.append(i)
        # Preserve order, remove duplicates
        return list(dict.fromkeys(starts))

    def _strip_leading_noise(lines: list[str]) -> list[str]:
        """Drop leading prose/fence labels and start from likely code."""
        if not lines:
            return lines

        for i, line in enumerate(lines):
            token = line.strip()
            if not token:
                continue
            if token.lower() in ("python", "py"):
                continue
            if token.startswith(("def ", "class ", "@", "import ", "from ")):
                return lines[i:]
            if token.startswith("```"):
                continue
            # First non-empty line is prose; keep looking for code starts.
        return lines

    def _largest_parseable_chunk(code: str) -> str:
        lines = _normalize_lines(code)
        if not lines:
            return ""

        for start in _candidate_start_indices(lines):
            suffix = lines[start:]
            for end in range(len(suffix), 0, -1):
                candidate = "\n".join(suffix[:end]).strip()
                if candidate and _parse_ok(candidate) and not _is_trivial_identifier(candidate):
                    return candidate
        return ""

    fenced_blocks = [
        block.strip()
        for block in re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
        if block.strip()
    ]

    # Recover unclosed fenced output (common when generations hit token limit).
    unclosed = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
    if unclosed:
        tail = unclosed.group(1).strip()
        if tail:
            fenced_blocks.append(tail)

    for block in reversed(fenced_blocks):
        parsed = _largest_parseable_chunk(block)
        if parsed:
            return parsed
    if fenced_blocks:
        lines = _strip_leading_noise(_normalize_lines(fenced_blocks[-1]))
        return "\n".join(lines).strip()

    raw = text.strip().strip("`").strip()
    parsed_raw = _largest_parseable_chunk(raw)
    if parsed_raw:
        return parsed_raw

    lines = _strip_leading_noise(_normalize_lines(raw))
    for start in _candidate_start_indices(lines):
        candidate = "\n".join(lines[start:]).strip()
        if candidate:
            return candidate

    return raw
