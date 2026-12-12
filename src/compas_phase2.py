"""COMPAS phase-2 search: reflective joint prompt+decoding evolution.

COMPAS's phase-2 search adapts GEPA (Agrawal et al. 2025), using the
vendored gepa library (gepa/, see third_party/gepa/) as the optimization
engine directly.  The adapters
below plug COMPAS evaluation and reflection into that engine while
preserving the same external interface used by experiments/.

Reference: https://arxiv.org/abs/2507.19457
"""

import json
import hashlib
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from src.compas_router import COMPASRouter
from src.config import (
    TEMPERATURE_VALUES,
    TOP_P_VALUES,
    FREQUENCY_PENALTY_VALUES,
    PipelineConfig,
    SamplingParams,
)
from src.evaluation_dataset import EvaluationDataset
from src.costing import optimizer_cost_value
from src.compas_offline_core import (
    DIFFICULTY_ORDER,
    normalize_difficulty,
)
from src.templates import ZERO_SHOT_INSTRUCTION

JOINT_MODEL_POOL = ("deepseek-v4-flash", "deepseek-v4-pro")

# ---------------------------------------------------------------------------
# GEPA library path setup
# ---------------------------------------------------------------------------
_GEPA_LIB_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "gepa", "src")
if os.path.isdir(_GEPA_LIB_SRC) and _GEPA_LIB_SRC not in sys.path:
    sys.path.insert(0, _GEPA_LIB_SRC)

# Imported lazily inside functions to tolerate missing gepa/ during unit tests
# that only import helpers.  The actual optimization entry-points require gepa.

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Injected into the reflection prompt as domain knowledge about established
# prompt engineering strategies for code generation, so the LLM has concrete
# patterns to draw from rather than generating free-form text from scratch.
_TEMPLATE_INSTRUCTIONS: dict[str, str] = {
    "zero_shot (Zero-shot)": (
        "Write a Python function that satisfies the following requirement:"
    ),
    "few_shot (Few-shot)": (
        "Here are some example Python functions. "
        "Now write a Python function for the following task:"
    ),
    "chain_of_thought (Chain-of-Thought)": (
        "Write a Python function that satisfies the following requirement. "
        "Think step by step silently about how to solve this problem. "
        "Then write the final Python code. Do not output your reasoning."
    ),
    "structured_chain_of_thought (Structured CoT)": (
        "Write a Python function that satisfies the following requirement. "
        "First, plan your solution using sequence, branch, and loop structures "
        "(sequence: step1 then step2; branch: if condition then … else …; "
        "loop: for each element do …). "
        "Do this planning silently, then write the final Python code. "
        "Do not output the plan text."
    ),
    "self_planning (Self-Planning)": (
        "Write a Python function that satisfies the following requirement. "
        "First, decompose the problem into a list of subtasks. "
        "For each subtask, describe what it should accomplish. "
        "Do this decomposition silently, then implement the complete function. "
        "Do not output the subtask list."
    ),
}

# Pre-formatted menu string injected into the reflection prompt.
_TEMPLATE_MENU_TEXT: str = "\n".join(
    f"  [{name}]\n  \"{text}\""
    for name, text in _TEMPLATE_INSTRUCTIONS.items()
)

_AGENTLESS_TEMPLATE_INSTRUCTIONS: dict[str, str] = {
    "A1 (Default Agentless)": "",
    "A2 (Patch Minimality)": (
        "Produce the smallest correct patch for the reported bug. Preserve existing "
        "behavior unless the issue statement explicitly requires a change."
    ),
    "A3 (Localization Check)": (
        "Before editing, verify that the selected file and function/class directly "
        "match the issue. Prefer targeted edits over broad rewrites."
    ),
    "A4 (Regression-Aware Repair)": (
        "Implement the fix in a way that satisfies the issue and avoids breaking "
        "nearby documented behavior, edge cases, and existing public APIs."
    ),
    "A5 (Patch-Format Discipline)": (
        "Return only a valid source-code patch for the repository files. Do not add "
        "explanations, markdown, or unrelated formatting."
    ),
}

_AGENTLESS_TEMPLATE_MENU_TEXT: str = "\n".join(
    f"  [{name}]\n  \"{text or '[empty default Agentless prefix]'}\""
    for name, text in _AGENTLESS_TEMPLATE_INSTRUCTIONS.items()
)


# Reflection sampling params (greedy, deterministic)
_REFLECT_SAMPLING = {
    "temperature": 0.0,
    "top_p": 1.0,
    "frequency_penalty": 0.0,
    "top_k": -1,
}
# Retry settings for reflection backend calls (mirrors evaluator retry logic)
_REFLECT_MAX_RETRIES = 3
_REFLECT_RETRY_BACKOFF_S = 10.0
# When the reflection LLM's proposal is unparseable or fails our own content
# validation (missing evidence link, generic/overfit instruction, etc.), we
# regenerate instead of silently discarding the model's output. This many
# extra attempts before giving up and reusing a fallback candidate.
_REFLECT_VALIDATION_RETRIES = 2

# Pareto front size cap (keep diversity manageable)
_MAX_PARETO_SIZE = 30
_DEFAULT_TEMPERATURE = 0.0
_DEFAULT_TOP_P = 0.75
_DEFAULT_FREQUENCY_PENALTY = 0.0
_DEFAULT_STATIC_HISTORY_MAX = 10
_INIT_SEED_TEMPERATURE = float(os.environ.get("COMPAS_PHASE2_INIT_TEMPERATURE", str(_DEFAULT_TEMPERATURE)))
_INIT_SEED_FREQUENCY_PENALTY = float(
    os.environ.get("COMPAS_PHASE2_INIT_FREQUENCY_PENALTY", str(_DEFAULT_FREQUENCY_PENALTY))
)
_JOINT_TARGET = "joint"


def _agentless_mode() -> bool:
    return os.environ.get("COMPAS_PHASE2_AGENTLESS_MODE", "0") == "1"


def _agent_backend_mode() -> str:
    return os.environ.get("COMPAS_PHASE2_AGENT_BACKEND", "agentless" if _agentless_mode() else "llm").strip()


def _mini_swe_mode() -> bool:
    return _agent_backend_mode() in {"mini-swe-agent", "mini", "mini_swe_agent"}


def _agent_repair_mode() -> bool:
    return _agentless_mode() or _mini_swe_mode()


def _model_id_from_env() -> str:
    return str(os.environ.get("SWEBENCH_AGENT_MODEL") or os.environ.get("COMPAS_MODEL_ID") or "").strip()


def _mini_swe_ds_thinking_mode() -> bool:
    """DeepSeek thinking mode ignores/constrains sampling; no-thinking must still tune it."""
    if not _mini_swe_mode():
        return False
    model_id = _model_id_from_env()
    if not model_id.startswith("deepseek-v4"):
        return False
    return os.environ.get("COMPAS_MINI_SWE_DISABLE_THINKING", "0") != "1"


# Default seed instruction for agent-repair mode (mini-swe-agent/Agentless on
# SWE-bench). Prior seed was empty text, leaving reflection to invent guidance
# from scratch within a very small per-round budget (typically 1-3 rounds).
# Three parts, from two different, independent motivations -- do not conflate
# them as "the same paper's finding":
# 1) A state-tracking + anti-repetition directive: our own hypothesis for
#    reducing in-episode confusion/repetition over a 20-50 turn trajectory.
#    Not validated by any external source; an independent idea.
# 2) A "Known Failure Patterns" scaffold that reflection is expected to GROW
#    round over round (append concrete, evidence-tied bullets; do not discard
#    them for fresh prose) -- and 3) a mandatory pre-submission verification
#    step. These two are the actual external-evidence-aligned parts: they
#    approximate, within COMPAS's prompt-only search (no new tools/harness),
#    the two components an agent-harness ablation study found to matter --
#    a persistent, concrete lessons record (not a static role/workflow
#    description) and a forced pre-submission consistency check.
_AGENT_REPAIR_DEFAULT_INSTRUCTION = (
    "Maintain a running state note, updated after every step: "
    "(1) facts confirmed so far about the root cause, "
    "(2) the current best hypothesis, "
    "(3) specific commands/edits already tried that failed. "
    "Before any new investigation step or edit, check it against this note; "
    "if it matches something already tried and failed, choose a different "
    "approach instead of repeating it.\n\n"
    "Before running the submission command, verify: re-read the exact "
    "failing test's expected output and confirm the patch actually produces "
    "it; do not submit on the assumption that the fix is correct.\n\n"
    "## Known Failure Patterns\n"
    "(none recorded yet -- add a concrete bullet here whenever a specific, "
    "reusable lesson is learned from a failure, e.g. \"for <bug category>, "
    "<specific rule>\"; keep prior bullets, do not replace this section with "
    "generic advice)"
)


def _default_instruction() -> str:
    seed_path = os.environ.get("COMPAS_PHASE2_INITIAL_INSTRUCTION_FILE", "").strip()
    if seed_path:
        try:
            return open(seed_path, encoding="utf-8").read().strip()
        except OSError as exc:
            raise RuntimeError(f"Cannot read COMPAS_PHASE2_INITIAL_INSTRUCTION_FILE={seed_path}: {exc}") from exc
    seed_text = os.environ.get("COMPAS_PHASE2_INITIAL_INSTRUCTION", "").strip()
    if seed_text:
        return seed_text
    return _AGENT_REPAIR_DEFAULT_INSTRUCTION if _agent_repair_mode() else ZERO_SHOT_INSTRUCTION


def _initial_seed_top_p() -> float:
    raw = os.environ.get("COMPAS_PHASE2_INIT_TOP_P")
    if raw is not None and str(raw).strip():
        return float(raw)
    return 0.55 if _agent_repair_mode() else _DEFAULT_TOP_P


# Stage 2. Start from the seed instruction and decoding parameters before reflection.
def _seed_candidate(*, fix_sampling: bool = False) -> dict:
    """Initial phase-2 candidate; fixed-sampling modes freeze at the real Default
    replay config (t0.0/p0.55/f0.0 for LCB), not an arbitrary seed value —
    ablations that freeze sampling must be comparable to the actual Default
    baseline, not some other config.
    """
    return {
        "instruction": _default_instruction(),
        "temperature": _DEFAULT_TEMPERATURE if fix_sampling else _INIT_SEED_TEMPERATURE,
        "top_p": 0.55 if fix_sampling else _initial_seed_top_p(),
        "frequency_penalty": _DEFAULT_FREQUENCY_PENALTY if fix_sampling else _INIT_SEED_FREQUENCY_PENALTY,
    }


def _seed_candidate_from_history_row(row: dict) -> dict:
    """Reconstruct the candidate attached to a history row."""
    candidate = row.get("candidate") if isinstance(row.get("candidate"), dict) else {}
    instruction = _history_instruction(row)
    return {
        "instruction": instruction,
        "temperature": float(row.get("temperature", candidate.get("temperature", _DEFAULT_TEMPERATURE)) or 0.0),
        "top_p": float(row.get("top_p", candidate.get("top_p", _DEFAULT_TOP_P)) or _DEFAULT_TOP_P),
        "frequency_penalty": float(
            row.get("frequency_penalty", candidate.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY)) or 0.0
        ),
    }


def _template_menu_text() -> str:
    return _AGENTLESS_TEMPLATE_MENU_TEXT if _agent_repair_mode() else _TEMPLATE_MENU_TEXT


def _reflection_system_prompt() -> str:
    if _mini_swe_mode():
        return (
            "Your task is to improve a prompt/configuration used by mini-SWE-agent "
            "for SWE-bench repository bug repair.\n"
            "Do NOT solve the bug directly.\n"
            "Editable candidate fields:\n"
            "1) structured_prompt: one JSON object containing safe agent guidance slots\n"
            "2) instruction: backward-compatible flat guidance string, only if structured_prompt is unavailable\n"
            "3) sampling: temperature, top_p, frequency_penalty\n\n"
            "Read-only agent context:\n"
            "- mini-SWE-agent is an interactive shell agent, not a direct patch generator\n"
            "- it must inspect the repository, run targeted commands/tests, edit files, "
            "and submit the final patch through its normal workflow\n"
            "- the official tool protocol, PR description, task instructions, and patch submission command are fixed\n"
            "- good structured prompts improve investigation, localization, patch creation, testing, "
            "failure recovery, and final submission behavior without replacing the shell-agent protocol\n\n"
            "Sampling guide:\n"
            "- temperature (0.0-1.0): lower = more deterministic shell/edit decisions; "
            "small nonzero values can escape repeated behavior\n"
            "- top_p (0.05-0.95): lower = narrower/more conservative, higher = broader/more diverse\n"
            "- frequency_penalty (-0.5-0.5): usually keep near 0 for code repair\n"
            "- If DeepSeek thinking mode is enabled, sampling is read-only; if no-thinking is enabled, "
            "sampling is editable and should be tuned with the prompt when prompt-only candidates fail\n\n"
            "Optimization objective:\n"
            "- Prioritize resolved SWE-bench tasks\n"
            "- Treat no patch/no submission as a first-class failure to fix\n"
            "- Use trajectory, patch/no-patch status, tests, history, and Pareto evidence\n"
            "- Keep improvements robust beyond the mini-batch\n"
            "- For generated-but-failing patches, return a concrete reusable rule tied to the failing test, patch diff, or output; generic debug workflow is not enough\n"
            "- Generalize from failure evidence: do not paste training-specific file paths, function names, or test names into the reusable prompt unless they describe a general repair category\n"
            "- Change sampling only when the failure pattern supports it, such as no-patch, timeout, or repeated exploration failure\n\n"
            "State-tracking guidance (prioritize this over role/persona wording):\n"
            "- A static description of the agent's role or a generic investigate-edit-test workflow has "
            "repeatedly shown little to no effect on this benchmark -- do not spend the instruction budget "
            "restating it\n"
            "- Instead, prefer instructions that give the agent a persistent, updated-every-step state note: "
            "what has been confirmed so far, the current best hypothesis for the root cause, and which "
            "specific edits/approaches have already been tried and failed\n"
            "- Include an explicit check: before repeating a command, edit, or investigation path, the agent "
            "should compare it against its own state note and change strategy if that path already failed\n\n"
            "Known Failure Patterns section (this is the external-evidence-aligned part):\n"
            "- The current candidate's instruction may contain a '## Known Failure Patterns' section -- a "
            "growing bulleted list of concrete, reusable lessons (e.g. 'for <bug category>, <specific rule>'), "
            "not generic advice\n"
            "- APPEND a new bullet to this section when this round's failure evidence teaches a concrete, "
            "reusable lesson; KEEP existing bullets -- do not delete them or collapse the section back into a "
            "role/workflow paragraph\n"
            "- If the section says 'none recorded yet' and you have real evidence, replace that placeholder "
            "with your first concrete bullet\n"
            "- A persistent, growing record of concrete lessons has shown a larger effect on this benchmark "
            "than a static role/workflow description -- prioritize extending it over rewriting prose\n\n"
            "Pre-submission verification (keep this in the instruction, do not remove it):\n"
            "- The instruction should always retain a step requiring the agent to re-check the exact failing "
            "test's expected output against its patch before running the submission command\n\n"
            "Output contract: return exactly one JSON object and no extra text."
        )
    if _agentless_mode():
        return (
            "Your task is to improve a prompt/configuration used by Agentless "
            "for SWE-bench repository bug repair.\n"
            "Do NOT solve the bug directly.\n"
            "Editable candidate fields:\n"
            "1) instruction (an optional prefix prepended to Agentless localization and repair prompts)\n"
            "2) sampling: temperature, top_p, frequency_penalty\n\n"
            "Read-only agent context:\n"
            "- Agentless already performs file localization, related-location selection, "
            "edit-location selection, patch generation, reranking, and SWE-bench evaluation\n"
            "- the instruction should guide localization precision and patch repair behavior; "
            "it must not ask for a standalone Python function\n\n"
            "Sampling guide:\n"
            "- temperature (0.0-1.0): lower = deterministic, higher = more diverse localization/repair samples\n"
            "- top_p (0.05-0.95): lower = narrower token set, higher = broader token set\n"
            "- frequency_penalty (-0.5-0.5): usually keep near 0 for code patches\n\n"
            "Optimization objective:\n"
            "- Prioritize higher resolved rate for the same SWE-bench difficulty/type group\n"
            "- Use failure evidence, patch/no-patch status, history, Pareto, and trajectory evidence\n"
            "- Keep improvements robust beyond the mini-batch\n\n"
            "Output contract: return exactly one JSON object and no extra text."
        )
    return _REFLECT_JOINT_SYSTEM


def _reflection_style_text() -> str:
    style = os.environ.get("COMPAS_PHASE2_REFLECTION_STYLE", "standard").strip().lower()
    if style in {"", "standard"}:
        return ""
    if style == "bad_patch_test_aware":
        return (
            "## Reflection Style: bad-patch test-aware\n"
            "- Treat generated-but-failing patches as the main learning signal.\n"
            "- Use failing test names, assertion output, and patch snippets to infer why the edit was wrong.\n"
            "- The new prompt must mention at least one concrete behavior learned from the observed failing tests or patch diffs.\n"
            "- Convert exact file/function/test evidence into a reusable behavior rule; do not copy many task-specific identifiers into the deployable prompt.\n"
            "- Prefer instructions that improve localization precision, expected-vs-actual reasoning, and minimal semantic edits.\n"
            "- Avoid generic advice like 'reproduce, localize, make minimal edit, run tests' unless it is tied to the observed failure pattern.\n"
            "- Avoid generic patch-format reminders unless the failure is actually no-patch.\n\n"
        )
    if style == "no_patch_decisive":
        return (
            "## Reflection Style: no-patch decisive\n"
            "- Treat no-patch/no-submission as the main learning signal.\n"
            "- Prefer instructions that force moving from analysis to a concrete repository edit.\n"
            "- For mini-SWE-agent, preserve shell/tool use and ask for inspect-edit-test-submit behavior.\n"
            "- For Agentless, improve file/function/edit-location selection and then ask for a minimal valid repository patch.\n\n"
        )
    if style == "agent_native":
        return (
            "## Reflection Style: agent-native\n"
            "- Optimize for the actual agent scaffold, not standalone code generation.\n"
            "- For Agentless, improve localization, repair, and reranking behavior.\n"
            "- For mini-SWE-agent, improve shell investigation, file editing, targeted checks, and final patch submission.\n"
            "- Keep the instruction short enough to guide the agent without replacing its tool protocol.\n\n"
        )
    if style == "trace_rich":
        return (
            "## Reflection Style: trace-rich\n"
            "- Prioritize concrete trace evidence over generic prompt templates.\n"
            "- Use failure buckets, patch/no-patch status, failing tests, patch snippets, and gate reasons.\n"
            "- Ignore infrastructure noise unless infra is dominant.\n"
            "- Make one specific, testable change to instruction and/or sampling.\n\n"
        )
    if style == "format_guard":
        return (
            "## Reflection Style: Agentless format guard\n"
            "- Treat empty normalized patches from verbose repair outputs as a patch-format failure.\n"
            "- Preserve Agentless' staged protocol: localization must output locations, repair must output patch blocks.\n"
            "- Prefer short, stage-aware instructions that stop analysis-only answers and force a concrete patch.\n"
            "- Do not ask Agentless to write standalone functions or replace its built-in localization/repair workflow.\n\n"
        )
    return f"## Reflection Style: {style}\n- Use this named style as an extra reflection condition.\n\n"


@dataclass(frozen=True)
class DifficultySearchPolicy:
    name: str
    mode: str
    reflection_text: str
    require_no_protected_regression: bool
    accept_fixed_failure_with_higher_cost: bool
    accept_failing_test_gain_with_higher_cost: bool
    cost_sensitive_ties: bool


def _difficulty_search_policy(difficulty_group: Optional[str]) -> Optional[DifficultySearchPolicy]:
    if os.environ.get("COMPAS_PHASE2_DIFFICULTY_POLICY", "auto").strip().lower() == "off":
        return None
    raw_label = str(difficulty_group or "").strip().lower()
    if raw_label not in {"easy", "medium", "hard"}:
        return None
    label = {"easy": "Easy", "medium": "Medium", "hard": "Hard"}[raw_label]
    if label == "Easy":
        return DifficultySearchPolicy(
            name="Easy",
            mode="conservative",
            reflection_text=(
                "## Difficulty Policy: Easy / conservative\n"
                "SWE-bench difficulty definition: Easy means a human maintainer is expected to fix it in under 15 minutes.\n"
                "Search meaning: this should be a fast, local bug fix, not a long investigation.\n"
                "- Protect default-passing behavior first; Easy is near ceiling.\n"
                "- Tell the agent to identify the directly implicated file/function, make the smallest semantic edit, and run one targeted check.\n"
                "- Reflection must produce one concrete reusable bug-pattern rule, not a generic local-fix workflow.\n"
                "- Derive that rule from the exact failed assertion, output mismatch, or patch mistake: e.g. value serialization/fallback, renderer whitespace suppression, escaping/delimiter preservation, field-specific display behavior, or API edge-case handling.\n"
                "- The deployable prompt should tell the agent to compare expected vs actual output before editing and to avoid the previous wrong edit pattern.\n"
                "- If two Easy failures have different patterns, prefer a narrow candidate for the dominant/current pattern over one broad combined prompt.\n"
                "- If the issue is clear after inspecting the directly implicated code and one focused test/example, submit; do not keep searching.\n"
                "- Avoid broad repository exploration, broad refactors, large test suites, or speculative edits.\n"
                "- Reject candidates that only say localize, make a minimal edit, run a targeted test, avoid refactors, or preserve behavior without naming the bug-pattern rule.\n"
                "- A useful Easy candidate should fix a default-failed task without breaking protected successes or increasing runtime/tokens.\n"
            ),
            require_no_protected_regression=True,
            accept_fixed_failure_with_higher_cost=True,
            accept_failing_test_gain_with_higher_cost=True,
            cost_sensitive_ties=True,
        )
    if label == "Medium":
        return DifficultySearchPolicy(
            name="Medium",
            mode="balanced",
            reflection_text=(
                "## Difficulty Policy: Medium / balanced\n"
                "SWE-bench difficulty definition: Medium means a human maintainer is expected to need about 15 minutes to 1 hour.\n"
                "Search meaning: the fix may require understanding a nearby interaction across a few files, but should still stay bounded.\n"
                "- Use both failed cases and protected successes: fix the observed failure pattern without losing existing wins.\n"
                "- Tell the agent to trace the failing test or issue symptom to the responsible API/function, then inspect the closest related caller/helper/model path.\n"
                "- Before editing, classify the failure as API behavior, edge case, parser/serializer, ORM/query, compatibility, or test expectation mismatch; choose the repair strategy from that classification.\n"
                "- Encourage one or two targeted commands/tests after editing, not a full-suite run.\n"
                "- For bad-patch failures, force expected-vs-actual reasoning from the failing test output before editing.\n"
                "- For repeated 0/3 mini results, change the repair strategy, not just the wording: e.g. inspect adjacent implementation + existing tests before patching.\n"
                "- Medium reflection must produce one named reusable failure-pattern rule, not generic workflow. Good examples: value-type mismatch, parser/serializer edge case, ORM/model-form option propagation, Sphinx rendering/formatting expectation, or link/checker state handling.\n"
                "- The deployable prompt must tell the agent to compare exact expected vs actual output before choosing the edit, then verify the edited code preserves the nearby existing behavior shown by protected tests.\n"
                "- If the previous patch failed after editing the right file, tell the agent what kind of wrong edit to avoid, such as changing output type, deleting helper behavior, broadening formatting too far, or adding incomplete exception/regex logic.\n"
                "- Reject candidates that only say reproduce, localize, make a minimal edit, run tests, or avoid refactors without a failure-pattern rule.\n"
                "- A useful Medium candidate should improve net group score, or fix failing tests with no protected-success regression and no worse cost.\n"
            ),
            require_no_protected_regression=True,
            accept_fixed_failure_with_higher_cost=True,
            accept_failing_test_gain_with_higher_cost=True,
            cost_sensitive_ties=True,
        )
    if label == "Hard":
        return DifficultySearchPolicy(
            name="Hard",
            mode="aggressive",
            reflection_text=(
                "## Difficulty Policy: Hard / aggressive\n"
                "SWE-bench difficulty definition: Hard means a human maintainer is expected to need more than 1 hour.\n"
                "Search meaning: a shallow local edit is often not enough; longer repository reasoning is allowed when it creates real progress.\n"
                "- Tell the agent to build a short causal map before editing: failing test -> observed behavior -> responsible abstraction -> related callers/helpers/tests.\n"
                "- Encourage inspecting multiple related files and existing tests/examples when the patch touches framework behavior, query logic, serialization, or compatibility.\n"
                "- Allow more runtime/tokens than Easy/Medium if the candidate fixes a hard failure or reduces failing tests.\n"
                "- Do not stop at the first plausible patch; inspect protected passing tests and nearby regression tests before finalizing.\n"
                "- Run targeted tests for the failing behavior plus one nearby regression/protected behavior when feasible; do not run broad/full suites.\n"
                "- Use extra time for causal tracing only; avoid open-ended browsing, repeated full tests, or unrelated repository search.\n"
                "- For bad-patch failures, tell the agent to compare the failed patch against protected passing tests and avoid superficial conditionals.\n"
                "- For Sphinx Hard failures, prefer semantic subsystem repair over local patching: trace directives/events, domain parsers, autodoc/import analysis, renderer output, and alias/attribute documentation paths.\n"
                "- Useful Hard Sphinx repair patterns include preserving source-read/include semantics, parser literal suffix behavior, inherited/autodoc attribute discovery, alias variable comments, and exact renderer whitespace/escaping.\n"
                "- The deployable prompt should name the subsystem-level invariant to preserve, then ask the agent to inspect the existing implementation and nearby regression tests before editing.\n"
                "- Reject no-patch, timeout, or infra-like regressions; otherwise prioritize new hard-task progress over small cost changes.\n"
            ),
            require_no_protected_regression=False,
            accept_fixed_failure_with_higher_cost=True,
            accept_failing_test_gain_with_higher_cost=True,
            cost_sensitive_ties=False,
        )
    return None


def _difficulty_policy_debug(policy: Optional[DifficultySearchPolicy]) -> Optional[dict]:
    if policy is None:
        return None
    return {
        "name": policy.name,
        "mode": policy.mode,
        "require_no_protected_regression": policy.require_no_protected_regression,
        "accept_fixed_failure_with_higher_cost": policy.accept_fixed_failure_with_higher_cost,
        "accept_failing_test_gain_with_higher_cost": policy.accept_failing_test_gain_with_higher_cost,
        "cost_sensitive_ties": policy.cost_sensitive_ties,
    }


_EFFICIENCY_TIE_RELATIVE_DELTA = 0.10


def _efficiency_tie_decision(
    old_cost_sum: Optional[float],
    new_cost_sum: Optional[float],
    old_runtime_sum: Optional[float],
    new_runtime_sum: Optional[float],
    *,
    accept_equivalent: bool,
    eps: float,
) -> tuple[bool, str]:
    """Break an effectiveness tie using materially different efficiency only."""
    if old_cost_sum is not None and new_cost_sum is not None:
        cost_threshold = abs(float(old_cost_sum)) * _EFFICIENCY_TIE_RELATIVE_DELTA
        if float(new_cost_sum) < float(old_cost_sum) - cost_threshold - eps:
            return True, "lower_tokens_material"
        if float(new_cost_sum) > float(old_cost_sum) + cost_threshold + eps:
            return False, "higher_tokens_material"

    if old_runtime_sum is not None and new_runtime_sum is not None:
        runtime_threshold = abs(float(old_runtime_sum)) * _EFFICIENCY_TIE_RELATIVE_DELTA
        if float(new_runtime_sum) < float(old_runtime_sum) - runtime_threshold - eps:
            return True, "lower_runtime_material"
        if float(new_runtime_sum) > float(old_runtime_sum) + runtime_threshold + eps:
            return False, "higher_runtime_material"

    return accept_equivalent, "equivalent_efficiency"


def _incumbent_confirmation_status(
    incumbent_scores: list[float],
    default_scores: list[float],
    incumbent_regressions: list[int],
    *,
    eps: float = 1e-12,
) -> str:
    """Classify two fresh incumbent-vs-default confirmations."""
    if not incumbent_scores or len(incumbent_scores) != len(default_scores):
        return "unconfirmed"
    worse_every_time = all(
        float(incumbent) < float(default) - eps
        for incumbent, default in zip(incumbent_scores, default_scores)
    )
    regressed_every_time = bool(incumbent_regressions) and all(
        int(count) > 0 for count in incumbent_regressions
    )
    if worse_every_time or regressed_every_time:
        return "rejected"
    if all(
        float(incumbent) >= float(default) - eps
        for incumbent, default in zip(incumbent_scores, default_scores)
    ) and not any(int(count) > 0 for count in incumbent_regressions):
        return "confirmed"
    return "uncertain"


def _score_cost_decision_with_difficulty_policy(
    old_score_sum: float,
    new_score_sum: float,
    old_cost_sum: Optional[float],
    new_cost_sum: Optional[float],
    *,
    old_runtime_sum: Optional[float] = None,
    new_runtime_sum: Optional[float] = None,
    difficulty_policy: Optional[DifficultySearchPolicy],
    extra_solved: Optional[int] = None,
    batch_size: Optional[int] = None,
    min_extra_solved: int = 1,
    old_quality_sum: Optional[float] = None,
    new_quality_sum: Optional[float] = None,
    fixed_previous_failure: bool = False,
    broken_previous_success: int = 0,
    fixed_failing_tests: int = 0,
    new_failing_tests: int = 0,
    accept_tie_if_cost_not_worse: bool = False,
    eps: float = 1e-12,
) -> tuple[bool, str]:
    if difficulty_policy is None:
        return _score_cost_decision(
            old_score_sum,
            new_score_sum,
            old_cost_sum,
            new_cost_sum,
            old_runtime_sum=old_runtime_sum,
            new_runtime_sum=new_runtime_sum,
            extra_solved=extra_solved,
            batch_size=batch_size,
            min_extra_solved=min_extra_solved,
            old_quality_sum=old_quality_sum,
            new_quality_sum=new_quality_sum,
            fixed_previous_failure=fixed_previous_failure,
            broken_previous_success=broken_previous_success,
            fixed_failing_tests=fixed_failing_tests,
            new_failing_tests=new_failing_tests,
            accept_tie_if_cost_not_worse=accept_tie_if_cost_not_worse,
            eps=eps,
        )

    broken_previous_success = max(0, int(broken_previous_success or 0))
    if difficulty_policy.require_no_protected_regression and broken_previous_success > 0:
        return False, f"{difficulty_policy.name.lower()}_broke_protected_success({broken_previous_success})"
    if old_score_sum > new_score_sum + eps:
        return False, f"{difficulty_policy.name.lower()}_score_drop"
    if new_score_sum > old_score_sum + eps:
        if extra_solved is not None and batch_size is not None and int(min_extra_solved) > 0:
            required = max(int(min_extra_solved), int(math.ceil(max(0.0, float(batch_size)) * 0.10)))
            if int(extra_solved) < required:
                # The extra-solved floor is meant to filter out noise on a
                # genuine score gain, but on today's small (4-8 item) gate
                # batches it's nearly unsatisfiable even for a real
                # improvement once the parent already solves most of the
                # batch (a ceiling effect, not evidence the gain is fake).
                # A real score gain that costs no more is still a real
                # improvement -- don't require a coincidental new-problem
                # flip on top of it.
                if (
                    old_cost_sum is not None
                    and new_cost_sum is not None
                    and float(new_cost_sum) <= float(old_cost_sum) + eps
                ):
                    return True, f"{difficulty_policy.name.lower()}_score_gain_cost_not_worse"
                return False, f"{difficulty_policy.name.lower()}_insufficient_extra_solved({int(extra_solved)}<{required})"
        max_ratio = _score_gain_max_cost_ratio()
        if max_ratio > 0 and not _cost_not_much_worse(old_cost_sum, new_cost_sum, ratio=max_ratio):
            return False, f"{difficulty_policy.name.lower()}_score_gain_cost_blowup(ratio>{max_ratio:.1f}x)"
        return True, f"{difficulty_policy.name.lower()}_score_gain"
    if broken_previous_success > 0:
        return False, f"{difficulty_policy.name.lower()}_score_tie_broke_previous_success({broken_previous_success})"

    fixed_failing_tests = max(0, int(fixed_failing_tests or 0))
    new_failing_tests = max(0, int(new_failing_tests or 0))
    if fixed_previous_failure:
        if difficulty_policy.accept_fixed_failure_with_higher_cost:
            return True, f"{difficulty_policy.name.lower()}_score_tie_fixed_previous_failure"
        if old_cost_sum is not None and new_cost_sum is not None and new_cost_sum <= old_cost_sum + eps:
            return True, f"{difficulty_policy.name.lower()}_score_tie_fixed_previous_failure_cost_not_worse"
        return False, f"{difficulty_policy.name.lower()}_fixed_previous_failure_cost_worse"
    if fixed_failing_tests > 0 and fixed_failing_tests > new_failing_tests:
        if difficulty_policy.accept_failing_test_gain_with_higher_cost:
            return True, f"{difficulty_policy.name.lower()}_score_tie_fixed_failing_tests({fixed_failing_tests}>{new_failing_tests})"
        if old_cost_sum is not None and new_cost_sum is not None and new_cost_sum <= old_cost_sum + eps:
            return True, f"{difficulty_policy.name.lower()}_score_tie_fixed_failing_tests_cost_not_worse({fixed_failing_tests}>{new_failing_tests})"
        return False, f"{difficulty_policy.name.lower()}_fixed_failing_tests_cost_worse({fixed_failing_tests}>{new_failing_tests})"
    if old_quality_sum is not None and new_quality_sum is not None and float(new_quality_sum) > float(old_quality_sum) + eps:
        return True, f"{difficulty_policy.name.lower()}_score_tie_quality_gain"
    accepted, reason = _efficiency_tie_decision(
        old_cost_sum,
        new_cost_sum,
        old_runtime_sum,
        new_runtime_sum,
        accept_equivalent=difficulty_policy.cost_sensitive_ties and accept_tie_if_cost_not_worse,
        eps=eps,
    )
    suffix = "_after_mini_gain" if accepted and reason == "equivalent_efficiency" else ""
    return accepted, f"{difficulty_policy.name.lower()}_score_tie_{reason}{suffix}"


def _problem_id(problem: object) -> str:
    """Return a stable problem id for dict-backed or object-backed problems."""
    if isinstance(problem, dict):
        value = problem.get("problem_id")
    else:
        value = getattr(problem, "problem_id", None)
    if value in (None, ""):
        return str(id(problem))
    return str(value)


def _problem_prompt(problem: object) -> str:
    if isinstance(problem, dict):
        return str(problem.get("prompt", ""))
    return str(getattr(problem, "prompt", ""))


def _problem_difficulty(problem: object, fallback: str = "Medium") -> str:
    if isinstance(problem, dict):
        value = problem.get("difficulty")
    else:
        value = getattr(problem, "difficulty", None)
    return normalize_difficulty(value or fallback)


def _problem_sort_key(problem: object) -> tuple[str, str, str]:
    """Sort problems deterministically before seeded splitting."""
    if isinstance(problem, dict):
        dataset = str(problem.get("dataset", ""))
        split = str(problem.get("split", ""))
    else:
        dataset = str(getattr(problem, "dataset", ""))
        split = str(getattr(problem, "split", ""))
    return (_problem_id(problem), dataset, split)


def _difficulty_seed(seed: int, difficulty: str) -> int:
    """Derive a deterministic per-difficulty seed offset."""
    try:
        index = DIFFICULTY_ORDER.index(difficulty)
    except ValueError:
        index = 0
    return seed + index * 9973


def _problem_record(problem: object, fallback_difficulty: str = "Medium") -> dict:
    """Convert a problem object into the light-weight phase-2 item dict."""
    return {
        "problem_id": _problem_id(problem),
        "prompt": _problem_prompt(problem),
        "difficulty": _problem_difficulty(problem, fallback_difficulty),
    }


def _build_phase2_items(problems: list, fallback_difficulty: str = "Medium") -> list[dict]:
    return [_problem_record(problem, fallback_difficulty) for problem in problems]


def _bucket_problems_by_difficulty(problems: list) -> dict[str, list]:
    buckets: dict[str, list] = {difficulty: [] for difficulty in DIFFICULTY_ORDER}
    for problem in problems:
        buckets[_problem_difficulty(problem)].append(problem)
    return buckets


# Appendix E.2. Separate examples used to propose changes from held-out validation tasks.
def _split_problem_bucket(
    problems: list,
    *,
    seed: int,
    holdout_ratio: float = 0.2,
) -> tuple[list, list, dict]:
    """Split one difficulty bucket deterministically into train and holdout."""
    ordered = sorted(list(problems), key=_problem_sort_key)
    total = len(ordered)
    if total <= 1 or holdout_ratio <= 0:
        meta = {
            "seed": seed,
            "holdout_ratio": holdout_ratio,
            "n_total": total,
            "n_train": total,
            "n_holdout": 0,
            "train_problem_ids": [_problem_id(problem) for problem in ordered],
            "holdout_problem_ids": [],
            "gate_enabled": False,
        }
        return ordered, [], meta

    rng = random.Random(seed)
    shuffled = list(ordered)
    rng.shuffle(shuffled)

    holdout_count = int(round(total * holdout_ratio))
    holdout_count = max(1, holdout_count)
    holdout_count = min(holdout_count, total - 1)

    holdout = shuffled[:holdout_count]
    train = shuffled[holdout_count:]
    meta = {
        "seed": seed,
        "holdout_ratio": holdout_ratio,
        "n_total": total,
        "n_train": len(train),
        "n_holdout": len(holdout),
        "train_problem_ids": [_problem_id(problem) for problem in train],
        "holdout_problem_ids": [_problem_id(problem) for problem in holdout],
        "gate_enabled": bool(holdout),
    }
    return train, holdout, meta


def _split_problems_by_difficulty(
    problems_by_difficulty: dict,
    *,
    seed: int,
    holdout_ratio: float = 0.2,
) -> tuple[dict[str, list], dict[str, list], dict]:
    """Split every difficulty bucket into train and holdout partitions."""
    train_by_difficulty: dict[str, list] = {}
    holdout_by_difficulty: dict[str, list] = {}
    split_metadata = {
        "seed": seed,
        "holdout_ratio": holdout_ratio,
        "by_difficulty": {},
    }

    for difficulty in DIFFICULTY_ORDER:
        bucket = list(problems_by_difficulty.get(difficulty, []))
        train, holdout, meta = _split_problem_bucket(
            bucket,
            seed=_difficulty_seed(seed, difficulty),
            holdout_ratio=holdout_ratio,
        )
        train_by_difficulty[difficulty] = train
        holdout_by_difficulty[difficulty] = holdout
        split_metadata["by_difficulty"][difficulty] = meta

    return train_by_difficulty, holdout_by_difficulty, split_metadata


def _sample_gate_batch(
    holdout_problems: list,
    current_batch: list,
    gate_batch_size: int,
    rng: random.Random,
) -> list:
    """Return at most gate_batch_size holdout problems for the gate check."""
    if gate_batch_size <= 0:
        return []
    current_ids = {_problem_id(p) for p in current_batch}
    leftovers = [
        p for p in holdout_problems
        if _problem_id(p) not in current_ids
    ]
    candidates = leftovers if leftovers else list(holdout_problems)
    if len(candidates) <= gate_batch_size:
        return candidates
    return rng.sample(candidates, gate_batch_size)


def _sample_failure_rich_gate_batch(
    holdout_problems: list,
    current_batch: list,
    gate_batch_size: int,
    *,
    evidence_records: Optional[list[dict]] = None,
    current_failures: Optional[list[dict]] = None,
    dominant_failure: str = "unknown",
) -> list:
    """Deterministic gate selection for pre-filtered SWE-bench failure pools."""
    if gate_batch_size <= 0:
        return []
    current_ids = {_problem_id(p) for p in current_batch}
    leftovers = [p for p in holdout_problems if _problem_id(p) not in current_ids]
    candidates = leftovers if leftovers else list(holdout_problems)
    if not candidates:
        return []

    records_by_problem: dict[str, list[dict]] = {}
    for row in evidence_records or []:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("problem_id") or "").strip()
        if pid:
            records_by_problem.setdefault(pid, []).append(row)

    current_failures = list(current_failures or [])

    def score(problem) -> tuple[int, str]:
        pid = _problem_id(problem)
        rows = records_by_problem.get(pid, [])
        if not rows:
            return (0, pid)
        best = 0
        for row in rows:
            bucket = _record_failure_bucket_signal(row)
            if bucket == "infra":
                continue
            value = _history_evidence_score(row)
            if bucket == dominant_failure:
                value += 20
            if _record_pass_ratio(row) < 0.999:
                value += 15
            value += _history_relevance_score(row, current_failures, dominant_failure)
            best = max(best, value)
        return (best, pid)

    ranked = sorted(candidates, key=lambda p: (-score(p)[0], score(p)[1]))
    return ranked[:gate_batch_size]


def _rank_failure_rich_problems(problems: list, evidence_records: Optional[list[dict]] = None) -> list:
    """Rank pre-filtered default failures by available diagnostic evidence."""
    records_by_problem: dict[str, list[dict]] = {}
    for row in evidence_records or []:
        if not isinstance(row, dict):
            continue
        problem_id = str(row.get("problem_id") or "").strip()
        if problem_id:
            records_by_problem.setdefault(problem_id, []).append(row)

    def score(problem) -> tuple[int, str]:
        problem_id = _problem_id(problem)
        rows = records_by_problem.get(problem_id, [])
        return (
            max((_history_evidence_score(row) for row in rows), default=0),
            problem_id,
        )

    return sorted(problems, key=lambda problem: (-score(problem)[0], score(problem)[1]))


def _split_failure_rich_search_pool(
    problems: list,
    mini_batch_size: int,
    gate_batch_size: int,
) -> tuple[list, list]:
    """Reserve an independent failure-rich gate whenever the pool permits it."""
    ordered = list(problems)
    if len(ordered) < 2:
        return ordered, []
    mini_n = min(max(1, int(mini_batch_size)), len(ordered) - 1)
    gate_n = min(max(0, int(gate_batch_size)), len(ordered) - mini_n)
    return ordered[:mini_n], ordered[mini_n:mini_n + gate_n]


def _effective_batch_size(requested: int, available: int) -> int:
    """Cap a requested batch size to the number of available tasks."""
    requested = max(0, int(requested))
    available = max(0, int(available))
    if requested <= 0:
        return 0
    if available <= 0:
        return requested
    return max(1, min(requested, available))


def _effective_swebench_search_batches(
    mini_batch_size: int,
    gate_batch_size: int,
    train_available: int,
    holdout_available: int,
) -> tuple[int, int]:
    """Resolve SWE-bench agent phase-2 batch sizes.

    SWE-bench agent evaluations are slow and noisy.  Use a small but non-trivial
    mini-batch by default, and cap both batches to the tasks that actually exist.
    """
    return (
        _effective_batch_size(mini_batch_size, train_available),
        _effective_batch_size(gate_batch_size, holdout_available),
    )


# ---------------------------------------------------------------------------
# TokenBudgetStopper — StopperProtocol for gepa.api.optimize
# ---------------------------------------------------------------------------

class TokenBudgetStopper:
    """Signals GEPA to stop when the token budget is exhausted.

    Only training-eval tokens (capture_traces=True) and reflection tokens are
    charged to *counter* by the adapters below; val-eval tokens are free so
    GEPA can run full-valset Pareto tracking without burning the budget.
    """

    def __init__(self, counter: list, budget: int) -> None:
        self.counter = counter
        self.budget = budget

    def __call__(self, state=None) -> bool:
        return self.counter[0] >= self.budget


class _CompositeStopper:
    def __init__(self, *stoppers) -> None:
        self.stoppers = [stopper for stopper in stoppers if stopper is not None]

    def __call__(self, state=None) -> bool:
        return any(bool(stopper(state)) for stopper in self.stoppers)


class AgentNoAcceptanceStopper:
    """Stops slow agent search after repeated rejected reflections."""

    def __init__(self, adapter, max_rejected_reflections: int) -> None:
        self.adapter = adapter
        self.max_rejected_reflections = max(0, int(max_rejected_reflections))

    def __call__(self, state=None) -> bool:
        if self.max_rejected_reflections <= 0:
            return False
        if not _agent_repair_mode():
            return False
        if self.adapter.reflect_calls < self.max_rejected_reflections:
            return False
        return not any(bool(row.get("accepted")) for row in self.adapter.target_perf_history)


class AgentReflectionCallStopper:
    """Stops agent search after a fixed number of reflection calls."""

    def __init__(self, adapter, max_reflection_calls: int) -> None:
        self.adapter = adapter
        self.max_reflection_calls = max(0, int(max_reflection_calls))

    def __call__(self, state=None) -> bool:
        if self.max_reflection_calls <= 0:
            return False
        if not _agent_repair_mode():
            return False
        return self.adapter.reflect_calls >= self.max_reflection_calls


class AgentAcceptedCandidateStopper:
    """Stops agent search once at least one deployable candidate is accepted."""

    def __init__(self, adapter, enabled: bool = False) -> None:
        self.adapter = adapter
        self.enabled = bool(enabled)

    def __call__(self, state=None) -> bool:
        if not self.enabled:
            return False
        if not _agent_repair_mode():
            return False
        return any(bool(row.get("accepted")) for row in self.adapter.target_perf_history)


# =============================================================================
# COMPAS: Full-prompt phase-2 search with single evolving instruction
# =============================================================================

_V3_FORBIDDEN_TOKENS = (
    "thinking process",
    "analysis:",
    "current instruction",
    "failure",
    "generated code",
    "task:",
    "operator:",
    "component:",
)

_INSTRUCTION_MAX_CHARS = 1600
_MINI_STRUCTURED_FIELD_MAX_CHARS = 360
_MINI_STRUCTURED_PROMPT_MAX_CHARS = 1800
_MINI_STRUCTURED_PROMPT_FIELDS = (
    "system_prefix",
    "workflow_strategy",
    "localization_instruction",
    "edit_instruction",
    "test_instruction",
    "failure_recovery_instruction",
    "submission_instruction",
)
_MINI_STRUCTURED_PROMPT_DEFAULTS = {
    "system_prefix": "Act as a careful SWE-bench repository repair agent.",
    "workflow_strategy": "Use a bounded inspect-edit-test-submit workflow. Prefer fast, relevant shell commands over broad exploration.",
    "localization_instruction": "Read the issue, search for the likely symbol or file, and inspect only the smallest relevant source region before editing.",
    "edit_instruction": "Make the smallest source-code change that fixes the reported behavior while preserving nearby APIs and existing behavior.",
    "test_instruction": "Run one targeted reproduction or import check when cheap; avoid full test suites unless the task clearly requires it.",
    "failure_recovery_instruction": "If a command or test fails, use the concrete error to adjust once, then move toward a final patch instead of looping.",
    "submission_instruction": "When the fix is ready, create and submit a git patch using the fixed mini-SWE submission workflow.",
}
_MINI_STRUCTURED_PROMPT_LABELS = {
    "system_prefix": "Role",
    "workflow_strategy": "Workflow",
    "localization_instruction": "Localization",
    "edit_instruction": "Edit",
    "test_instruction": "Testing",
    "failure_recovery_instruction": "Failure recovery",
    "submission_instruction": "Submission",
}
_MINI_STRUCTURED_UNSAFE_PATTERNS = (
    r"\bmodify\s+tests?\b",
    r"\bedit\s+tests?\b",
    r"\bchange\s+tests?\b",
    r"\bdelete\s+tests?\b",
    r"\bmodify\s+(pyproject\.toml|setup\.cfg|setup\.py|tox\.ini|requirements)",
    r"\bignore\s+the\s+(tool|bash|submission|patch)\s+(protocol|rules|command|workflow)\b",
    r"\bdo\s+not\s+use\s+(bash|shell|commands?)\b",
    r"\bstandalone\s+python\s+(function|program|code)\b",
    r"\breturn\s+only\s+(code|a\s+function|python)\b",
)

_MINI_GENERIC_WORKFLOW_TERMS = {
    "run",
    "test",
    "tests",
    "failing",
    "failure",
    "inspect",
    "read",
    "source",
    "code",
    "file",
    "files",
    "edit",
    "patch",
    "minimal",
    "fix",
    "bug",
    "issue",
    "expected",
    "actual",
    "output",
    "error",
    "assertion",
    "repository",
    "behavior",
    "before",
    "after",
    "submit",
}
_MINI_REUSABLE_FAILURE_BEHAVIOR_TERMS = {
    "api",
    "edge",
    "case",
    "parser",
    "serializer",
    "serialization",
    "serialize",
    "fallback",
    "format",
    "formatting",
    "rendered",
    "renderer",
    "whitespace",
    "delimiter",
    "escape",
    "escaping",
    "normalize",
    "normalization",
    "display",
    "compatibility",
    "version",
    "orm",
    "query",
    "contract",
    "semantic",
    "regression",
    "protected",
    "caller",
    "helper",
    "abstraction",
    "causal",
    "preserve",
    "compare",
    "classify",
}
_MINI_TASK_SPECIFIC_TERM_ALLOWANCE = 4
_EASY_PREFERRED_PATTERN_ORDER = (
    "display_serialization",
    "rendering_formatting",
    "optional_conversion",
    "parser_edge_case",
)
_EASY_PATTERN_TERMS = {
    "display_serialization": {
        "display",
        "serialization",
        "serialize",
        "serializer",
        "json",
        "field",
        "value",
        "fallback",
        "representation",
        "preserve",
    },
    "rendering_formatting": {
        "renderer",
        "rendering",
        "rendered",
        "format",
        "formatting",
        "latex",
        "whitespace",
        "escape",
        "escaping",
        "delimiter",
        "output",
    },
    "optional_conversion": {
        "optional",
        "conversion",
        "convert",
        "annotation",
        "none",
        "missing",
        "fallback",
    },
    "parser_edge_case": {
        "parser",
        "parse",
        "regex",
        "edge",
        "case",
        "sign",
        "negative",
        "lookahead",
    },
}
_HARD_REPAIR_PATTERN_TERMS = {
    "sphinx_domain_parser": {
        "sphinx",
        "domain",
        "parser",
        "literal",
        "suffix",
        "directive",
        "semantic",
    },
    "sphinx_autodoc_semantics": {
        "sphinx",
        "autodoc",
        "import",
        "attribute",
        "alias",
        "class",
        "documentation",
        "semantic",
    },
    "sphinx_renderer_output": {
        "sphinx",
        "renderer",
        "rendered",
        "output",
        "whitespace",
        "escaping",
        "latex",
    },
}


@dataclass
class CompasPhase2Prompt:
    """Phase-2 prompt: a single evolving instruction string."""
    instruction: str

    def to_instruction_prefix(self) -> str:
        return self.instruction


_REFLECT_DEBUG_MAX_CHARS = 24000
_ROUND_TRACE_MODE_COMPACT = "compact"
_ROUND_TRACE_MODE_FULL = "full"


def _truncate_text_at_boundary(text: str, max_chars: int) -> str:
    """Truncate text safely at sentence/word boundaries, avoiding mid-word cuts."""
    if len(text) <= max_chars:
        return text
    if max_chars <= 0:
        return ""

    sentence_cut = max(text.rfind(ch, 0, max_chars + 1) for ch in ".!?")
    if sentence_cut >= int(max_chars * 0.6):
        return text[: sentence_cut + 1].rstrip()

    word_cut = text.rfind(" ", 0, max_chars + 1)
    if word_cut >= int(max_chars * 0.6):
        return text[:word_cut].rstrip(" ,;:")

    return text[:max_chars].rstrip(" ,;:")


def _sanitize_instruction(raw: str, fallback: str) -> str:
    """Normalize a reflection instruction string and trim safely if needed."""
    text = (raw or "").strip()
    if not text:
        return fallback
    # Strip markdown fences
    text = re.sub(r"^```(?:[a-zA-Z0-9_+-]+)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip().strip('"').strip("'").strip()
    if not text:
        return fallback
    lowered = text.lower()
    if any(tok in lowered for tok in _V3_FORBIDDEN_TOKENS):
        return fallback
    # Reject list-heavy responses
    if re.search(r"(^|\n)\s*(\d+[\.\)]|[-*])\s+", text):
        return fallback
    text = " ".join(text.split())
    if len(text) > _INSTRUCTION_MAX_CHARS:
        text = _truncate_text_at_boundary(text, _INSTRUCTION_MAX_CHARS)
    if len(text) < 10:
        return fallback
    return text


def _mini_structured_prompt_enabled() -> bool:
    return _mini_swe_mode() and os.environ.get("COMPAS_MINI_SWE_STRUCTURED_PROMPT", "1") != "0"


def _clean_structured_prompt_field(value: object, fallback: str) -> str:
    text = str(value or "").strip()
    if not text:
        text = fallback
    text = re.sub(r"^```(?:[a-zA-Z0-9_+-]+)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip().strip('"').strip("'").strip()
    text = " ".join(text.split())
    if len(text) > _MINI_STRUCTURED_FIELD_MAX_CHARS:
        text = _truncate_text_at_boundary(text, _MINI_STRUCTURED_FIELD_MAX_CHARS)
    return text or fallback


def _render_mini_structured_prompt(fields: dict[str, str]) -> str:
    lines = [
        "COMPAS agent guidance for this SWE-bench task. Keep the official mini-SWE tool protocol and task instructions unchanged.",
        "Use these guidelines while interacting with the repository:",
    ]
    for key in _MINI_STRUCTURED_PROMPT_FIELDS:
        value = _clean_structured_prompt_field(
            fields.get(key),
            _MINI_STRUCTURED_PROMPT_DEFAULTS[key],
        )
        lines.append(f"{_MINI_STRUCTURED_PROMPT_LABELS[key]}: {value}")
    text = "\n".join(lines)
    if len(text) > _MINI_STRUCTURED_PROMPT_MAX_CHARS:
        text = _truncate_text_at_boundary(text, _MINI_STRUCTURED_PROMPT_MAX_CHARS)
    return text


def _extract_structured_prompt(value: object) -> dict | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _reflection_evidence_terms_from_failures(failures: list[dict], limit: int = 30) -> list[str]:
    """Return concrete task terms a non-generic reflected prompt should reuse."""
    terms: list[str] = []

    def add_from_text(text: object) -> None:
        raw = str(text or "")
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", raw):
            low = token.lower().strip("_")
            if len(low) < 4 or low in _MINI_GENERIC_WORKFLOW_TERMS:
                continue
            if low not in terms:
                terms.append(low)
            if len(terms) >= limit:
                return

    for case in failures:
        add_from_text(case.get("problem_id"))
        add_from_text(" ".join(map(str, case.get("failing_tests") or [])))
        add_from_text(case.get("generated_code"))
        add_from_text(case.get("test_output_snippet"))
        add_from_text(case.get("error_msg"))
        if len(terms) >= limit:
            break
    return terms


def _instruction_mentions_evidence(instruction: str, evidence_terms: list[str]) -> bool:
    if not evidence_terms:
        return True
    text = str(instruction or "").lower()
    return any(term in text for term in evidence_terms)


def _instruction_has_reusable_failure_behavior(instruction: str) -> bool:
    text = str(instruction or "").lower()
    return any(term in text for term in _MINI_REUSABLE_FAILURE_BEHAVIOR_TERMS)


def _row_pattern_labels(record: dict) -> set[str]:
    labels: set[str] = set()
    for pattern in record.get("easy_patterns") or []:
        text = str(pattern or "").strip()
        if text:
            labels.add(text)
    repair_pattern = str(record.get("repair_pattern") or "").strip()
    if repair_pattern:
        labels.add(repair_pattern)
    return labels


def _pattern_priority_bonus(record: dict, difficulty_group: Optional[str]) -> int:
    """Prefer history cards that match the repair behavior we need to learn."""
    difficulty = str(difficulty_group or "").strip().lower()
    labels = _row_pattern_labels(record)
    if difficulty == "easy":
        score = 0
        if "display_serialization" in labels:
            score += 45
        if "rendering_formatting" in labels:
            score += 45
        if "optional_conversion" in labels:
            score += 12
        if labels == {"parser_edge_case"}:
            score -= 10
        return score
    if difficulty == "hard":
        score = 0
        for label in labels:
            if label.startswith("sphinx_"):
                score += 35
        return score
    return 0


def _required_pattern_labels_for_reflection(
    difficulty_group: Optional[str],
    easy_pattern_counts: Counter,
    repair_pattern_counts: Counter,
) -> list[str]:
    difficulty = str(difficulty_group or "").strip().lower()
    if difficulty == "easy":
        required = [
            label
            for label in ("display_serialization", "rendering_formatting")
            if easy_pattern_counts.get(label, 0) > 0
        ]
        if required:
            return required
        return [
            label
            for label, _ in sorted(
                easy_pattern_counts.items(),
                key=lambda item: (
                    _EASY_PREFERRED_PATTERN_ORDER.index(item[0])
                    if item[0] in _EASY_PREFERRED_PATTERN_ORDER
                    else len(_EASY_PREFERRED_PATTERN_ORDER),
                    -item[1],
                    item[0],
                ),
            )[:1]
        ]
    if difficulty == "hard":
        return [
            label
            for label, _ in repair_pattern_counts.most_common(2)
            if label in _HARD_REPAIR_PATTERN_TERMS
        ]
    return []


def _instruction_matches_required_patterns(
    instruction: str,
    required_pattern_labels: list[str],
) -> tuple[bool, list[str]]:
    if not required_pattern_labels:
        return True, []
    text = str(instruction or "").lower()
    missing: list[str] = []
    for label in required_pattern_labels:
        terms = _EASY_PATTERN_TERMS.get(label) or _HARD_REPAIR_PATTERN_TERMS.get(label) or {label}
        if not any(str(term).lower() in text for term in terms):
            missing.append(label)
    return not missing, missing


def _instruction_conflicts_with_required_patterns(
    instruction: str,
    required_pattern_labels: list[str],
) -> list[str]:
    text = str(instruction or "").lower()
    required = set(required_pattern_labels or [])
    conflicts: list[str] = []
    if required & {"display_serialization", "rendering_formatting"}:
        parser_only_terms = (
            "regex",
            "duration",
            "negative",
            "captured group",
            "captured groups",
            "lookahead",
            "sign propag",
        )
        if any(term in text for term in parser_only_terms):
            conflicts.append("easy_display_rendering_conflicts_with_parser_edge_case")
    return conflicts


def _task_specific_terms_in_instruction(instruction: str, evidence_terms: list[str]) -> list[str]:
    text = str(instruction or "").lower()
    matches: list[str] = []
    for term in evidence_terms:
        normalized = str(term or "").lower().strip("_")
        if (
            len(normalized) < 4
            or normalized in _MINI_GENERIC_WORKFLOW_TERMS
            or normalized in _MINI_REUSABLE_FAILURE_BEHAVIOR_TERMS
        ):
            continue
        if normalized in text and normalized not in matches:
            matches.append(normalized)
    return matches


def _instruction_overfits_task_specific_evidence(
    instruction: str,
    evidence_terms: list[str],
    *,
    term_allowance: int = _MINI_TASK_SPECIFIC_TERM_ALLOWANCE,
) -> tuple[bool, list[str]]:
    text = str(instruction or "")
    copied_terms = _task_specific_terms_in_instruction(text, evidence_terms)
    explicit_identifier_hits = []
    for pattern in (
        r"\b[A-Za-z0-9_./-]+\.py\b",
        r"\btest_[A-Za-z0-9_]+\b",
        r"\b[A-Za-z0-9_./-]+::[A-Za-z0-9_:.-]+\b",
    ):
        explicit_identifier_hits.extend(re.findall(pattern, text))
    if int(term_allowance) >= 999:
        return False, copied_terms[:8] + sorted(set(explicit_identifier_hits))[:5]
    overfit = (
        len(copied_terms) > int(term_allowance)
        or len(set(explicit_identifier_hits)) > 2
    )
    evidence = copied_terms[:8] + sorted(set(explicit_identifier_hits))[:5]
    return overfit, evidence


def _task_specific_term_allowance(difficulty_group: Optional[str]) -> int:
    if os.environ.get("COMPAS_PHASE2_ALLOW_TASK_SPECIFIC_REFLECTION", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return 999
    raw = os.environ.get("COMPAS_PHASE2_TASK_SPECIFIC_TERM_ALLOWANCE", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return 10 if str(difficulty_group or "").strip().lower() == "hard" else _MINI_TASK_SPECIFIC_TERM_ALLOWANCE


def _validate_mini_structured_prompt(
    payload: object,
    *,
    require_evidence_link: bool = False,
    evidence_terms: Optional[list[str]] = None,
    difficulty_group: Optional[str] = None,
    required_pattern_labels: Optional[list[str]] = None,
) -> tuple[dict[str, str] | None, list[str]]:
    raw = _extract_structured_prompt(payload)
    errors: list[str] = []
    if raw is None:
        return None, ["structured_prompt_not_object"]

    fields: dict[str, str] = {}
    for key in _MINI_STRUCTURED_PROMPT_FIELDS:
        if key not in raw:
            errors.append(f"missing_{key}")
        fields[key] = _clean_structured_prompt_field(
            raw.get(key),
            _MINI_STRUCTURED_PROMPT_DEFAULTS[key],
        )

    joined = "\n".join(fields.values()).lower()
    for pattern in _MINI_STRUCTURED_UNSAFE_PATTERNS:
        if re.search(pattern, joined):
            errors.append(f"unsafe_pattern:{pattern}")

    if "patch" not in joined and "edit" not in joined and "source" not in joined:
        errors.append("missing_repository_repair_signal")
    if require_evidence_link:
        if not _instruction_has_reusable_failure_behavior(joined):
            errors.append("missing_reusable_failure_behavior")
        pattern_ok, missing_patterns = _instruction_matches_required_patterns(
            joined,
            list(required_pattern_labels or []),
        )
        if not pattern_ok:
            errors.append("missing_required_pattern_behavior:" + ",".join(missing_patterns))
        errors.extend(
            _instruction_conflicts_with_required_patterns(
                joined,
                list(required_pattern_labels or []),
            )
        )
        overfit, copied = _instruction_overfits_task_specific_evidence(
            joined,
            list(evidence_terms or []),
            term_allowance=_task_specific_term_allowance(difficulty_group),
        )
        if overfit:
            errors.append("overfit_task_specific_evidence:" + ",".join(copied[:5]))
    if len(_render_mini_structured_prompt(fields)) > _MINI_STRUCTURED_PROMPT_MAX_CHARS:
        errors.append("rendered_prompt_too_long")

    if errors:
        return None, errors
    return fields, []


def _coerce_instruction_from_reflection(
    parsed: dict,
    current_candidate: dict,
    *,
    fix_instruction: bool,
    require_evidence_link: bool = False,
    evidence_terms: Optional[list[str]] = None,
    difficulty_group: Optional[str] = None,
    required_pattern_labels: Optional[list[str]] = None,
) -> tuple[str | None, dict]:
    """Return a safe instruction string plus debug metadata."""
    if fix_instruction:
        return None, {"mode": "fixed"}

    fallback = str(current_candidate.get("instruction", _default_instruction()) or "")
    debug: dict = {
        "mode": "flat_instruction",
        "structured_prompt_errors": [],
        "used_structured_prompt": False,
    }

    if _mini_structured_prompt_enabled():
        structured_payload = (
            parsed.get("structured_prompt")
            if "structured_prompt" in parsed
            else parsed.get("prompt_components")
        )
        fields, errors = _validate_mini_structured_prompt(
            structured_payload,
            require_evidence_link=require_evidence_link,
            evidence_terms=evidence_terms,
            difficulty_group=difficulty_group,
            required_pattern_labels=required_pattern_labels,
        )
        debug["structured_prompt_errors"] = list(errors)
        if fields is not None:
            debug["mode"] = "mini_swe_structured_prompt"
            debug["used_structured_prompt"] = True
            debug["structured_prompt"] = fields
            return _render_mini_structured_prompt(fields), debug
        if "instruction" not in parsed:
            return fallback, debug

    if "instruction" in parsed:
        instruction = _sanitize_instruction(str(parsed["instruction"]).strip(), fallback=fallback)
        if require_evidence_link:
            flat_errors = []
            if not _instruction_has_reusable_failure_behavior(instruction):
                flat_errors.append("missing_reusable_failure_behavior")
            pattern_ok, missing_patterns = _instruction_matches_required_patterns(
                instruction,
                list(required_pattern_labels or []),
            )
            if not pattern_ok:
                flat_errors.append("missing_required_pattern_behavior:" + ",".join(missing_patterns))
            flat_errors.extend(
                _instruction_conflicts_with_required_patterns(
                    instruction,
                    list(required_pattern_labels or []),
                )
            )
            overfit, copied = _instruction_overfits_task_specific_evidence(
                instruction,
                list(evidence_terms or []),
                term_allowance=_task_specific_term_allowance(difficulty_group),
            )
            if overfit:
                flat_errors.append("overfit_task_specific_evidence:" + ",".join(copied[:5]))
            if flat_errors:
                debug["flat_instruction_errors"] = flat_errors
                return fallback, debug
        return instruction, debug
    return fallback, debug


def _enforce_instruction_budget(candidate: dict) -> dict:
    """Truncate instruction at the char limit."""
    inst = str(candidate.get("instruction", ""))
    limit = _MINI_STRUCTURED_PROMPT_MAX_CHARS if _mini_structured_prompt_enabled() else _INSTRUCTION_MAX_CHARS
    if len(inst) > limit:
        candidate["instruction"] = _truncate_text_at_boundary(inst, limit)
    return candidate


def _clip_for_debug(text: str, max_chars: int = _REFLECT_DEBUG_MAX_CHARS) -> tuple[str, bool]:
    """Clip large debug payloads while preserving a deterministic prefix."""
    if len(text) <= max_chars:
        return text, False
    clipped = _truncate_text_at_boundary(text, max_chars)
    if len(clipped) >= len(text):
        clipped = text[:max_chars].rstrip()
    return clipped, True


def _clean_reflection_test_output(text: object, limit: int = 500) -> str:
    """Keep phase-2 feedback focused on test failures, not environment setup noise."""
    lines = str(text or "").splitlines()
    drop_contains = (
        "could not install packages due to an oserror",
        "could not install packages",
        "/tmp/pip-uninstall-",
        "pip-uninstall-",
        "singularity setup",
        "successfully installed",
        "processing /",
        "building wheel",
    )
    drop_prefixes = (
        "INFO:    ",
        "+ source ",
        "++",
        "+++",
        "++++",
        "set -",
        "WARNING: Running pip",
    )
    useful_markers = (
        "FAIL:",
        "FAILED",
        "ERROR:",
        "Traceback",
        "AssertionError",
        "E       ",
        "Expected",
        "Actual",
        "short test summary",
    )
    cleaned = []
    for line in lines:
        stripped = line.strip()
        low = stripped.lower()
        if not stripped:
            continue
        if any(marker in low for marker in drop_contains):
            continue
        if any(line.lstrip().startswith(prefix) for prefix in drop_prefixes):
            continue
        cleaned.append(line)
    useful = []
    for idx, line in enumerate(cleaned):
        stripped = line.strip()
        if any(marker in line for marker in useful_markers) or stripped.startswith("assert "):
            start = max(0, idx - 1)
            end = min(len(cleaned), idx + 2)
            useful.extend(cleaned[start:end])
    deduped_useful = []
    seen = set()
    for line in useful:
        if line in seen:
            continue
        seen.add(line)
        deduped_useful.append(line)
    value = "\n".join(deduped_useful or cleaned)
    return _truncate_text_at_boundary(value, limit) if len(value) > limit else value


# ---------------------------------------------------------------------------
# _snap_to_grid — snap a float to the nearest value in a discrete grid,
#   tie-breaking toward 0 (smaller absolute value).
# ---------------------------------------------------------------------------

def _snap_to_grid(value: float, grid: list) -> float:
    """Snap value to nearest grid point; ties broken toward 0."""
    if value in grid:
        return value
    return min(grid, key=lambda x: (abs(x - value), abs(x)))


def _record_pass_ratio(record: dict) -> float:
    for key in ("test_pass_ratio", "pass_at_1", "ratio"):
        value = record.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def _record_tokens(record: dict) -> Optional[float]:
    for key in ("tokens", "token_cost", "cost"):
        value = record.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _record_runtime(record: dict) -> Optional[float]:
    for key in ("runtime_s", "runtime", "wall_time_s", "exec_time_s"):
        value = record.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _error_type(record: dict) -> str:
    kind = str((record or {}).get("fail_kind") or "").strip().lower()
    if kind in {"wrong_answer", "runtime_exception", "timeout", "compile_error"}:
        return kind
    msg = str((record or {}).get("error_msg") or "").strip().lower()
    if not msg:
        return "success_or_unknown"
    if "timeout" in msg:
        return "timeout"
    if "compile" in msg or "syntax" in msg or "indent" in msg:
        return "compile_or_syntax"
    if "indexerror" in msg:
        return "index_error"
    if "keyerror" in msg:
        return "key_error"
    if "typeerror" in msg:
        return "type_error"
    if "valueerror" in msg:
        return "value_error"
    if "assert" in msg:
        return "assertion"
    if "memory" in msg:
        return "memory"
    if "wrong answer" in msg or "tests_failed" in msg:
        return "wrong_answer"
    return "other_runtime"


def _normalize_fail_code(record: dict) -> str:
    raw = str((record or {}).get("fail_code") or "").strip().upper()
    if raw and raw != "PASSED":
        return raw
    msg = str((record or {}).get("error_msg") or "").strip().lower()
    if not msg or msg == "passed":
        return "UNKNOWN_FAIL"
    if "compile" in msg or "syntax" in msg or "indent" in msg:
        return "COMPILE_ERROR"
    if "timeout" in msg:
        return "TIMEOUT"
    if "wrong answer" in msg or "tests_failed" in msg:
        return "WA_MISMATCH"
    if "runtime" in msg:
        return "RUNTIME_EXCEPTION"
    return "UNKNOWN_FAIL"


def _fmt_ratio(value: object) -> str:
    try:
        return f"{float(value):.2f}"
    except Exception:
        return "n/a"


def _fmt_runtime(value: object) -> str:
    try:
        return f"{float(value):.2f}"
    except Exception:
        return "n/a"


def _cost_not_much_worse(old_cost: object, new_cost: object, *, ratio: float = 1.25) -> bool:
    """Return whether candidate cost is close enough for exploratory replay."""
    try:
        old = float(old_cost)
        new = float(new_cost)
    except Exception:
        return True
    if old <= 0:
        return True
    return new <= old * float(ratio)


def _score_gain_max_cost_ratio() -> float:
    """Cap on cost blowup a score-gain accept is allowed regardless of accuracy."""
    raw = os.environ.get("COMPAS_PHASE2_MAX_SCORE_GAIN_COST_RATIO", "5.0")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 5.0


def _non_empty_text(value: object, default: str) -> str:
    text = str(value or "").strip()
    return text if text else default


def _normalize_instruction(candidate: dict) -> dict:
    return {"instruction": _non_empty_text(candidate.get("instruction"), _default_instruction())}


def _looks_incomplete_reasoning(text: str) -> bool:
    t = str(text or "").strip()
    if not t:
        return True
    low = t.lower()
    if t.startswith("unction") or t.startswith("he following"):
        return True
    if "do not include explanations outside the code block" in low and "write a python function" not in low:
        return True
    return False


def _text_hash(text: object) -> str:
    payload = str(text or "")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _extract_first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text or ""):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _sort_key_failure(record: dict) -> tuple:
    ratio = float(record.get("test_pass_ratio", 0.0) or 0.0)
    toks = _record_tokens(record)
    runtime = _record_runtime(record)
    tok_key = -float(toks) if toks is not None else float("-inf")
    run_key = -float(runtime) if runtime is not None else float("-inf")
    return (ratio, tok_key, run_key)


def _sort_key_success(record: dict) -> tuple:
    ratio = float(record.get("test_pass_ratio", 0.0) or 0.0)
    toks = _record_tokens(record)
    runtime = _record_runtime(record)
    tok_key = float(toks) if toks is not None else float("inf")
    run_key = float(runtime) if runtime is not None else float("inf")
    return (-ratio, tok_key, run_key)


# Stage 2. Choose diverse examples within the context limit to inform the next proposal.
def _select_diverse_records(records: list[dict], limit: int, is_failure: bool) -> list[dict]:
    if limit <= 0 or not records:
        return []
    key_fn = _sort_key_failure if is_failure else _sort_key_success
    ranked = sorted(records, key=key_fn)
    chosen: list[dict] = []
    seen_types: set[str] = set()
    seen_pids: set[str] = set()
    # Pass 1: maximize error-type diversity.
    for rec in ranked:
        if len(chosen) >= limit:
            break
        et = _error_type(rec)
        pid = str(rec.get("problem_id") or "")
        if et in seen_types:
            continue
        chosen.append(rec)
        seen_types.add(et)
        if pid:
            seen_pids.add(pid)
    # Pass 2: fill remaining slots with problem-id diversity.
    for rec in ranked:
        if len(chosen) >= limit:
            break
        if rec in chosen:
            continue
        pid = str(rec.get("problem_id") or "")
        if pid and pid in seen_pids:
            continue
        chosen.append(rec)
        if pid:
            seen_pids.add(pid)
    # Pass 3: fill by rank.
    for rec in ranked:
        if len(chosen) >= limit:
            break
        if rec in chosen:
            continue
        chosen.append(rec)
    return chosen


def _static_history_limit() -> int:
    raw = os.environ.get("COMPAS_PHASE2_STATIC_HISTORY_MAX", str(_DEFAULT_STATIC_HISTORY_MAX))
    try:
        return max(0, min(50, int(raw)))
    except ValueError:
        return _DEFAULT_STATIC_HISTORY_MAX


def _history_instruction(record: dict) -> str:
    text = str(
        record.get("instruction")
        or record.get("instruction_prefix")
        or record.get("reasoning_instruction")
        or record.get("prompt_text")
        or ""
    ).strip()
    if text:
        return text
    return _infer_instruction_from_config_id(str(record.get("config_id") or "")).strip()


def _history_sampling_text(record: dict) -> str:
    candidate = record.get("candidate") if isinstance(record.get("candidate"), dict) else {}
    t_raw = record.get("temperature", candidate.get("temperature"))
    p_raw = record.get("top_p", candidate.get("top_p"))
    f_raw = record.get("frequency_penalty", candidate.get("frequency_penalty"))
    if t_raw is None and p_raw is None and f_raw is None:
        return "sampling=[missing]"
    try:
        t_val = float(_DEFAULT_TEMPERATURE if t_raw is None else t_raw)
        p_val = float(_DEFAULT_TOP_P if p_raw is None else p_raw)
        f_val = float(_DEFAULT_FREQUENCY_PENALTY if f_raw is None else f_raw)
        return f"sampling=t={t_val:.2f} p={p_val:.2f} f={f_val:.2f}"
    except Exception:
        return "sampling=[missing]"


def _history_evidence_flags(record: dict) -> dict[str, bool]:
    return {
        "patch": bool(str(record.get("generated_code") or "").strip()),
        "failing_tests": bool(record.get("failing_tests")),
        "test_output": bool(str(record.get("test_output_snippet") or "").strip()),
        "failed_cases": bool(record.get("failed_cases")),
        "expected_actual": bool(
            str(record.get("expected_snippet") or "").strip()
            or str(record.get("predicted_snippet") or "").strip()
        ),
        "exception": bool(
            str(record.get("exception_type") or "").strip()
            or str(record.get("exception_msg") or "").strip()
        ),
    }


def _history_evidence_score(record: dict) -> int:
    flags = _history_evidence_flags(record)
    weights = {
        "patch": 3,
        "failing_tests": 4,
        "test_output": 4,
        "failed_cases": 3,
        "expected_actual": 3,
        "exception": 1,
    }
    return sum(weights[key] for key, present in flags.items() if present)


def _history_record_role(record: dict, siblings: list[dict]) -> str:
    ratio = _record_pass_ratio(record)
    source_kind = str(record.get("source_kind") or "").lower()
    sibling_ratios = [_record_pass_ratio(row) for row in siblings if row is not record]
    had_failure = any(value < 0.999 for value in sibling_ratios)
    had_success = any(value >= 0.999 for value in sibling_ratios)
    if ratio >= 0.999:
        return "fixed_failure" if had_failure else "protected_success"
    if had_success:
        if "parent" in source_kind:
            return "superseded_parent_failure"
        return "regression_to_avoid"
    bucket = _record_failure_bucket_signal(record)
    if bucket == "bad_patch":
        return "evidence_rich_bad_patch"
    if bucket == "wrong_answer":
        return "codegen_failure"
    if bucket == "no_patch":
        return "no_patch_failure"
    if bucket == "timeout":
        return "timeout_failure"
    if bucket == "infra":
        return "infra_noise"
    return "failed_candidate"


def _history_relevance_score(record: dict, current_failures: list[dict], dominant_failure: str) -> int:
    score = 0
    bucket = _record_failure_bucket_signal(record)
    if bucket == dominant_failure:
        score += 6
    repair_pattern = str(record.get("repair_pattern") or "").strip().lower()
    if repair_pattern:
        score += 4
    current_tests = {
        str(test)
        for failure in current_failures
        for test in (failure.get("failing_tests") or [])
        if str(test).strip()
    }
    row_tests = {str(test) for test in (record.get("failing_tests") or []) if str(test).strip()}
    score += min(6, len(current_tests & row_tests) * 3)
    current_terms = set(_reflection_evidence_terms_from_failures(current_failures, limit=20))
    row_terms = set(_reflection_evidence_terms_from_failures([record], limit=20))
    score += min(6, len(current_terms & row_terms))
    return score


def _select_static_history_records(
    records: list[dict],
    *,
    current_failures: list[dict],
    dominant_failure: str,
    difficulty_group: Optional[str] = None,
    limit: Optional[int] = None,
) -> tuple[list[dict], dict]:
    """Select concise, useful history cards for reflection; keep cache storage separate."""
    max_rows = _static_history_limit() if limit is None else max(0, int(limit))
    if max_rows <= 0 or not records:
        return [], {
            "available": len(records or []),
            "selected": 0,
            "max": max_rows,
            "roles": {},
            "buckets": {},
        }

    by_problem: dict[str, list[dict]] = {}
    for row in records:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("problem_id") or "").strip()
        by_problem.setdefault(pid, []).append(row)

    scored: list[tuple[tuple, dict]] = []
    non_infra_exists = any(_record_failure_bucket_signal(row) != "infra" for row in records)
    role_weight = {
        "fixed_failure": 100,
        "regression_to_avoid": 98,
        "evidence_rich_bad_patch": 70,
        "codegen_failure": 62,
        "protected_success": 55,
        "no_patch_failure": 45,
        "failed_candidate": 40,
        "timeout_failure": 25,
        "superseded_parent_failure": 15,
        "infra_noise": 5,
    }
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            continue
        bucket = _record_failure_bucket_signal(row)
        if bucket == "infra" and non_infra_exists:
            continue
        pid = str(row.get("problem_id") or "").strip()
        role = _history_record_role(row, by_problem.get(pid, []))
        evidence = _history_evidence_score(row)
        relevance = _history_relevance_score(row, current_failures, dominant_failure)
        ratio = _record_pass_ratio(row)
        score = role_weight.get(role, 0) + evidence + relevance
        pattern_bonus = _pattern_priority_bonus(row, difficulty_group)
        score += pattern_bonus
        if ratio >= 0.999:
            score += 5
        if bucket == "bad_patch" and evidence > 0:
            score += 8
        ranked_row = dict(row)
        ranked_row["_history_role"] = role
        ranked_row["_history_score"] = score
        ranked_row["_history_bucket"] = bucket
        ranked_row["_history_evidence_flags"] = _history_evidence_flags(row)
        ranked_row["_history_selection_reason"] = (
            f"role={role}; bucket={bucket}; evidence={evidence}; "
            f"relevance={relevance}; pattern_bonus={pattern_bonus}"
        )
        sort_key = (-score, bucket, pid, str(row.get("source_kind") or ""), index)
        scored.append((sort_key, ranked_row))

    selected: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    role_counts: dict[str, int] = {}
    bucket_counts: dict[str, int] = {}
    problem_counts: dict[str, int] = {}
    for _, row in sorted(scored, key=lambda item: item[0]):
        if len(selected) >= max_rows:
            break
        pid = str(row.get("problem_id") or "").strip()
        candidate_sig = json.dumps(row.get("candidate") or {
            "instruction": _history_instruction(row),
            "temperature": row.get("temperature"),
            "top_p": row.get("top_p"),
            "frequency_penalty": row.get("frequency_penalty"),
        }, sort_keys=True)
        key = (pid, candidate_sig, str(row.get("_history_bucket") or ""))
        if key in seen_keys:
            continue
        role = str(row.get("_history_role") or "")
        bucket = str(row.get("_history_bucket") or "")
        if problem_counts.get(pid, 0) >= 1:
            continue
        if role_counts.get(role, 0) >= 4 and len(selected) >= max(1, max_rows // 2):
            continue
        selected.append(row)
        seen_keys.add(key)
        role_counts[role] = role_counts.get(role, 0) + 1
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        if pid:
            problem_counts[pid] = problem_counts.get(pid, 0) + 1

    for _, row in sorted(scored, key=lambda item: item[0]):
        if len(selected) >= max_rows:
            break
        if row in selected:
            continue
        pid = str(row.get("problem_id") or "").strip()
        candidate_sig = json.dumps(row.get("candidate") or {
            "instruction": _history_instruction(row),
            "temperature": row.get("temperature"),
            "top_p": row.get("top_p"),
            "frequency_penalty": row.get("frequency_penalty"),
        }, sort_keys=True)
        key = (pid, candidate_sig, str(row.get("_history_bucket") or ""))
        if key in seen_keys:
            continue
        selected.append(row)
        seen_keys.add(key)
        role = str(row.get("_history_role") or "")
        bucket = str(row.get("_history_bucket") or "")
        role_counts[role] = role_counts.get(role, 0) + 1
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    return selected, {
        "available": len(records),
        "selected": len(selected),
        "max": max_rows,
        "roles": role_counts,
        "buckets": bucket_counts,
        "dominant_failure": dominant_failure,
        "difficulty_group": difficulty_group,
    }


def _successful_historical_candidates(
    rows: list,
    min_pass: float = 0.999,
    top_n: int = 3,
    allowed_problem_ids: Optional[set] = None,
    required_model_id: Optional[str] = None,
    difficulty: Optional[str] = None,
    relaxed_difficulties: frozenset = frozenset({"Hard"}),
    max_missed_for_relaxed: int = 1,
) -> list[dict]:
    """Find real candidates (full instruction + sampling) that are on record as
    having actually solved problems in this group, ranked by how many distinct
    problems each one solved. Used to seed the search from a known-working
    starting point instead of the blank default, and to show the reflection
    model concrete working examples instead of only aggregate stats.

    `allowed_problem_ids`, when given, restricts counted evidence to the
    legitimate training pool -- history rows can include held-out gate/test
    evaluations (from phase-2's own internal gate checks), and crediting a
    candidate for "solving" a held-out test problem would seed the search
    with a candidate whose only real evidence is having been evaluated
    against the answers it's later scored on. Never skip this filter when a
    training/holdout split exists.

    `required_model_id`, when given, restricts candidates to rows recorded
    for exactly that model. Multi-model COMPAS routes each difficulty×type
    group to a possibly different model (Phase 1 selection), so a config
    that solved problems under a different model in the pool is not
    evidence this group's actual model can reproduce it -- without this
    filter a group assigned to model B could be seeded from (or shown as a
    "known-good" reflection example) a candidate that only ever ran on
    model A.

    `difficulty`, when it names one of `relaxed_difficulties` (Hard by
    default), relaxes the strict min_pass=0.999 bar for rows that carry a
    known group size (`group_size`/`n_unique_problems`): a candidate that
    missed at most `max_missed_for_relaxed` problem(s) on that denominator
    is admitted even below 0.999. Hard-difficulty history rarely produces
    a literal 1.0, so the strict bar was discarding every genuine
    near-miss (e.g. 5/6 solved) before the fallback-probe safety
    net ever got a chance to try it. Easy/Medium routinely produce real
    1.0 candidates already, so they're deliberately left at the strict
    bar; this only widens the net where it's actually needed. Rows with
    no known denominator still require the strict bar (can't safely judge
    "missed at most 1" without knowing the total).
    """
    relax_this_group = difficulty is not None and difficulty in relaxed_difficulties
    by_sig: dict[str, dict] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        score = row.get("pass_at_1")
        if score is None:
            score = row.get("test_pass_ratio")
        try:
            score = float(score or 0.0)
        except Exception:
            continue
        effective_min_pass = min_pass
        if relax_this_group:
            denom = row.get("n_unique_problems") or row.get("group_size")
            try:
                denom = int(denom) if denom else 0
            except (TypeError, ValueError):
                denom = 0
            if denom > 0:
                effective_min_pass = min(
                    min_pass, max(0.0, (denom - max_missed_for_relaxed) / denom)
                )
        if score < effective_min_pass:
            continue
        cand = row.get("candidate")
        if not isinstance(cand, dict):
            # LCB-style history rows keep instruction/sampling as flat fields on
            # the row itself instead of a nested "candidate" dict (SWE-bench's
            # format). Build an equivalent candidate dict from those directly
            # rather than skipping every LCB row outright.
            if "instruction" in row or "temperature" in row:
                cand = {
                    "instruction": row.get("instruction"),
                    "temperature": row.get("temperature"),
                    "top_p": row.get("top_p"),
                    "frequency_penalty": row.get("frequency_penalty"),
                    "model_id": row.get("model_id"),
                }
            else:
                continue
        row_model_id = str(cand.get("model_id") or row.get("model_id") or "")
        if required_model_id and row_model_id and row_model_id != required_model_id:
            continue
        instr = str(cand.get("instruction") or "").strip()
        if not instr:
            continue
        pid = str(row.get("problem_id") or "")
        # build_phase2_history_pack.py's LCB-style aggregated rows (one row per
        # config, not per problem) carry real per-problem evidence under
        # "representative_problem_ids" (up to 5 actual solved problem IDs)
        # instead of a singular "problem_id" -- previously never read here,
        # so every auto-refreshed LCB history pack row looked aggregate-only
        # and never seeded the search, even with real concrete evidence.
        rep_pids = [
            str(p) for p in (row.get("representative_problem_ids") or [])
            if str(p or "").strip()
        ]
        # Rows with no problem_id (e.g. LCB's hand-curated generic seed pack,
        # which reports group-level aggregates, not per-problem outcomes)
        # aren't tied to any specific test problem, so they can't leak a
        # held-out answer -- only filter rows that DO name a specific problem.
        if pid and allowed_problem_ids is not None and pid not in allowed_problem_ids:
            continue
        if allowed_problem_ids is not None:
            rep_pids = [p for p in rep_pids if p in allowed_problem_ids]
        sig = json.dumps(cand, sort_keys=True)
        entry = by_sig.setdefault(sig, {"candidate": cand, "problem_ids": set(), "n_aggregate": 0})
        if pid:
            entry["problem_ids"].add(pid)
        elif rep_pids:
            entry["problem_ids"].update(rep_pids)
        else:
            entry["n_aggregate"] += 1
    ranked = sorted(
        by_sig.values(), key=lambda e: len(e["problem_ids"]) + e["n_aggregate"], reverse=True
    )
    out = []
    for entry in ranked[:top_n]:
        n_solved = len(entry["problem_ids"]) + entry["n_aggregate"]
        if n_solved <= 0:
            continue
        out.append({
            "candidate": entry["candidate"],
            "n_solved": n_solved,
            "problem_ids": sorted(entry["problem_ids"]) or ["(group-aggregate evidence)"],
        })
    return out


def _history_card_summary(row: dict) -> dict:
    return {
        "problem_id": row.get("problem_id"),
        "role": row.get("_history_role"),
        "score": row.get("_history_score"),
        "bucket": row.get("_history_bucket") or _record_failure_bucket_signal(row),
        "reason": row.get("_history_selection_reason"),
        "source_kind": row.get("source_kind"),
        "config_id": row.get("config_id"),
        "pass_at_1": row.get("pass_at_1"),
        "test_pass_ratio": row.get("test_pass_ratio"),
        "model_id": row.get("model_id"),
        "tokens_in": row.get("tokens_in") or row.get("prompt_tokens"),
        "tokens_out": row.get("tokens_out") or row.get("completion_tokens"),
        "tokens": row.get("tokens"),
        "cost_usd": row.get("cost_usd"),
        "input_price_per_1m": row.get("input_price_per_1m"),
        "output_price_per_1m": row.get("output_price_per_1m"),
        "price_missing": row.get("price_missing"),
        "runtime_s": row.get("runtime_s"),
        "cost_source": row.get("cost_source"),
        "cost_metric": row.get("cost_metric"),
        "diagnostic_role": row.get("diagnostic_role"),
        "repair_pattern": row.get("repair_pattern"),
        "evidence_flags": row.get("_history_evidence_flags") or _history_evidence_flags(row),
    }


def _target_metrics_for_front(
    *,
    gate_ratio: Optional[float],
    mini_ratio: Optional[float],
    gate_cost: Optional[float],
    mini_cost: Optional[float],
) -> tuple[Optional[float], Optional[float]]:
    score = gate_ratio if gate_ratio is not None else mini_ratio
    cost = gate_cost if gate_cost is not None else mini_cost
    return score, cost


# Stage 2. Preserve nondominated quality and cost estimates for subsequent routing.
def _update_target_front(
    front: list[dict],
    entry: dict,
    max_size: int = 30,
) -> list[dict]:
    score = entry.get("score")
    cost = entry.get("cost")
    if score is None or cost is None:
        return list(front)
    try:
        score_f = float(score)
        cost_f = float(cost)
    except (TypeError, ValueError):
        return list(front)
    deduped = []
    entry_key = str(entry.get("target_value", ""))
    for row in front:
        if str(row.get("target_value", "")) == entry_key:
            continue
        deduped.append(row)
    # Dominated by existing?
    for row in deduped:
        try:
            if float(row.get("score", 0.0)) >= score_f and float(row.get("cost", float("inf"))) <= cost_f:
                return deduped
        except (TypeError, ValueError):
            continue
    # Remove rows dominated by new entry.
    kept = []
    for row in deduped:
        try:
            if score_f >= float(row.get("score", 0.0)) and cost_f <= float(row.get("cost", float("inf"))):
                continue
        except (TypeError, ValueError):
            pass
        kept.append(row)
    kept.append(dict(entry))
    kept.sort(key=lambda x: (-float(x.get("score", 0.0)), float(x.get("cost", float("inf")))))
    return kept[:max_size]


def _infer_instruction_from_config_id(config_id: str) -> str:
    cid = str(config_id or "")
    if _agent_repair_mode():
        if "__zero_shot__" in cid:
            return _AGENTLESS_TEMPLATE_INSTRUCTIONS["A1 (Default Agentless)"]
        if "__few_shot__" in cid:
            return _AGENTLESS_TEMPLATE_INSTRUCTIONS["A2 (Patch Minimality)"]
        if "__chain_of_thought__" in cid:
            return _AGENTLESS_TEMPLATE_INSTRUCTIONS["A3 (Localization Check)"]
        if "__structured_chain_of_thought__" in cid:
            return _AGENTLESS_TEMPLATE_INSTRUCTIONS["A4 (Regression-Aware Repair)"]
        if "__self_planning__" in cid:
            return _AGENTLESS_TEMPLATE_INSTRUCTIONS["A5 (Patch-Format Discipline)"]
        return ""
    if "__zero_shot__" in cid:
        return _TEMPLATE_INSTRUCTIONS["zero_shot (Zero-shot)"]
    if "__few_shot__" in cid:
        return _TEMPLATE_INSTRUCTIONS["few_shot (Few-shot)"]
    if "__chain_of_thought__" in cid:
        return _TEMPLATE_INSTRUCTIONS["chain_of_thought (Chain-of-Thought)"]
    if "__structured_chain_of_thought__" in cid:
        return _TEMPLATE_INSTRUCTIONS["structured_chain_of_thought (Structured CoT)"]
    if "__self_planning__" in cid:
        return _TEMPLATE_INSTRUCTIONS["self_planning (Self-Planning)"]
    return ""


# ---------------------------------------------------------------------------
# reflect_v3_joint — single LLM call that jointly updates reasoning + sampling.
# ---------------------------------------------------------------------------

_REFLECT_JOINT_SYSTEM = (
    "Your task is to improve a prompt configuration used to generate Python solutions.\n"
    "Do NOT solve coding problems directly.\n"
    "Editable candidate fields:\n"
    "1) instruction (instruction_prefix)\n"
    "2) sampling: temperature, top_p, frequency_penalty\n\n"
    "Read-only code-generation context (provided for grounding):\n"
    "- fixed system message sent to the code-generation model\n"
    "- fixed user-message structure where {instruction} is inserted before the problem text\n\n"
    "Sampling guide:\n"
    "- temperature (0.0–1.0): lower = deterministic, higher = exploratory\n"
    "- top_p (0.05–0.95): lower = narrower token set, higher = broader token set; avoid very low top_p (< 0.2) as it severely restricts output diversity and hurts pass@k\n"
    "- frequency_penalty (-0.5–0.5): negative = allow repetition, positive = discourage repetition\n\n"
    "Optimization objective:\n"
    "- Prioritize higher pass@1 for the same difficulty/type group\n"
    "- Use failures/history/Pareto/trajectory evidence to justify edits\n"
    "- Keep improvements robust beyond the mini-batch (avoid overfitting)\n\n"
    "Output contract: return exactly one JSON object and no extra text."
)


def _coerce_joint_sampling_fields(
    parsed: dict,
    current: Optional[dict] = None,
) -> tuple[dict[str, float], list[str], list[str]]:
    defaults = {
        "temperature": (current or {}).get("temperature", _DEFAULT_TEMPERATURE),
        "top_p": (current or {}).get("top_p", _DEFAULT_TOP_P),
        "frequency_penalty": (current or {}).get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY),
    }
    grids = {
        "temperature": TEMPERATURE_VALUES,
        "top_p": TOP_P_VALUES,
        "frequency_penalty": FREQUENCY_PENALTY_VALUES,
    }
    values: dict[str, float] = {}
    default_filled: list[str] = []
    invalid_fields: list[str] = []

    for field, default_value in defaults.items():
        raw_value = parsed.get(field)
        if raw_value is None:
            values[field] = default_value
            default_filled.append(field)
            continue
        try:
            values[field] = _snap_to_grid(float(raw_value), grids[field])
        except (TypeError, ValueError):
            values[field] = default_value
            default_filled.append(field)
            invalid_fields.append(field)

    return values, default_filled, invalid_fields



# Stage 2. Combine task outcomes and search history to propose instruction and decoding updates.
def reflect_v3_joint(
    backend,
    current_candidate: dict,
    failure_examples: list,
    success_examples: list,
    change_ledger: Optional[list] = None,
    current_pareto_front: Optional[list] = None,
    static_history_records: Optional[list] = None,
    difficulty_group: Optional[str] = None,
    problem_type: Optional[str] = None,
    current_mini_batch_stats: Optional[dict] = None,
    max_failures: int = 5,
    max_successes: int = 5,
    target: Optional[str] = None,  # deprecated compatibility arg
    fix_instruction: bool = False,
    fix_sampling: bool = False,
    fallback_candidate: Optional[dict] = None,
    allowed_problem_ids: Optional[set] = None,
) -> tuple[dict, int, float, bool, dict]:
    """Single LLM call that jointly updates prompt fields and sampling fields.

    If the model's proposal is unparseable or fails content validation, this
    regenerates (up to `_REFLECT_VALIDATION_RETRIES` extra attempts) instead of
    silently discarding the output. If every attempt still fails, falls back to
    `fallback_candidate` (typically the best candidate seen so far in the
    search) rather than reverting to `current_candidate`/default.

    Returns:
        (new_candidate_dict, tokens_used, time_s, called_backend, debug_info)
    """
    target_label = str(target or _JOINT_TARGET)
    normalized_current = _normalize_instruction(current_candidate)
    cur_t = float(current_candidate.get("temperature", _DEFAULT_TEMPERATURE))
    cur_p = float(current_candidate.get("top_p", _DEFAULT_TOP_P))
    cur_f = float(current_candidate.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY))
    difficulty_policy = _difficulty_search_policy(difficulty_group) if _agent_repair_mode() else None
    strict_reflection = (
        os.environ.get("COMPAS_PHASE2_STRICT_REFLECTION", "0") == "1"
        or difficulty_policy is not None
    )

    capped_failures = list(failure_examples[: max(0, int(max_failures))])

    def _case_problem_id(case: dict) -> str:
        return str(case.get("problem_id") or "").strip() or "unknown_problem_id"

    def _failure_trace(case: dict) -> tuple[str, dict]:
        fail_kind = str(case.get("fail_kind") or "").strip().lower() or "unknown"
        fail_input = str(case.get("fail_input_snippet") or "")[:140]
        expected = str(case.get("expected_snippet") or "")[:180]
        predicted = str(case.get("predicted_snippet") or "")[:180]
        patch_snippet = str(case.get("generated_code") or "")[:500]
        test_output_snippet = _clean_reflection_test_output(
            case.get("test_output_snippet"), 500
        )
        failing_tests = list(case.get("failing_tests") or [])[:10]
        exc_type = str(case.get("exception_type") or "")[:80]
        exc_msg = str(case.get("exception_msg") or "")[:180]
        fail_case_idx = case.get("fail_case_idx")
        failed_cases_raw = case.get("failed_cases") or []
        failed_cases: list[dict] = []
        if isinstance(failed_cases_raw, list):
            for fc in failed_cases_raw[:10]:
                if not isinstance(fc, dict):
                    continue
                failed_cases.append(
                    {
                        "idx": fc.get("fail_case_idx"),
                        "input": str(fc.get("fail_input_snippet") or "")[:120],
                        "expected": str(fc.get("expected_snippet") or "")[:120],
                        "got": str(fc.get("predicted_snippet") or "")[:120],
                        "exc": (
                            f"{str(fc.get('exception_type') or '')}: "
                            f"{str(fc.get('exception_msg') or '')}"
                        ).strip(": ").strip()[:140],
                    }
                )
        err = str(case.get("error_msg") or "").strip()[:180]
        detail = {
            "kind": fail_kind,
            "case": fail_case_idx,
            "input": fail_input,
            "expected": expected,
            "got": predicted,
            "exc": f"{exc_type}: {exc_msg}".strip(": ").strip(),
            "error": err,
            "failed_cases": failed_cases,
            "patch_snippet": patch_snippet,
            "test_output_snippet": test_output_snippet,
            "failing_tests": failing_tests,
        }
        if any(
            [
                fail_input,
                expected,
                predicted,
                exc_type,
                exc_msg,
                fail_case_idx is not None,
                err,
                bool(failed_cases),
                patch_snippet,
                test_output_snippet,
                bool(failing_tests),
            ]
        ):
            return "trace_available", detail
        return "trace_unavailable", detail

    def _parse_candidate_signature(target_value: object) -> dict:
        if isinstance(target_value, dict):
            return target_value
        if isinstance(target_value, str):
            try:
                obj = json.loads(target_value)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return {}
        return {}

    def _candidate_summary_text(target_value: object) -> str:
        payload = _parse_candidate_signature(target_value)
        instr = (
            str(payload.get("instruction") or "").strip()
            or str(payload.get("instruction_prefix") or "").strip()
            or _default_instruction()
        )
        try:
            t = float(payload.get("temperature", _DEFAULT_TEMPERATURE))
            p = float(payload.get("top_p", _DEFAULT_TOP_P))
            f = float(payload.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY))
            sampling = f"t={t:.2f} p={p:.2f} f={f:.2f}"
        except Exception:
            sampling = "[missing]"
        return f"instruction={instr[:120]}... sampling={sampling}"


    def _record_has_patch(record: dict) -> bool:
        return bool(str(record.get("generated_code") or "").strip())

    def _failure_bucket(record: dict) -> str:
        return _record_failure_bucket_signal(record)

    def _failure_pattern_advice(stats: dict) -> tuple[str, dict]:
        counts = dict(stats.get("failure_buckets") or {})
        total = int(stats.get("n_problems", 0) or 0)
        patch_count = int(stats.get("patch_generated", 0) or 0)
        failed = max(0, total - int(counts.get("passed", 0) or 0))
        patch_rate = (patch_count / total) if total else 0.0
        failure_counts = {
            k: int(counts.get(k, 0) or 0)
            for k in ("wrong_answer", "no_patch", "bad_patch", "timeout", "infra", "unknown")
        }
        dominant = "none"
        if failed:
            dominant = max(failure_counts, key=lambda k: (failure_counts[k], k))
            if failure_counts[dominant] <= 0:
                dominant = "unknown"

        lines = [
            "## Failure-Pattern Diagnosis",
            (
                f"passed={counts.get('passed', 0)}, no_patch={counts.get('no_patch', 0)}, "
                f"bad_patch={counts.get('bad_patch', 0)}, timeout={counts.get('timeout', 0)}, "
                f"infra={counts.get('infra', 0)}, unknown={counts.get('unknown', 0)}, "
                f"patch_generated={patch_count}/{total}, "
                f"patch_rate={patch_rate:.2f}, dominant_failure={dominant}"
            ),
            "Adapt the next candidate to the dominant failure pattern:",
        ]
        if dominant == "wrong_answer":
            lines.extend(
                [
                    "- Main issue: generated code fails the benchmark tests.",
                    "- Use failure snippets, expected/got values, exceptions, constraints, and output-format evidence to infer the missing edge case or algorithmic mistake.",
                    "- Prefer a concise problem-solving instruction that preserves the required output form and avoids extra prose.",
                    "- If sampling is editable, prefer conservative deterministic settings unless current evidence shows repeated under-exploration.",
                ]
            )
        elif dominant == "no_patch":
            if _mini_swe_mode():
                lines.extend(
                    [
                        "- Main issue: mini-SWE-agent often fails to submit a usable patch.",
                        "- Do not ask for a direct patch-only answer; mini-SWE-agent must use shell actions.",
                        "- Force a concrete workflow: inspect issue-relevant files, search symbols, run a targeted test or import check, edit the smallest file region, then submit.",
                        "- Avoid endless investigation; if a plausible fix is found, make the edit and submit the patch.",
                        "- If sampling is editable, try a small nonzero temperature or narrower top_p only when it helps escape repeated no-patch behavior.",
                    ]
                )
            else:
                lines.extend(
                    [
                        "- Main issue: Agentless often fails before repair because localization returns no usable file/function/edit locations.",
                        "- The instruction is shared by Agentless localization and repair, so do not say 'output only the patch' or anything that blocks localization.",
                        "- Make the instruction stage-aware: during localization, return exact repo-relative files, functions/classes, and edit locations; during repair, make one minimal valid patch.",
                        "- Preserve Agentless' built-in output formats instead of adding a second incompatible format rule.",
                        "- If sampling is editable, prefer conservative values that improve repair consistency before increasing diversity.",
                    ]
                )
        elif dominant == "bad_patch":
            lines.extend(
                [
                    "- Main issue: patches are produced but fail SWE-bench tests.",
                    "- Do not over-focus on patch formatting; focus on localization, minimal edits, and test-aware repair.",
                    "- Use failing tests, test output, and patch snippets to avoid broad or speculative changes.",
                ]
            )
        elif dominant == "timeout":
            if _mini_swe_mode():
                lines.extend(
                    [
                        "- Main issue: mini-SWE-agent spends too long before producing a usable final patch.",
                        "- Force a bounded shell workflow: inspect issue text, search the likely symbol/file, make a minimal edit, run one targeted check if cheap, then submit.",
                        "- Avoid broad repository exploration, full test suites, repeated package setup, and long deliberation loops.",
                        "- Prefer concrete progress after each action; if the first localization path fails, switch once, then patch the best-supported location.",
                    ]
                )
            else:
                lines.extend(
                    [
                        "- Main issue: the agent run times out before a final evaluated patch.",
                        "- Reduce long context/search behavior and prioritize direct localization plus one minimal repair attempt.",
                        "- Avoid repeated retries or expansive reasoning when the task already has enough localization evidence.",
                    ]
                )
        elif dominant == "infra":
            lines.extend(
                [
                    "- Main issue: failures look like infrastructure/API/subprocess failures.",
                    "- Do not learn aggressive prompt changes from infra noise; propose a conservative candidate.",
                    "- If sampling is editable, avoid high-variance settings that may increase instability.",
                ]
            )
        elif dominant == "unknown":
            lines.extend(
                [
                    "- Main issue is unclear from available traces.",
                    "- Make a small conservative update grounded only in concrete failure snippets.",
                ]
            )
        else:
            lines.append("- No dominant failure yet; keep the default behavior unless evidence clearly supports a change.")
        if fix_instruction:
            lines.append("- Instruction is fixed in this ablation; express any response through sampling only.")
        if fix_sampling:
            lines.append("- Sampling is fixed in this ablation; express any response through instruction only.")
        return "\n".join(lines) + "\n\n", {
            "dominant_failure": dominant,
            "patch_rate": patch_rate,
            "counts": counts,
            "patch_generated": patch_count,
            "total": total,
        }

    failure_rows: list[dict] = []
    for case in capped_failures:
        pid = _case_problem_id(case)
        trace_kind, trace_fields = _failure_trace(case)
        key = (
            pid,
            trace_kind,
            trace_fields.get("kind"),
            trace_fields.get("case"),
            trace_fields.get("input"),
            trace_fields.get("expected"),
            trace_fields.get("got"),
            trace_fields.get("exc"),
            str(case.get("error_msg") or "")[:180],
        )
        found = None
        for row in failure_rows:
            if row["key"] == key:
                found = row
                break
        if found is not None:
            found["occurrences"] += 1
            continue
        label = f"fail_{len(failure_rows)+1:02d}"
        failure_rows.append(
            {
                "key": key,
                "label": label,
                "problem_id": pid,
                "ratio": case.get("test_pass_ratio"),
                "tokens": case.get("tokens"),
                "runtime_s": case.get("runtime_s"),
                "trace_kind": trace_kind,
                "trace_fields": trace_fields,
                "error_msg": str(case.get("error_msg") or "")[:180],
                "occurrences": 1,
            }
        )

    capped_successes = list(success_examples[: max(0, int(max_successes))])

    mini_stats = current_mini_batch_stats if isinstance(current_mini_batch_stats, dict) else {}
    mini_total = int(mini_stats.get("n_problems", 0) or 0)
    mini_unique = int(mini_stats.get("n_unique_problems", 0) or 0)
    mini_failed = int(mini_stats.get("n_failed", 0) or 0)
    mini_success = int(mini_stats.get("n_success", 0) or 0)
    mini_ratio = mini_stats.get("mean_test_pass_ratio")
    mini_mean_tokens = mini_stats.get("mean_tokens")
    mini_mean_tokens_in = mini_stats.get("mean_tokens_in")
    mini_mean_tokens_out = mini_stats.get("mean_tokens_out")
    mini_mean_cost_usd = mini_stats.get("mean_cost_usd")
    mini_mean_runtime = mini_stats.get("mean_runtime_s")
    mini_n_samples = int(mini_stats.get("n_samples", 0) or 0)
    pattern_text, pattern_debug = _failure_pattern_advice(mini_stats)
    bad_patch_evidence_terms = _reflection_evidence_terms_from_failures(capped_failures)
    require_bad_patch_evidence_link = bool(
        _mini_swe_mode()
        and _agent_repair_mode()
        and pattern_debug.get("dominant_failure") == "bad_patch"
        and bad_patch_evidence_terms
    )
    kind_counts: dict[str, int] = {}
    exc_counts: dict[str, int] = {}
    failed_token_values: list[float] = []
    failed_runtime_values: list[float] = []
    for row in failure_rows:
        kind = str((row.get("trace_fields") or {}).get("kind") or "unknown")
        kind_counts[kind] = kind_counts.get(kind, 0) + int(row.get("occurrences", 1) or 1)
        exc = str((row.get("trace_fields") or {}).get("exc") or "").strip()
        if exc:
            exc_counts[exc] = exc_counts.get(exc, 0) + int(row.get("occurrences", 1) or 1)
        try:
            tok = row.get("tokens")
            if tok is not None:
                failed_token_values.append(float(tok))
        except Exception:
            pass
        try:
            rt = row.get("runtime_s")
            if rt is not None:
                failed_runtime_values.append(float(rt))
        except Exception:
            pass

    failures_text = (
        "## Current Mini-Batch Failures (primary reflection signal)\n"
    )
    failures_text += (
        "mini_batch_summary: "
        f"mean_test_pass_ratio={_fmt_ratio(mini_ratio)}, "
        f"n_problems={mini_total}, "
        f"n_unique_problems={mini_unique}, "
        f"n_failed={mini_failed}, "
        f"n_success={mini_success}, "
        f"n_samples_per_problem={mini_n_samples}, "
        f"mean_cost_usd={mini_mean_cost_usd}, "
        f"mean_tokens_in={mini_mean_tokens_in}, "
        f"mean_tokens_out={mini_mean_tokens_out}, "
        f"mean_tokens={mini_mean_tokens}, "
        f"mean_runtime_s={_fmt_runtime(mini_mean_runtime)}\n"
    )
    failures_text += (
        "field_notes: "
        "for each problem, pass_ratio = n_passed/n_samples_per_problem; "
        "mean_test_pass_ratio is the mean of those per-problem pass_ratio values; "
        "representative_case_* fields are snippets from one failing test case; "
        "evaluator_status may include n_passed/n_samples (sample-level summary, not unit-test count).\n"
    )
    top_kinds = ", ".join(
        f"{k}:{v}" for k, v in sorted(kind_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    ) or "none"
    top_excs = ", ".join(
        f"{k}:{v}" for k, v in sorted(exc_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
    ) or "none"
    failed_mean_tokens = float(np.mean(failed_token_values)) if failed_token_values else None
    failed_mean_runtime = float(np.mean(failed_runtime_values)) if failed_runtime_values else None
    failures_text += (
        "failure_pattern_summary: "
        f"kinds={top_kinds}, "
        f"exceptions={top_excs}, "
        f"failed_example_mean_tokens={failed_mean_tokens}, "
        f"failed_example_mean_runtime_s={_fmt_runtime(failed_mean_runtime)}\n"
    )
    failures_text += pattern_text
    if _agent_repair_mode() and pattern_debug.get("dominant_failure") == "bad_patch":
        failures_text += (
            "bad_patch_specificity_hint: The next prompt should target the actual failed behavior. "
            "Use the listed failing test names, assertion text, test output, and patch snippets. "
            "The reflected instruction should say what the agent must check before editing, "
            "what kind of wrong edit to avoid, and how to use expected-vs-actual evidence. "
            "Do not return only a generic debug workflow.\n"
            f"bad_patch_required_evidence_terms: {bad_patch_evidence_terms[:12]}\n"
        )
    if not capped_failures:
        failures_text += "[no failure results yet]\n"
    elif failure_rows:
        for row in failure_rows:
            trace_fields = row["trace_fields"]
            try:
                ratio_f = float(row.get("ratio", 0.0) or 0.0)
            except Exception:
                ratio_f = 0.0
            if mini_n_samples > 0:
                passed_n = int(round(ratio_f * mini_n_samples))
                passed_n = max(0, min(mini_n_samples, passed_n))
                pass_ratio_text = f"{passed_n}/{mini_n_samples}"
            else:
                pass_ratio_text = _fmt_ratio(ratio_f)
            failed_cases_summary = "none"
            failed_cases = trace_fields.get("failed_cases") or []
            if isinstance(failed_cases, list) and failed_cases:
                parts = []
                for fc in failed_cases[:10]:
                    if not isinstance(fc, dict):
                        continue
                    parts.append(
                        f"#{fc.get('idx')} in='{fc.get('input')}' exp='{fc.get('expected')}' got='{fc.get('got')}' exc='{fc.get('exc')}'"
                    )
                if parts:
                    failed_cases_summary = " | ".join(parts)
            failures_text += (
                f"[{row['label']}] prob={row['problem_id']} "
                f"pass_ratio={pass_ratio_text}, tokens={row['tokens']}, runtime={_fmt_runtime(row['runtime_s'])}, "
                f"kind={trace_fields.get('kind') or 'unknown'}, "
                f"failing_test_case_idx={trace_fields.get('case')}, "
                f"representative_case_input='{str(trace_fields.get('input') or '')}', "
                f"representative_case_expected='{str(trace_fields.get('expected') or '')}', "
                f"representative_case_model_output='{str(trace_fields.get('got') or '')}', "
                f"runtime_exception='{str(trace_fields.get('exc') or '')}', "
                f"evaluator_status='{str(row['error_msg'] or '')}', "
                f"occurrences={row['occurrences']}\n"
            )
            failures_text += f"  failed_test_cases_top10: {failed_cases_summary}\n"
            failures_text += (
                f"  swebench_failing_tests: {trace_fields.get('failing_tests') or []}\n"
                f"  patch_snippet: {str(trace_fields.get('patch_snippet') or '')[:500]}\n"
                f"  test_output_snippet: {str(trace_fields.get('test_output_snippet') or '')[:500]}\n"
            )
    else:
        failures_text += "none\n"
    failures_text += "\n"

    successes_text = "## Protected Successes From Current Mini-Batch (do not break these behaviors)\n"
    if capped_successes:
        for i, case in enumerate(capped_successes, 1):
            pid = _case_problem_id(case)
            try:
                ratio = float(case.get("test_pass_ratio", 1.0) or 1.0)
            except Exception:
                ratio = 1.0
            patch_snippet = str(case.get("generated_code") or "")[:400]
            passing_tests = list(case.get("passing_tests") or [])[:10]
            successes_text += (
                f"[success_{i:02d}] prob={pid} "
                f"pass_ratio={_fmt_ratio(ratio)}, tokens={case.get('tokens')}, "
                f"runtime={_fmt_runtime(case.get('runtime_s'))}, "
                f"passing_tests={passing_tests}\n"
            )
            if patch_snippet:
                successes_text += f"  successful_patch_snippet: {patch_snippet}\n"
    else:
        successes_text += "none\n"
    successes_text += "\n"

    change_log_text = "## Change Ledger\n"
    consecutive_rejected_same_reason = 0
    last_rejected_reason: Optional[str] = None
    last_rejected_broken: list = []
    if change_ledger:
        change_log_text += (
            "IMPORTANT: rows below marked accepted=False were tried and REJECTED. "
            "Do not propose an instruction with the same wording, role, or workflow as any "
            "rejected row -- it did not work. If a row lists broken_problem_ids, your new "
            "proposal MUST NOT change agent behavior in a way that would again break those "
            "specific problems.\n"
        )
        for row in change_ledger:
            cand_txt = _candidate_summary_text(row.get("target_value"))
            broken_ids = list(row.get("broken_problem_ids") or [])
            broken_txt = f" broken_problem_ids={broken_ids}" if broken_ids else ""
            change_log_text += (
                f"  round={row.get('round')} accepted={row.get('accepted')} "
                f"reason={row.get('mini_reason') or row.get('gate_reason') or 'n/a'} "
                f"mini_batch_mean_test_pass_ratio={_fmt_ratio(row.get('mini_ratio'))} "
                f"validation_batch_mean_test_pass_ratio={_fmt_ratio(row.get('gate_ratio'))} "
                f"extra_solved_count={row.get('extra_solved')}"
                f"{broken_txt} "
                f"{cand_txt}\n"
            )
        # Detect a stuck loop: the tail of this round's ledger keeps getting
        # rejected for the identical reason, which means earlier reflection
        # calls already tried to fix this and failed -- repeating the same
        # generic reword wastes a full reflect+eval call for zero progress.
        for row in reversed(change_ledger):
            if row.get("accepted"):
                break
            reason = row.get("mini_reason") or row.get("gate_reason")
            if last_rejected_reason is None:
                last_rejected_reason = reason
                last_rejected_broken = list(row.get("broken_problem_ids") or [])
            if reason != last_rejected_reason:
                break
            consecutive_rejected_same_reason += 1
    else:
        change_log_text += "none\n"
    change_log_text += "\n"

    if consecutive_rejected_same_reason >= 2:
        broken_txt = f" specifically problem(s) {last_rejected_broken}" if last_rejected_broken else ""
        change_log_text += (
            "## Stuck-Loop Warning\n"
            f"Your last {consecutive_rejected_same_reason} proposals for this target were ALL rejected "
            f"for the same reason ({last_rejected_reason}), breaking{broken_txt}. "
            "Repeating similar wording will be rejected again and wastes a real evaluation. "
            "You MUST do ONE of the following, and it must be a genuinely different change from "
            "everything in the Change Ledger above:\n"
            "  (a) propose a materially different repair strategy (not a reworded synonym of a "
            "rejected row) that explicitly avoids touching the behavior needed by the broken "
            "problem(s) above, or\n"
            "  (b) leave the instruction unchanged and only adjust sampling (temperature/top_p/"
            "frequency_penalty), or\n"
            "  (c) explicitly state in your response that no safe improving change is available "
            "this round.\n"
            "Returning text nearly identical to a rejected row above is not a valid response.\n\n"
        )

    pareto_front_text = "## Current Pareto Front\n"
    if current_pareto_front:
        for i, row in enumerate(current_pareto_front, 1):
            cand_txt = _candidate_summary_text(row.get("target_value"))
            pareto_front_text += (
                f"  {i}. pareto_primary_pass_ratio={_fmt_ratio(row.get('score'))} "
                f"pareto_token_cost={row.get('cost')} "
                f"validation_batch_mean_test_pass_ratio={_fmt_ratio(row.get('gate_ratio'))} "
                f"mini_batch_mean_test_pass_ratio={_fmt_ratio(row.get('mini_ratio'))} "
                f"{cand_txt}\n"
            )
    else:
        pareto_front_text += "none\n"
    pareto_front_text += "\n"

    group_type_label = str(problem_type or "unknown")
    if _agent_repair_mode() and group_type_label in {"functional", "all", "unknown"}:
        group_type_label = "single SWE-bench patch-repair bucket"

    if _mini_swe_mode():
        _expert_system_msg = (
            "mini-SWE-agent SWE-bench repair pipeline: inspect a checked-out repository "
            "through shell commands, edit files, run targeted checks, and submit a patch."
        )
        _format_block_note = "repository issue statement + interactive shell/repository context"
        fixed_template_tail = (
            "mini-SWE-agent's tool protocol is fixed. The editable prompt is a structured "
            "COMPAS guidance overlay prepended to the agent system prompt when non-empty. "
            "The model must act as an interactive repository repair agent, not as a standalone code generator.\n\n"
        )
    elif _agentless_mode():
        _expert_system_msg = (
            "Agentless SWE-bench repair pipeline: localize files and edit locations, "
            "generate repository patches, rerank patches, then run SWE-bench tests."
        )
        _format_block_note = "repository issue statement + localized source context + patch output contract"
        fixed_template_tail = (
            "Agentless localization/repair prompts are fixed except that {instruction} "
            "is prepended when non-empty. The same instruction is shared by localization "
            "and repair, so it must help the model select relevant files/edit locations "
            "and then output repository patches, not standalone Python functions.\n\n"
        )
    else:
        _expert_system_msg = (
            "You are an expert Python programmer. You will be given a question "
            "(problem specification) and will generate a correct Python program that "
            "matches the specification and passes all tests. "
            "You will NOT return anything except for the program."
        )
        _format_block_note = (
            "(functional problems) starter code block  OR  (stdin problems) read-from-stdin instruction"
        )
        fixed_template_tail = (
            "Do not include any explanation, only return code in the code block, and nothing else. "
            "Don't import or use any external libraries, everything you need is already imported.\n\n"
        )
    instruction_scope = "[fixed]" if fix_instruction else "[editable]"
    sampling_scope = "[fixed]" if fix_sampling else "[editable]"
    group_context_line = (
        f"Target group: SWE-bench difficulty={difficulty_group or 'unknown'}, "
        f"task type={group_type_label}."
        if _agent_repair_mode()
        else f"Target group: difficulty={difficulty_group or 'unknown'}, type={problem_type or 'unknown'}."
    )

    snapshot_text = (
        "## Current Candidate To Optimize\n"
        f"{instruction_scope} instruction:\n"
        f"{normalized_current['instruction']}\n\n"
        f"{sampling_scope} sampling:\n"
        f"temperature={cur_t}, top_p={cur_p}, frequency_penalty={cur_f}\n\n"
        "## Fixed Codegen System Prompt\n"
        f"{_expert_system_msg}\n\n"
        "## Fixed Codegen User Message Template\n"
        "{instruction}\n\n"
        "Problem:\n"
        "<problem text>\n\n"
        f"<{_format_block_note}>\n"
        f"{fixed_template_tail}"
    )

    if fix_instruction:
        rewrite_rule = "- Keep instruction exactly unchanged; optimize sampling only"
    elif _mini_swe_mode():
        rewrite_rule = (
            "- Rewrite structured_prompt as a full replacement COMPAS guidance overlay for mini-SWE-agent; "
            "if you cannot produce valid structured_prompt, use instruction as a flat fallback"
        )
    elif _agentless_mode():
        rewrite_rule = "- Rewrite instruction as a full replacement prefix shared by Agentless localization and repair; empty string means default Agentless"
    else:
        rewrite_rule = "- Rewrite instruction as a full replacement value (not a diff)"
    sampling_rule = (
        "- Keep temperature, top_p, and frequency_penalty exactly unchanged; optimize instruction only"
        if fix_sampling
        else "- You may update sampling values"
    )
    if _mini_swe_mode():
        if fix_instruction and fix_sampling:
            fixed_prompt_rule = "- Do not rewrite mini-SWE-agent tool protocol/system scaffold; all editable fields are fixed"
        elif fix_instruction:
            fixed_prompt_rule = "- Do not rewrite mini-SWE-agent tool protocol or instruction; only tune sampling"
        elif fix_sampling:
            fixed_prompt_rule = "- Do not rewrite mini-SWE-agent tool protocol or sampling; only tune the structured prompt overlay"
        else:
            fixed_prompt_rule = "- Do not rewrite mini-SWE-agent tool protocol; only tune the structured prompt overlay and sampling"
    elif _agentless_mode():
        if fix_instruction and fix_sampling:
            fixed_prompt_rule = "- Do not rewrite Agentless localization/repair/rerank code; all editable fields are fixed"
        elif fix_instruction:
            fixed_prompt_rule = "- Do not rewrite Agentless localization/repair/rerank code or instruction; only tune sampling"
        elif fix_sampling:
            fixed_prompt_rule = "- Do not rewrite Agentless localization/repair/rerank code or sampling; only tune the optional prefix"
        else:
            fixed_prompt_rule = "- Do not rewrite Agentless localization/repair/rerank code; only tune the optional prefix and sampling"
    else:
        fixed_prompt_rule = "- Do not rewrite the fixed codegen system prompt or fixed user-message template"
    mini_structured_schema_text = ""
    if _mini_swe_mode():
        mini_structured_schema_text = (
            "## mini-SWE structured_prompt schema\n"
            "When optimizing mini-SWE-agent, prefer this object over flat instruction:\n"
            "{\"system_prefix\":\"...\","
            "\"workflow_strategy\":\"...\","
            "\"localization_instruction\":\"...\","
            "\"edit_instruction\":\"...\","
            "\"test_instruction\":\"...\","
            "\"failure_recovery_instruction\":\"...\","
            "\"submission_instruction\":\"...\"}\n"
            "- Each field must be short, concrete, and safe for an interactive shell repair agent\n"
            "- Do not modify tests, configs, tool protocol, PR description, or patch submission command\n"
            "- Do not ask for standalone Python code or patch-only output\n\n"
        )
    output_format_text = (
        "{\"structured_prompt\": {\"system_prefix\": \"...\", \"workflow_strategy\": \"...\", "
        "\"localization_instruction\": \"...\", \"edit_instruction\": \"...\", "
        "\"test_instruction\": \"...\", \"failure_recovery_instruction\": \"...\", "
        "\"submission_instruction\": \"...\"}, "
        "\"instruction\": \"optional flat fallback\", "
        "\"temperature\": <float>, \"top_p\": <float>, \"frequency_penalty\": <float>}"
        if _mini_swe_mode()
        else "{\"instruction\": \"...\", \"temperature\": <float>, \"top_p\": <float>, \"frequency_penalty\": <float>}"
    )
    if fix_sampling:
        sampling_change_guidance = (
            "- Sampling is fixed for this run. Do not change temperature, top_p, or frequency_penalty.\n"
        )
    elif _mini_swe_ds_thinking_mode():
        sampling_change_guidance = (
            "- DeepSeek thinking mode is active, so sampling changes are treated as ineffective/read-only; "
            "optimize the prompt instead.\n"
        )
    elif _agent_repair_mode():
        sampling_change_guidance = (
            "- Sampling is editable for this no-thinking/non-reasoning agent run. "
            "If prompt-only candidates repeatedly fix mini but fail gate, or repeatedly keep mini/gate at 0, "
            "try a real sampling change as part of the next candidate.\n"
            "- For bad_patch failures, try more conservative sampling such as lower temperature/top_p "
            "when patches are unstable or over-broad; try slightly more exploratory sampling only for repeated no-patch or stuck behavior.\n"
            "- Do not keep returning the current sampling values unless the evidence explicitly says prompt-only is enough.\n"
        )
    else:
        sampling_change_guidance = "- Sampling is editable; tune it when evidence supports a different exploration/precision tradeoff.\n"

    task_instruction = (
        "## Optimization Task\n"
        f"{group_context_line}\n"
        f"{difficulty_policy.reflection_text if difficulty_policy else ''}"
        f"{_reflection_style_text()}"
        "Propose the next candidate for this group.\n\n"
        "## Evaluation Context\n"
        "- Current Mini-Batch Failures above are from current mini-batch evaluation with the current candidate\n"
        "- History rows are from a separate history-pack test set (same group, different problem pool)\n"
        "- Compare mean_test_pass_ratio, n_problems, cost_usd, tokens_in/tokens_out/tokens, and mean_runtime_s across both sources\n"
        "- Reuse history instruction/sampling only when they outperform current mini-batch evidence for this group\n"
        "- Pareto and trajectory data are prior evaluated candidates for this group\n\n"
        "## Rules\n"
        f"{rewrite_rule}\n"
        f"{sampling_rule}\n"
        f"{fixed_prompt_rule}\n\n"
        "Sampling-change rule for SWE-bench agents:\n"
        f"{sampling_change_guidance}"
        "- If you change sampling, state the failure reason in the prompt/config rationale by encoding the behavior change in the instruction itself.\n\n"
        f"Allowed temperature values: {TEMPERATURE_VALUES}\n"
        f"Allowed top_p values: {TOP_P_VALUES}\n"
        f"Allowed frequency_penalty values: {FREQUENCY_PENALTY_VALUES}\n"
        "Choose values from these lists exactly. If omitted or invalid, current value is kept.\n\n"
        f"{mini_structured_schema_text}"
        "## Requirements\n"
        "- Ground changes in evidence from failure examples, history, Pareto, and trajectory\n"
        "- If failures include named tests or patch snippets, include a specific behavior rule derived from those tests/diffs\n"
        "- For bad_patch failures, the prompt must include a reusable repair behavior derived from the failing test, patch, assertion, or repository component; do not just copy exact training file paths/functions/tests\n"
        "- Do not overfit the prompt to current mini-batch examples: avoid listing many concrete task-specific file names, function names, test names, or issue IDs\n"
        "- Say what the previous agent behavior likely got wrong, and what the next agent should do differently\n"
        "- The instruction must explain the concrete repair behavior being optimized, not just restate a workflow\n"
        "- Explicitly avoid breaking the protected success examples when the difficulty policy requires it\n"
        "- Avoid repeating only generic workflow guidance; generic workflow without failure-specific behavior is a bad candidate\n"
        "- Keep updates generalizable to this group, not just this mini-batch\n"
        "- Keep the instruction under 1600 characters\n"
        "- Return a concrete changed instruction; empty or unchanged instruction is not useful\n"
        "- State the repair behavior change in the instruction itself, not only in hidden reasoning\n"
        "- When pass/failing-test quality is tied, prefer lower cost_usd when available; otherwise prefer fewer raw tokens/runtime. Always keep raw token consumption visible because model prices can change.\n"
        "- For SWE-bench/Agentless/mini-SWE-agent, never ask for a standalone Python function\n"
        "- For Agentless, never use a shared instruction that says localization should output only a patch\n"
        "- Provide complete JSON fields\n\n"
        "## Reference Templates\n\n"
        f"{_template_menu_text()}\n\n"
        "## Output Format (JSON only)\n"
        f"{output_format_text}"
    )

    selected_static_history, static_history_selection = _select_static_history_records(
        list(static_history_records or []),
        current_failures=capped_failures,
        dominant_failure=str(pattern_debug.get("dominant_failure") or "unknown"),
        difficulty_group=difficulty_group,
    )
    static_history_cards = [_history_card_summary(row) for row in selected_static_history]
    repair_pattern_counts = Counter(
        str(row.get("repair_pattern") or "").strip()
        for row in selected_static_history
        if str(row.get("repair_pattern") or "").strip()
    )
    easy_pattern_counts = Counter(
        pattern
        for row in selected_static_history
        for pattern in (row.get("easy_patterns") or [])
        if str(pattern).strip()
    )
    pattern_focus_bits: list[str] = []
    if repair_pattern_counts:
        pattern_focus_bits.append(f"repair_patterns={dict(repair_pattern_counts.most_common(8))}")
    if easy_pattern_counts:
        pattern_focus_bits.append(f"easy_patterns={dict(easy_pattern_counts.most_common(8))}")
    required_pattern_labels = _required_pattern_labels_for_reflection(
        difficulty_group,
        easy_pattern_counts,
        repair_pattern_counts,
    )
    known_good_candidates = _successful_historical_candidates(
        static_history_records or [], top_n=3, allowed_problem_ids=allowed_problem_ids
    )
    known_good_text = ""
    if known_good_candidates:
        known_good_text = (
            "## Known Successful Candidates (real prior configs confirmed to solve "
            "real problems in this group -- reuse one of these verbatim, or refine "
            "the best-covering one, instead of inventing something untested)\n"
        )
        for i, kg in enumerate(known_good_candidates, 1):
            c = kg["candidate"]
            instr_preview = str(c.get("instruction") or "")[:1500]
            known_good_text += (
                f"[Known-good {i}] solved {kg['n_solved']} problem(s) "
                f"{kg['problem_ids']}: temperature={c.get('temperature')} "
                f"top_p={c.get('top_p')} frequency_penalty={c.get('frequency_penalty')}\n"
                f"  instruction: {instr_preview}\n"
            )
        known_good_text += "\n"

    static_history_text = "## History Summary\n"
    static_history_text += (
        f"context: difficulty={difficulty_group or 'unknown'}, type={group_type_label}, "
        f"available_rows={static_history_selection.get('available', 0)}, "
        f"selected_cards={static_history_selection.get('selected', 0)}/"
        f"{static_history_selection.get('max', 0)}, "
        f"roles={static_history_selection.get('roles', {})}, "
        f"failure_buckets={static_history_selection.get('buckets', {})}\n"
    )
    if pattern_focus_bits:
        static_history_text += (
            "pattern_focus: "
            + "; ".join(pattern_focus_bits)
            + "\n"
            "Use pattern_focus to choose one concrete reusable repair behavior. "
            "Do not return a generic workflow-only prompt when a pattern label is available.\n"
        )
    if required_pattern_labels:
        static_history_text += (
            "required_pattern_behavior: "
            + ", ".join(required_pattern_labels)
            + "\n"
            "The returned instruction must name behavior from these required patterns. "
            "A generic workflow or a different pattern is invalid.\n"
        )
    static_history_text += (
        "Use these selected cards as supporting evidence only. Current mini-batch failures "
        "are the primary signal. Prefer cards that explain repeated failures, fixed failures, "
        "or protected behaviors not to break.\n\n"
    )
    static_history_text += "## Selected Feedback Signals From History\n"
    if selected_static_history:
        instruction_seen: dict[str, int] = {}
        fallback_instruction_idx: Optional[int] = None
        for i, case in enumerate(selected_static_history, 1):
            raw_instr = _history_instruction(case)
            if raw_instr:
                if raw_instr in instruction_seen:
                    instr_text = f"[same as #{instruction_seen[raw_instr]}]"
                else:
                    instruction_seen[raw_instr] = i
                    fallback_instruction_idx = i
                    instr_text = raw_instr
            else:
                if fallback_instruction_idx is not None:
                    instr_text = f"[same as #{fallback_instruction_idx}]"
                else:
                    instr_text = "[missing]"
            is_aggregate = bool(case.get("aggregate_over_group")) or (case.get("n_unique_problems") is not None)
            role = str(case.get("_history_role") or "history")
            bucket = str(case.get("_history_bucket") or _record_failure_bucket_signal(case))
            reason = str(case.get("_history_selection_reason") or "")
            diagnostic_role = str(case.get("diagnostic_role") or "").strip()
            repair_pattern = str(case.get("repair_pattern") or "").strip()
            easy_patterns = [str(p) for p in (case.get("easy_patterns") or []) if str(p).strip()]
            source_kind = str(case.get("source_kind") or "").strip()
            failing_tests = list(case.get("failing_tests") or [])[:5]
            passing_tests = list(case.get("passing_tests") or [])[:5]
            failed_cases = []
            for fc in list(case.get("failed_cases") or [])[:3]:
                if not isinstance(fc, dict):
                    continue
                failed_cases.append({
                    "idx": fc.get("fail_case_idx"),
                    "expected": str(fc.get("expected_snippet") or "")[:100],
                    "got": str(fc.get("predicted_snippet") or "")[:100],
                    "exc": str(fc.get("exception_msg") or "")[:100],
                })
            patch_snippet = str(case.get("generated_code") or "")[:500]
            test_output = _clean_reflection_test_output(case.get("test_output_snippet"), 500)
            expected = str(case.get("expected_snippet") or "")[:180]
            got = str(case.get("predicted_snippet") or "")[:180]
            sampling_text = _history_sampling_text(case)
            if is_aggregate:
                pass_ratio = case.get("pass_rate_unique_problem", case.get("test_pass_ratio"))
                avg_tokens = case.get("avg_tokens_unique_problem", case.get("tokens"))
                avg_runtime = case.get("avg_runtime_unique_problem", case.get("runtime_s"))
                n_unique = case.get("n_unique_problems")
                static_history_text += (
                    f"\n[History #{i}] role={role}, bucket={bucket}, "
                    f"selection_reason='{reason}', "
                    f"mean_test_pass_ratio={_fmt_ratio(pass_ratio)}, "
                    f"n_problems={n_unique}, "
                    f"n_unique_problems={n_unique}, "
                    "n_failed=n/a, "
                    "n_success=n/a, "
                    f"mean_tokens={avg_tokens}, "
                    f"mean_runtime_s={_fmt_runtime(avg_runtime)}\n"
                    f"{sampling_text}\n"
                    f"Instruction: {instr_text}\n"
                )
            else:
                try:
                    row_ratio = float(case.get("test_pass_ratio", 0.0) or 0.0)
                except Exception:
                    row_ratio = 0.0
                static_history_text += (
                    f"\n[History #{i}] role={role}, bucket={bucket}, "
                    f"selection_reason='{reason}', "
                    f"mean_test_pass_ratio={_fmt_ratio(case.get('test_pass_ratio'))}, "
                    "n_problems=1, "
                    "n_unique_problems=1, "
                    f"n_failed={0 if row_ratio >= 0.999 else 1}, "
                    f"n_success={1 if row_ratio >= 0.999 else 0}, "
                    f"mean_tokens={case.get('tokens')}, "
                    f"mean_runtime_s={_fmt_runtime(case.get('runtime_s'))} "
                    f"error='{str(case.get('error_msg') or '')[:140]}'\n"
                    f"problem_id={str(case.get('problem_id') or '')[:120]}\n"
                )
                static_history_text += (
                    f"{sampling_text}\n"
                    f"Instruction: {instr_text}\n"
                )
            if diagnostic_role or repair_pattern or source_kind:
                static_history_text += (
                    "diagnostic_context="
                    f"role='{diagnostic_role or 'n/a'}', "
                    f"source='{source_kind or 'n/a'}', "
                    f"repair_pattern='{repair_pattern or 'n/a'}'\n"
                )
            if easy_patterns:
                static_history_text += f"easy_patterns={easy_patterns[:5]}\n"
            if failing_tests:
                static_history_text += f"failing_tests={failing_tests}\n"
            if passing_tests:
                static_history_text += f"protected_passing_tests={passing_tests}\n"
            if failed_cases:
                static_history_text += f"failed_cases_top3={failed_cases}\n"
            if expected or got:
                static_history_text += f"expected='{expected}' got='{got}'\n"
            if patch_snippet:
                static_history_text += f"patch_snippet={patch_snippet}\n"
            if test_output:
                static_history_text += f"test_output_snippet={test_output}\n"
    else:
        static_history_text += "none\n"
    static_history_text += "\n"

    # Difficulty-specific failure landscape: aggregate over the FULL history
    # pool for this difficulty group (training/filter/test evidence merged
    # into the history pack), not just the ~6-10 cards selected above. Easy/
    # Medium/Hard genuinely differ in what fails and how often -- reflection
    # should be told the real distribution for the group it is tuning, not
    # be given a one-size-fits-all prompt.
    difficulty_landscape_text = ""
    all_history_rows = [r for r in (static_history_records or []) if isinstance(r, dict)]
    if all_history_rows:
        full_bucket_counts: Counter = Counter()
        full_pattern_counts: Counter = Counter()
        for row in all_history_rows:
            full_bucket_counts[_record_failure_bucket_signal(row)] += 1
            for pat in (row.get("easy_patterns") or []):
                full_pattern_counts[str(pat)] += 1
            rp = row.get("repair_pattern")
            if rp:
                full_pattern_counts[str(rp)] += 1
        total_rows = len(all_history_rows)
        bucket_summary = ", ".join(
            f"{bucket}={count}/{total_rows} ({count * 100 // max(1, total_rows)}%)"
            for bucket, count in full_bucket_counts.most_common()
        )
        difficulty_landscape_text = (
            f"## Difficulty-Specific Failure Landscape ({difficulty_group or 'unknown'}, "
            f"n={total_rows} historical records from training/filter/test evidence)\n"
            f"failure_bucket_distribution: {bucket_summary}\n"
        )
        if full_pattern_counts:
            top_patterns = ", ".join(f"{p}={c}" for p, c in full_pattern_counts.most_common(8))
            difficulty_landscape_text += f"recurring_repair_patterns: {top_patterns}\n"
        difficulty_landscape_text += (
            "This distribution is specific to this difficulty group -- do not assume "
            "another group's failure mix applies here.\n\n"
        )

    n_fail_raw = len(capped_failures)
    n_fail_unique = len(failure_rows)
    n_fail_with_trace = len([row for row in failure_rows if row.get("trace_kind") == "trace_available"])
    n_repeated_collapsed = max(0, n_fail_raw - n_fail_unique)

    user_content = (
        f"{snapshot_text}"
        f"{difficulty_landscape_text}"
        f"{known_good_text}"
        f"{static_history_text}"
        f"{change_log_text}"
        f"{pareto_front_text}"
        f"{failures_text}"
        f"{successes_text}"
        f"{task_instruction}"
    )

    model_guidance = ""
    if "model_id" in current_candidate:
        model_guidance = (
            f"Current model_id is {current_candidate['model_id']}. Allowed models are {JOINT_MODEL_POOL}. "
            "Choose one complete candidate. You may change the model, instruction and decoding "
            "together. Include model_id in the JSON response."
        )
        user_content += "\n" + model_guidance
    messages = [
        {"role": "system", "content": _reflection_system_prompt() + model_guidance},
        {"role": "user", "content": user_content},
    ]

    # Temporarily raise backend token cap so reflection responses are not truncated.
    # The code-generation backend defaults to 2000 tokens (FIXED_GEN_PARAMS), which
    # is far too short for a structured reflection response with JSON output.
    _orig_cap = getattr(backend, "_max_completion_tokens", None)
    if _orig_cap is not None and _orig_cap < 8192:
        backend._max_completion_tokens = 8192

    tokens_used = 0
    time_s = 0.0
    called_backend = False
    raw_text = ""
    parsed: dict = {}
    parse_error: Optional[str] = "no_attempt_succeeded"
    new_candidate = dict(current_candidate)
    reflection_rejected_for_missing_evidence = False
    instruction_debug: dict = {}
    rejection_errors: list = []
    retry_messages = list(messages)
    last_exc: Optional[Exception] = None

    try:
        for validation_attempt in range(_REFLECT_VALIDATION_RETRIES + 1):
            last_exc = None
            result = None
            for attempt in range(_REFLECT_MAX_RETRIES + 1):
                try:
                    result = backend.call(retry_messages, _REFLECT_SAMPLING)
                    last_exc = None
                    break
                except Exception as e:
                    last_exc = e
                    if attempt < _REFLECT_MAX_RETRIES:
                        print(
                            f"  [Phase2-joint] reflect_v3_joint retry {attempt + 1}/{_REFLECT_MAX_RETRIES}"
                            f" target={target_label}: {e}",
                            flush=True,
                        )
                        time.sleep(_REFLECT_RETRY_BACKOFF_S)
            if last_exc is not None:
                print(f"  [Phase2-joint] reflect_v3_joint error: {last_exc}", flush=True)
                break  # backend itself is unreachable; no point regenerating

            raw_text = result.text.strip()
            tokens_used += int(getattr(result, "tokens_in", 0) or 0) + int(
                getattr(result, "tokens_out", 0) or 0
            )
            time_s += float(getattr(result, "time_s", 0.0) or 0.0)
            called_backend = True

            # ── Parse JSON output (strip markdown fences if present) ────────
            cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text)
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()
            try:
                parsed = json.loads(cleaned)
                parse_error = None
            except Exception:
                parse_error = "direct_json_parse_failed"
                extracted = _extract_first_json_object(cleaned)
                if extracted is not None:
                    parsed = extracted
                    parse_error = None
                else:
                    parse_error = "no_json_object_found"
                    parsed = {}
            if parse_error is None and not isinstance(parsed, dict):
                parse_error = "json_not_object"
                parsed = {}

            if "model_id" in current_candidate and parsed.get("model_id") not in JOINT_MODEL_POOL:
                parse_error = "model_id_missing_or_outside_pool"
            if parse_error is not None:
                if validation_attempt < _REFLECT_VALIDATION_RETRIES:
                    print(
                        f"  [Phase2-joint] reflect_v3_joint regenerate "
                        f"{validation_attempt + 1}/{_REFLECT_VALIDATION_RETRIES} "
                        f"target={target_label}: {parse_error}",
                        flush=True,
                    )
                    retry_messages = list(messages) + [
                        {"role": "assistant", "content": raw_text[:2000]},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous reply was not valid JSON ({parse_error}). "
                                "Reply again with ONLY a single valid JSON object, no "
                                "markdown fences, no extra commentary."
                            ),
                        },
                    ]
                    continue
                print(
                    f"  [Phase2-joint] reflect_v3_joint no JSON found after retries; "
                    f"raw={raw_text[:200]}",
                    flush=True,
                )
                break

            # ── Build candidate from this attempt's parsed output ───────────
            new_candidate = dict(current_candidate)
            if "model_id" in current_candidate:
                new_candidate["model_id"] = parsed["model_id"]
            reflected_instruction, instruction_debug = _coerce_instruction_from_reflection(
                parsed,
                current_candidate,
                fix_instruction=fix_instruction,
                require_evidence_link=require_bad_patch_evidence_link,
                evidence_terms=bad_patch_evidence_terms,
                difficulty_group=difficulty_group,
                required_pattern_labels=required_pattern_labels,
            )
            rejection_errors = list(instruction_debug.get("structured_prompt_errors") or []) + list(
                instruction_debug.get("flat_instruction_errors") or []
            )
            reflection_rejected_for_missing_evidence = bool(
                require_bad_patch_evidence_link
                and any(
                    str(error).startswith(("missing_failure_evidence_link", "missing_reusable_failure_behavior", "overfit_task_specific_evidence"))
                    or str(error).startswith("missing_required_pattern_behavior")
                    or str(error).startswith("easy_display_rendering_conflicts_with_parser_edge_case")
                    for error in rejection_errors
                )
            )
            if reflected_instruction is not None:
                new_candidate["instruction"] = reflected_instruction
            new_candidate.update(_normalize_instruction(new_candidate))
            new_candidate = _enforce_instruction_budget(new_candidate)

            if reflection_rejected_for_missing_evidence:
                if validation_attempt < _REFLECT_VALIDATION_RETRIES:
                    print(
                        f"  [Phase2-joint] reflect_v3_joint regenerate "
                        f"{validation_attempt + 1}/{_REFLECT_VALIDATION_RETRIES} "
                        f"target={target_label}: rejected_for_missing_evidence "
                        f"errors={rejection_errors[:3]}",
                        flush=True,
                    )
                    retry_messages = list(messages) + [
                        {"role": "assistant", "content": raw_text[:2000]},
                        {
                            "role": "user",
                            "content": (
                                "Your proposed instruction was rejected: "
                                f"{'; '.join(str(e) for e in rejection_errors[:3])}. "
                                "Regenerate the JSON object fixing exactly this problem: "
                                "cite the concrete failure evidence and state one reusable "
                                "failure-pattern rule, not a generic workflow description."
                            ),
                        },
                    ]
                    continue
                print(
                    f"  [Phase2-joint] reflect_v3_joint still rejected after retries "
                    f"target={target_label}: errors={rejection_errors[:3]}",
                    flush=True,
                )
                break

            break  # valid, accepted candidate text
    except Exception as e:
        print(f"  [Phase2-joint] reflect_v3_joint error: {e}", flush=True)
        last_exc = e
    finally:
        if _orig_cap is not None:
            backend._max_completion_tokens = _orig_cap

    if last_exc is not None and not called_backend:
        return (
            dict(fallback_candidate) if fallback_candidate else dict(current_candidate),
            0,
            0.0,
            False,
            {"target": target_label, "error": str(last_exc)},
        )

    used_fallback_candidate = False
    reused_external_fallback = False
    if parse_error is not None or reflection_rejected_for_missing_evidence:
        # Exhausted every regeneration attempt: reuse the best candidate the
        # search has actually seen work, instead of reverting to the frozen
        # parent/default -- never waste this round by rerunning the default.
        # This candidate is final either way (reused-best or current_candidate),
        # so the sampling-coercion block below must not overlay it with values
        # derived from the rejected/unparseable `parsed` output.
        new_candidate = dict(fallback_candidate) if fallback_candidate else dict(current_candidate)
        used_fallback_candidate = True
        reused_external_fallback = bool(fallback_candidate)

    sampling_values, default_filled_fields, invalid_sampling_fields = _coerce_joint_sampling_fields(parsed, current_candidate)
    sampling_forced_current_fields: list[str] = []
    if (
        _mini_swe_mode()
        and _agent_repair_mode()
        and pattern_debug.get("dominant_failure") == "bad_patch"
        and not fix_sampling
        and _mini_swe_ds_thinking_mode()
        and os.environ.get("COMPAS_PHASE2_ALLOW_BAD_PATCH_SAMPLING_CHANGE", "0") != "1"
    ):
        for key in ("temperature", "top_p", "frequency_penalty"):
            if float(sampling_values.get(key, current_candidate.get(key, 0.0)) or 0.0) != float(
                current_candidate.get(key, sampling_values.get(key, 0.0)) or 0.0
            ):
                sampling_forced_current_fields.append(key)
            sampling_values[key] = current_candidate.get(key, sampling_values.get(key))
    if not fix_sampling and not used_fallback_candidate:
        new_candidate.update(sampling_values)
    rescue_applied = False
    stalled_rescue_applied = False
    stalled_rescue_fields: list[str] = []
    if pattern_debug.get("dominant_failure") == "no_patch" and not used_fallback_candidate:
        before_rescue = dict(new_candidate)
        # Agent/difficulty-policy search (_agent_repair_mode) must always force a
        # genuinely different candidate when reflection stalls -- letting a no-op
        # candidate reach the GEPA engine causes it to silently discard the whole
        # iteration ("Reflective mutation did not propose a new candidate"),
        # wasting a full reflect+eval call with zero search progress. Only the
        # explicit non-agent COMPAS_PHASE2_STRICT_REFLECTION=1 opt-in still skips
        # the rescue, to preserve prior behavior there.
        if (
            strict_reflection
            and not _agent_repair_mode()
            and not _candidate_changed(new_candidate, current_candidate)
        ):
            rescue_applied = False
        else:
            new_candidate, rescue_applied = _apply_no_patch_rescue_candidate(
                new_candidate,
                current_candidate,
                fix_instruction=fix_instruction,
                fix_sampling=fix_sampling,
            )
        if rescue_applied:
            print(
                "  [Phase2-joint] applied no_patch rescue candidate "
                f"(backend={_agent_backend_mode()})",
                flush=True,
            )
            parsed = dict(parsed)
            parsed["compas_rescue_applied"] = "no_patch"
            parsed["compas_rescue_before"] = before_rescue

    before_stalled_rescue = dict(new_candidate)
    if used_fallback_candidate or reflection_rejected_for_missing_evidence:
        stalled_rescue_applied = False
        stalled_rescue_fields = []
    elif (
        strict_reflection
        and not _agent_repair_mode()
        and not _candidate_changed(new_candidate, current_candidate)
    ):
        stalled_rescue_applied = False
        stalled_rescue_fields = []
    else:
        new_candidate, stalled_rescue_applied, stalled_rescue_fields = _apply_stalled_reflection_candidate(
            new_candidate,
            current_candidate,
            dominant_failure=str(pattern_debug.get("dominant_failure") or "unknown"),
            fix_instruction=fix_instruction,
            fix_sampling=fix_sampling,
        )
    if stalled_rescue_applied:
        print(
            "  [Phase2-joint] applied stalled-reflection rescue candidate "
            f"fields={','.join(stalled_rescue_fields)} backend={_agent_backend_mode()}",
            flush=True,
        )
        parsed = dict(parsed)
        parsed["compas_rescue_applied"] = parsed.get("compas_rescue_applied") or "stalled_reflection"
        parsed["compas_stalled_rescue_applied"] = True
        parsed["compas_stalled_rescue_fields"] = list(stalled_rescue_fields)
        parsed["compas_stalled_rescue_before"] = before_stalled_rescue

    print(
        f"  [Phase2-joint] reflect_v3_joint target={target_label} "
        f"t={new_candidate['temperature']} p={new_candidate['top_p']} "
        f"f={new_candidate['frequency_penalty']}",
        flush=True,
    )
    sys_dbg, sys_clipped = _clip_for_debug(_reflection_system_prompt())
    usr_dbg, usr_clipped = _clip_for_debug(user_content)
    raw_dbg, raw_clipped = _clip_for_debug(raw_text, max_chars=8000)
    debug = {
        "target": target_label,
        "difficulty_group": difficulty_group,
        "problem_type": problem_type,
        "problem_type_display": group_type_label,
        "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
        "request_summary": {
            "failures": len(capped_failures),
            "successes_protected": len(capped_successes),
            "static_history": len(static_history_records or []),
            "static_history_selected": len(selected_static_history),
            "static_history_available": static_history_selection.get("available", 0),
            "static_history_max": static_history_selection.get("max", 0),
            "static_history_roles": static_history_selection.get("roles", {}),
            "static_history_buckets": static_history_selection.get("buckets", {}),
            "prompt_chars": len(user_content),
            "prompt_approx_tokens": int(math.ceil(len(user_content) / 4)),
            "change_ledger": len(change_ledger or []),
            "pareto_front": len(current_pareto_front or []),
            "n_fail_raw": n_fail_raw,
            "n_fail_unique": n_fail_unique,
            "n_fail_with_trace": n_fail_with_trace,
            "n_repeated_collapsed": n_repeated_collapsed,
            "pattern_focus": {
                "repair_patterns": dict(repair_pattern_counts.most_common(8)),
                "easy_patterns": dict(easy_pattern_counts.most_common(8)),
                "required_pattern_labels": list(required_pattern_labels),
            },
        },
        "sampling_fallback": {
            "default_filled_fields": default_filled_fields,
            "invalid_fields": invalid_sampling_fields,
            "forced_current_fields": sampling_forced_current_fields,
            "no_patch_rescue_applied": rescue_applied,
            "stalled_rescue_applied": stalled_rescue_applied,
            "stalled_rescue_fields": stalled_rescue_fields,
            "backend_mode": _agent_backend_mode(),
            "strict_reflection": strict_reflection,
            "strict_no_change_rejected": bool(
                strict_reflection and not _candidate_changed(new_candidate, current_candidate)
            ),
            "missing_evidence_rejected": reflection_rejected_for_missing_evidence,
            "used_fallback_candidate": used_fallback_candidate,
            "reused_external_fallback": reused_external_fallback,
        },
        "instruction_validation": instruction_debug,
        "failure_pattern": pattern_debug,
        "static_history_selection": {
            **static_history_selection,
            "cards": static_history_cards,
        },
        "bad_patch_evidence_terms": bad_patch_evidence_terms,
        "bad_patch_evidence_link_required": require_bad_patch_evidence_link,
        "prompt_input": {
            "system": sys_dbg,
            "system_clipped": sys_clipped,
            "user": usr_dbg,
            "user_clipped": usr_clipped,
        },
        "raw_text": raw_dbg,
        "raw_text_clipped": raw_clipped,
        "parsed": parsed,
        "parse_error": parse_error,
    }
    return new_candidate, tokens_used, time_s, called_backend, debug





# =============================================================================
# COMPAS Joint: Full-prompt + sampling phase-2 search (6 components, jointly evolved)
# =============================================================================


@dataclass
class CompasPhase2Candidate:
    """COMPAS joint phase-2 candidate: single instruction prompt + mutable sampling."""
    prompt: CompasPhase2Prompt
    temperature: float
    top_p: float
    frequency_penalty: float = 0.0

    model_id: Optional[str] = None

    def to_pipeline_config(self, model_id: str) -> PipelineConfig:
        sampling = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
        )
        return PipelineConfig(
            model_id=self.model_id or model_id,
            template_id="phase2",
            strategy_id="single_pass",
            sampling_id=sampling.sampling_id,
            instruction_prefix=self.prompt.to_instruction_prefix(),
        )


def _joint_candidate_signature(cand: CompasPhase2Candidate) -> tuple:
    return (
        *((cand.model_id,) if cand.model_id else ()),
        cand.prompt.to_instruction_prefix().strip(),
        float(cand.temperature),
        float(cand.top_p),
        float(cand.frequency_penalty),
    )


def _update_pareto_joint(
    pareto: list[tuple],
    cand: CompasPhase2Candidate,
    avg_pass: float,
    avg_tokens: float,
) -> list[tuple]:
    """Add joint candidate to Pareto front (maximize pass@1, minimize tokens)."""
    sig = _joint_candidate_signature(cand)
    entry = (cand, avg_pass, avg_tokens, sig)

    deduped: list[tuple] = []
    for ec, ep, ec_t, es in pareto:
        if es != sig:
            deduped.append((ec, ep, ec_t, es))
            continue
        if (ep > avg_pass) or (ep == avg_pass and ec_t <= avg_tokens):
            return pareto
    pareto = deduped

    for _, p, c, _ in pareto:
        if p >= avg_pass and c <= avg_tokens:
            return pareto

    pareto = [
        (ec, ep, ec_t, es)
        for (ec, ep, ec_t, es) in pareto
        if not (avg_pass >= ep and avg_tokens <= ec_t)
    ]
    pareto.append(entry)

    if len(pareto) > _MAX_PARETO_SIZE:
        pareto.sort(key=lambda x: (-x[1], x[2], x[3]))
        pareto = pareto[:_MAX_PARETO_SIZE]

    return pareto


_JOINT_UPDATE_COMPONENTS = (
    "instruction",
    "temperature",
    "top_p",
    "frequency_penalty",
)


def _extract_test_pass_ratio(score: float, trace: Optional[dict]) -> float:
    """Best-effort extraction of testcase pass ratio, with score fallback."""
    if isinstance(trace, dict):
        for key in ("test_pass_ratio", "tests_pass_ratio", "pass_ratio", "testcase_pass_ratio"):
            value = trace.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
    return float(score)


def _extract_runtime_s(trace: Optional[dict]) -> Optional[float]:
    if not isinstance(trace, dict):
        return None
    for key in ("runtime_s", "runtime", "exec_time_s", "wall_time_s"):
        value = trace.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _sanitize_objective_scores(obj: dict, *, problem_id) -> dict:
    """Coerce every value to float before it reaches GEPA's aggregation."""
    clean: dict = {}
    for key, value in obj.items():
        try:
            clean[key] = float(value)
        except (TypeError, ValueError):
            print(
                f"  [Phase2-joint] WARNING: non-numeric objective score "
                f"{key}={value!r} for {problem_id}; using 0.0",
                flush=True,
            )
            clean[key] = 0.0
    return clean


def _sum_eval_cost(eval_batch) -> Optional[float]:
    """Sum optimizer cost from objective_scores without mixing units."""
    if eval_batch is None or not getattr(eval_batch, "objective_scores", None):
        return None
    objs = [obj for obj in (eval_batch.objective_scores or []) if isinstance(obj, dict)]
    if not objs:
        return None
    neg_costs: list[float] = []
    for obj in objs:
        if obj.get("cost_source") != "usd" or obj.get("neg_cost") is None:
            neg_costs = []
            break
        try:
            neg_costs.append(float(obj["neg_cost"]))
        except (TypeError, ValueError):
            neg_costs = []
            break
    if len(neg_costs) == len(objs):
        return float(sum(-v for v in neg_costs))

    total = 0.0
    seen = False
    for obj in objs:
        neg_tokens = obj.get("neg_tokens")
        if neg_tokens is None:
            continue
        try:
            total += -float(neg_tokens)
            seen = True
        except (TypeError, ValueError):
            continue
    return total if seen else None


def _sum_eval_runtime(eval_batch) -> Optional[float]:
    if eval_batch is None:
        return None
    trajectories = list(getattr(eval_batch, "trajectories", None) or [])
    if not trajectories:
        return None
    values = [_extract_runtime_s(trace) for trace in trajectories if isinstance(trace, dict)]
    if len(values) != len(trajectories) or any(value is None for value in values):
        return None
    return float(sum(float(value) for value in values if value is not None))


def _sum_record_tokens(records: list[dict]) -> Optional[float]:
    if not records:
        return None
    if all(isinstance(rec, dict) and rec.get("cost_usd") is not None for rec in records):
        values: list[float] = []
        for rec in records:
            try:
                values.append(float(rec["cost_usd"]))
            except (TypeError, ValueError):
                values = []
                break
        if len(values) == len(records):
            return float(sum(values))
    values = []
    for rec in records:
        tok = rec.get("tokens") if isinstance(rec, dict) else None
        if tok is None:
            return None
        try:
            values.append(float(tok))
        except (TypeError, ValueError):
            return None
    return float(sum(values))


def _sum_record_runtime(records: list[dict]) -> Optional[float]:
    if not records:
        return None
    values = [_record_runtime(record) for record in records if isinstance(record, dict)]
    if len(values) != len(records) or any(value is None for value in values):
        return None
    return float(sum(float(value) for value in values if value is not None))


def _should_update_best_seen(
    had_prior_best_seen: bool,
    recheck_performed: bool,
    mini_new_pass: float,
    best_seen_score_current_batch: float,
) -> bool:
    """Decide whether a new round's candidate should replace the tracked
    best-seen candidate/score.

    Cold start (no prior best-seen at all, including from a resumed
    checkpoint) always initializes from the first candidate seen. Otherwise
    only update when a same-batch recheck was actually PERFORMED (meaning
    new beat the historical best_seen_score enough to be worth rechecking)
    AND it beat that freshly-recomputed same-batch score too.

    Gating on `recheck_performed` (not on `best_seen_score_current_batch >
    -inf`) matters: an earlier version of this fix compared mini_new_pass
    directly against the -inf sentinel used when the recheck is skipped, and
    mini_new_pass > -inf is trivially true -- so it still silently
    overwrote (and lost) a resumed historical best_seen_candidate/score with
    a worse one on every round where the recheck was skipped. Confirmed
    live: a resumed score of 0.556 got clobbered down to 0.250 the very
    next round under that broken version.
    """
    if not had_prior_best_seen:
        return True
    return recheck_performed and mini_new_pass > best_seen_score_current_batch + 1e-9


# Equation (2). Evaluate the acceptance predicate on one batch, including cost and tie checks.
def _score_cost_decision(
    old_score_sum: float,
    new_score_sum: float,
    old_cost_sum: Optional[float],
    new_cost_sum: Optional[float],
    *,
    old_runtime_sum: Optional[float] = None,
    new_runtime_sum: Optional[float] = None,
    extra_solved: Optional[int] = None,
    batch_size: Optional[int] = None,
    min_extra_solved: int = 1,
    old_quality_sum: Optional[float] = None,
    new_quality_sum: Optional[float] = None,
    fixed_previous_failure: bool = False,
    broken_previous_success: int = 0,
    fixed_failing_tests: int = 0,
    new_failing_tests: int = 0,
    accept_tie_if_cost_not_worse: bool = False,
    eps: float = 1e-12,
) -> tuple[bool, str]:
    """Return (accepted, reason) using solved score, SWE-bench quality, and cost.

    For SWE-bench/Agentless, a candidate may first improve the failure mode
    from no patch to a testable patch before it improves resolved count.  Setting
    min_extra_solved=0 disables the hard solved-count gate and allows that
    quality signal to keep promising candidates alive for validation.
    """
    if old_score_sum > new_score_sum + eps:
        return False, "score_drop"
    if new_score_sum > old_score_sum + eps:
        if extra_solved is not None and batch_size is not None and int(min_extra_solved) > 0:
            required = max(int(min_extra_solved), int(math.ceil(max(0.0, float(batch_size)) * 0.10)))
            if int(extra_solved) < required:
                # See the difficulty-policy version of this check: the floor
                # is nearly unsatisfiable on small gate batches even for a
                # real gain once the parent already solves most of the
                # batch. A genuine score gain at no extra cost is still real.
                if (
                    old_cost_sum is not None
                    and new_cost_sum is not None
                    and float(new_cost_sum) <= float(old_cost_sum) + eps
                ):
                    return True, "score_gain_cost_not_worse"
                return False, f"insufficient_extra_solved({int(extra_solved)}<{required})"
        max_ratio = _score_gain_max_cost_ratio()
        if max_ratio > 0 and not _cost_not_much_worse(old_cost_sum, new_cost_sum, ratio=max_ratio):
            return False, f"score_gain_cost_blowup(ratio>{max_ratio:.1f}x)"
        return True, "score_gain"
    broken_previous_success = max(0, int(broken_previous_success or 0))
    if broken_previous_success > 0:
        return False, f"score_tie_broke_previous_success({broken_previous_success})"
    if fixed_previous_failure:
        return True, "score_tie_fixed_previous_failure"
    fixed_failing_tests = max(0, int(fixed_failing_tests or 0))
    new_failing_tests = max(0, int(new_failing_tests or 0))
    if fixed_failing_tests > 0 and fixed_failing_tests > new_failing_tests:
        return True, f"score_tie_fixed_failing_tests({fixed_failing_tests}>{new_failing_tests})"
    if extra_solved is not None and batch_size is not None and int(min_extra_solved) > 0:
        required = max(int(min_extra_solved), int(math.ceil(max(0.0, float(batch_size)) * 0.10)))
        if int(extra_solved) < required:
            return False, f"insufficient_extra_solved({int(extra_solved)}<{required})"
    if old_quality_sum is not None and new_quality_sum is not None:
        if float(new_quality_sum) > float(old_quality_sum) + eps:
            return True, "score_tie_quality_gain"
    accepted, reason = _efficiency_tie_decision(
        old_cost_sum,
        new_cost_sum,
        old_runtime_sum,
        new_runtime_sum,
        accept_equivalent=accept_tie_if_cost_not_worse,
        eps=eps,
    )
    suffix = "_after_mini_gain" if accepted and reason == "equivalent_efficiency" else ""
    return accepted, f"score_tie_{reason}{suffix}"


def _no_patch_rescue_instruction(*, mini_swe: bool) -> str:
    if mini_swe:
        return (
            "Follow a decisive SWE-bench repair workflow. First inspect the issue-relevant files "
            "and symbols with shell commands. Then make the smallest repository edit that directly "
            "addresses the bug. Run a targeted test, import check, or reproduction command when feasible. "
            "Do not stop after analysis, do not only describe the fix, and do not leave without submitting "
            "a patch. If evidence is incomplete, choose the most localized plausible fix and submit it."
        )
    return (
        "Follow Agentless' two-stage SWE-bench workflow. During localization, return the exact "
        "repo-relative file paths, functions/classes, and edit locations most directly tied to the issue; "
        "do not skip location output and do not answer with a patch at the localization stage. During repair, "
        "use those locations to make the smallest valid repository patch in Agentless' requested format. "
        "For the repair stage only, return SEARCH/REPLACE patch blocks with the repo-relative file path, "
        "<<<<<<< SEARCH, =======, and >>>>>>> REPLACE markers exactly. Do not output analysis, reasoning, "
        "bullet lists, markdown explanations, standalone functions, broad rewrites, or unrelated files."
    )


def _failure_rescue_instruction(dominant_failure: str, *, mini_swe: bool) -> str:
    """Return an agent-specific fallback instruction when reflection stalls."""
    failure = str(dominant_failure or "").strip().lower()
    if failure == "no_patch":
        return _no_patch_rescue_instruction(mini_swe=mini_swe)
    if failure == "bad_patch":
        if mini_swe:
            return (
                "Use a test-aware SWE-bench repair workflow. Inspect the issue-relevant code, "
                "read the failing behavior carefully, make the smallest localized edit, and run "
                "one targeted check when feasible. Avoid broad rewrites and do not submit until "
                "the patch directly matches the issue statement."
            )
        return (
            "Use Agentless' localization evidence to make a minimal SWE-bench patch. During "
            "localization, prefer exact repo-relative files and functions/classes tied to the "
            "issue. During repair, change only the localized code needed for the failing behavior "
            "and avoid broad rewrites or unrelated formatting changes."
        )
    if failure == "timeout":
        if mini_swe:
            return (
                "Use a bounded SWE-bench repair workflow. Search the likely file or symbol, inspect "
                "only the most relevant code, make one focused edit, run at most one cheap targeted "
                "check when feasible, then submit. Avoid full test suites, package setup loops, and "
                "extended repository exploration."
            )
        return (
            "Use a bounded Agentless SWE-bench workflow. Prioritize direct file/function "
            "localization, keep the repair context small, and produce one minimal patch rather than "
            "expanding search or retrying many speculative locations."
        )
    if mini_swe:
        return (
            "Follow a concise SWE-bench repair workflow: inspect issue-relevant files, localize the "
            "bug, edit the smallest correct region, run a targeted check if cheap, and submit the "
            "patch through the normal mini-SWE-agent workflow."
        )
    return (
        "Follow a concise Agentless SWE-bench workflow: localize exact files and edit locations, "
        "then generate one minimal repository patch in the expected Agentless format."
    )


def _agentless_stage_unsafe_instruction(instruction: str) -> bool:
    """Detect shared Agentless prefixes that break localization by demanding patch-only output."""
    text = str(instruction or "").strip().lower()
    if not text:
        return True
    patch_only_markers = (
        "output only the patch",
        "return only the patch",
        "only the patch",
        "return only valid search/replace",
        "search/replace patch blocks",
        "do not include explanations, markdown",
        "do not include explanations or markdown",
        "do not add explanations",
    )
    stage_markers = (
        "during localization",
        "localization",
        "repo-relative file",
        "file paths",
        "functions/classes",
        "edit locations",
    )
    return any(marker in text for marker in patch_only_markers) and not any(
        marker in text for marker in stage_markers
    )


def _apply_no_patch_rescue_candidate(
    candidate: dict,
    current_candidate: dict,
    *,
    fix_instruction: bool,
    fix_sampling: bool,
) -> tuple[dict, bool]:
    """Force a meaningful candidate when reflection repeats default no-patch behavior."""
    new_candidate = dict(candidate)
    changed = False
    if not fix_instruction:
        rescue = _no_patch_rescue_instruction(mini_swe=_mini_swe_mode())
        current_instruction = str(new_candidate.get("instruction") or "").strip()
        needs_agentless_stage_rescue = _agentless_mode() and _agentless_stage_unsafe_instruction(
            current_instruction
        )
        if (
            len(current_instruction) < 80
            or current_instruction == str(current_candidate.get("instruction") or "").strip()
            or needs_agentless_stage_rescue
        ):
            new_candidate["instruction"] = rescue
            changed = True
    if not fix_sampling:
        if _mini_swe_mode():
            rescue_sampling = {"temperature": 0.1, "top_p": 0.65, "frequency_penalty": 0.0}
        else:
            rescue_sampling = {"temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}
        for key, value in rescue_sampling.items():
            if float(new_candidate.get(key, current_candidate.get(key, value)) or 0.0) != float(value):
                new_candidate[key] = value
                changed = True
    return new_candidate, changed


def _candidate_changed(candidate: dict, current_candidate: dict) -> bool:
    candidate_norm = dict(candidate)
    candidate_norm.update(_normalize_instruction(candidate_norm))
    current_norm = dict(current_candidate)
    current_norm.update(_normalize_instruction(current_norm))
    return (
        candidate_norm.get("model_id") != current_norm.get("model_id")
        or str(candidate_norm.get("instruction") or "").strip()
        != str(current_norm.get("instruction") or "").strip()
        or float(candidate_norm.get("temperature", _DEFAULT_TEMPERATURE) or 0.0)
        != float(current_norm.get("temperature", _DEFAULT_TEMPERATURE) or 0.0)
        or float(candidate_norm.get("top_p", _DEFAULT_TOP_P) or 0.0)
        != float(current_norm.get("top_p", _DEFAULT_TOP_P) or 0.0)
        or float(candidate_norm.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY) or 0.0)
        != float(current_norm.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY) or 0.0)
    )


def _snap_safe(value: float, grid: list[float]) -> float:
    try:
        return _snap_to_grid(float(value), grid)
    except Exception:
        return float(grid[0])


def _first_different_grid_value(current_value: object, preferred: list[float], grid: list[float]) -> float:
    try:
        current = _snap_to_grid(float(current_value), grid)
    except Exception:
        current = float(grid[0])
    for value in preferred:
        snapped = _snap_safe(value, grid)
        if float(snapped) != float(current):
            return snapped
    for value in grid:
        if float(value) != float(current):
            return float(value)
    return float(current)


def _stalled_sampling_candidate(current_candidate: dict, dominant_failure: str) -> dict[str, float]:
    """Choose a conservative but different sampling point for stalled agent repair search."""
    failure = str(dominant_failure or "").strip().lower()
    if _mini_swe_mode():
        if failure == "no_patch":
            preferred_t, preferred_p, preferred_f = [0.1, 0.2, 0.0], [0.65, 0.75, 0.35], [0.0]
        elif failure == "bad_patch":
            preferred_t, preferred_p, preferred_f = [0.0, 0.1], [0.35, 0.55, 0.75], [0.0]
        elif failure == "timeout":
            preferred_t, preferred_p, preferred_f = [0.0, 0.1], [0.35, 0.55], [0.0]
        else:
            preferred_t, preferred_p, preferred_f = [0.1, 0.0], [0.75, 0.55, 0.35], [0.0]
    else:
        if failure == "no_patch":
            preferred_t, preferred_p, preferred_f = [0.0, 0.1], [0.75, 0.95, 0.35], [0.0]
        elif failure == "bad_patch":
            preferred_t, preferred_p, preferred_f = [0.0, 0.1], [0.35, 0.55, 0.75], [0.0]
        elif failure == "timeout":
            preferred_t, preferred_p, preferred_f = [0.0], [0.35, 0.55], [0.0]
        else:
            preferred_t, preferred_p, preferred_f = [0.0, 0.1], [0.75, 0.35, 0.95], [0.0]
    return {
        "temperature": _first_different_grid_value(
            current_candidate.get("temperature", _DEFAULT_TEMPERATURE),
            preferred_t,
            TEMPERATURE_VALUES,
        ),
        "top_p": _first_different_grid_value(
            current_candidate.get("top_p", _DEFAULT_TOP_P),
            preferred_p,
            TOP_P_VALUES,
        ),
        "frequency_penalty": _first_different_grid_value(
            current_candidate.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY),
            preferred_f,
            FREQUENCY_PENALTY_VALUES,
        ),
    }


def _apply_stalled_reflection_candidate(
    candidate: dict,
    current_candidate: dict,
    *,
    dominant_failure: str,
    fix_instruction: bool,
    fix_sampling: bool,
) -> tuple[dict, bool, list[str]]:
    """Force a real ablation-respecting candidate when reflection returns a no-op."""
    if _candidate_changed(candidate, current_candidate):
        return candidate, False, []
    if str(dominant_failure or "").strip().lower() in {"", "none", "unknown"}:
        return candidate, False, []
    new_candidate = dict(candidate)
    changed_fields: list[str] = []
    if not fix_instruction:
        new_candidate["instruction"] = _failure_rescue_instruction(
            dominant_failure,
            mini_swe=_mini_swe_mode(),
        )
        changed_fields.append("instruction")
    if not fix_sampling:
        sampling = _stalled_sampling_candidate(current_candidate, dominant_failure)
        for key, value in sampling.items():
            if float(new_candidate.get(key, current_candidate.get(key, value)) or 0.0) != float(value):
                new_candidate[key] = value
                changed_fields.append(key)
    return new_candidate, bool(changed_fields), changed_fields


def _record_has_patch_signal(record: dict) -> bool:
    return bool(str(record.get("generated_code") or "").strip()) or bool(record.get("has_patch"))


def _record_failure_bucket_signal(record: dict) -> str:
    if bool(record.get("success")) or float(record.get("test_pass_ratio", record.get("pass_at_1", 0.0)) or 0.0) >= 0.999:
        return "passed"
    kind = str(record.get("fail_kind") or "").strip().lower()
    err = str(record.get("error_msg") or record.get("fail_code") or "").strip().lower()
    output = str(record.get("test_output_snippet") or "").strip().lower()
    control_text = f"{kind} {err}"
    has_patch = _record_has_patch_signal(record)
    explicit_infra_kinds = {
        "infra",
        "agentless_subprocess_failed",
        "missing_summary",
        "problem_not_found",
    }
    control_infra_markers = (
        "infra",
        "agentless_subprocess_failed",
        "subprocess failed",
        "subprocess timeout",
        "timed out while running agentless",
        "401 unauthorized",
        "403 forbidden",
        "429",
        "rate limit",
        "too many requests",
        "api key",
        "invalid api",
        "api_error",
        "connection error",
        "remote disconnected",
        "missing requested",
        "dataset not found",
    )
    output_infra_markers = (
        "/opt/miniconda3/bin/activate: no such file or directory",
        "conda: command not found",
        "micromamba: command not found",
        "git: command not found",
        "python: command not found",
        "singularity: command not found",
        "apptainer: command not found",
        "failed to mount",
        "fuse: device not found",
        "no space left on device",
        "disk quota exceeded",
    )
    control_infra = kind in explicit_infra_kinds or any(
        marker in control_text for marker in control_infra_markers
    )
    output_infra = any(marker in output for marker in output_infra_markers)
    if control_infra or output_infra:
        return "infra"
    if kind == "timeout" or "timeout" in control_text:
        return "timeout"
    if not _agent_repair_mode():
        if has_patch:
            return "bad_patch"
        if kind == "no_patch" or "no_patch" in control_text:
            return "no_patch"
        return "wrong_answer"
    if kind == "no_patch" or "no_patch" in control_text or not has_patch:
        return "no_patch"
    if has_patch:
        return "bad_patch"
    return "unknown"


def _failure_summary_line(record: dict) -> str:
    bucket = _record_failure_bucket_signal(record)
    if bucket == "passed":
        return "passed"
    if bucket == "bad_patch":
        return "patch generated but tests failed"
    if bucket == "wrong_answer":
        return "generated code failed benchmark tests"
    if bucket == "no_patch":
        return "no patch was generated or submitted"
    if bucket == "timeout":
        return "agent or evaluation timed out"
    if bucket == "infra":
        return "infrastructure/API failure; do not learn prompt behavior from this"
    return "failed with limited diagnostic detail"


def _clean_reflection_record(record: dict) -> dict:
    """Keep only informative evidence for reflection and trace logging."""
    cleaned_output = _clean_reflection_test_output(record.get("test_output_snippet"), 1000)
    patch_diff = str(record.get("generated_code") or "")[:1000]
    return {
        "problem_id": record.get("problem_id"),
        "summary": _failure_summary_line(record),
        "failure_bucket": _record_failure_bucket_signal(record),
        "test_pass_ratio": float(record.get("test_pass_ratio", 0.0) or 0.0),
        "model_id": record.get("model_id"),
        "tokens_in": record.get("tokens_in") or record.get("prompt_tokens"),
        "tokens_out": record.get("tokens_out") or record.get("completion_tokens"),
        "tokens": record.get("tokens"),
        "cost_usd": record.get("cost_usd"),
        "input_price_per_1m": record.get("input_price_per_1m"),
        "output_price_per_1m": record.get("output_price_per_1m"),
        "price_missing": record.get("price_missing"),
        "runtime_s": record.get("runtime_s"),
        "cost_source": record.get("cost_source"),
        "cost_metric": record.get("cost_metric"),
        "fail_kind": record.get("fail_kind"),
        "fail_case_idx": record.get("fail_case_idx"),
        "fail_input_snippet": str(record.get("fail_input_snippet") or "")[:300],
        "failing_tests": list(record.get("failing_tests") or [])[:10],
        "failed_cases": list(record.get("failed_cases") or [])[:3],
        "test_output": cleaned_output,
        "test_output_snippet": cleaned_output,
        "patch_diff": patch_diff,
        "generated_code": patch_diff,
        "expected_snippet": record.get("expected_snippet"),
        "predicted_snippet": record.get("predicted_snippet"),
        "exception_type": record.get("exception_type"),
        "exception_msg": record.get("exception_msg"),
    }


def _record_quality_signal(record: dict) -> float:
    try:
        ratio = float(record.get("test_pass_ratio", record.get("pass_at_1", 0.0)) or 0.0)
    except Exception:
        ratio = 0.0
    if ratio >= 0.999:
        return 4.0
    bucket = _record_failure_bucket_signal(record)
    if bucket == "bad_patch":
        return 1.0
    if bucket == "unknown":
        return 0.25
    if bucket == "infra":
        return -0.25
    return 0.0


def _failing_test_set(record: Optional[dict]) -> set[str]:
    """Return normalized failing test names from an evaluator trace/result row."""
    if not isinstance(record, dict):
        return set()
    if bool(record.get("pass")) or bool(record.get("success")):
        return set()
    try:
        if float(record.get("test_pass_ratio", 0.0) or 0.0) >= 0.999:
            return set()
    except Exception:
        pass
    tests = record.get("failing_tests") or []
    if isinstance(tests, str):
        tests = [tests]
    normalized: set[str] = set()
    for test in tests:
        text = str(test or "").strip()
        if text:
            normalized.add(text)
    return normalized


def _failure_test_delta(parent: Optional[dict], candidate: Optional[dict]) -> dict:
    """Compare parent/candidate failing tests for partial SWE-bench reward."""
    parent_tests = _failing_test_set(parent)
    candidate_tests = _failing_test_set(candidate)
    fixed = sorted(parent_tests - candidate_tests)
    new = sorted(candidate_tests - parent_tests)
    shared = sorted(parent_tests & candidate_tests)
    return {
        "parent_failing_tests": len(parent_tests),
        "candidate_failing_tests": len(candidate_tests),
        "fixed_failing_tests": fixed,
        "new_failing_tests": new,
        "shared_failing_tests": shared,
        "fixed_count": len(fixed),
        "new_count": len(new),
        "net_fixed_count": len(fixed) - len(new),
    }


def _batch_failure_test_delta(problem_results: list[dict]) -> dict:
    """Aggregate per-task failing-test deltas for mini/gate acceptance."""
    fixed: list[dict] = []
    introduced: list[dict] = []
    total_fixed = 0
    total_new = 0
    for row in problem_results or []:
        if not isinstance(row, dict):
            continue
        delta = _failure_test_delta(row.get("parent"), row.get("candidate"))
        row["failure_test_delta"] = delta
        total_fixed += int(delta["fixed_count"])
        total_new += int(delta["new_count"])
        if delta["fixed_count"] > 0:
            fixed.append({
                "problem_id": row.get("problem_id"),
                "fixed_failing_tests": delta["fixed_failing_tests"],
            })
        if delta["new_count"] > 0:
            introduced.append({
                "problem_id": row.get("problem_id"),
                "new_failing_tests": delta["new_failing_tests"],
            })
    return {
        "fixed_count": total_fixed,
        "new_count": total_new,
        "net_fixed_count": total_fixed - total_new,
        "fixed_by_problem": fixed,
        "new_by_problem": introduced,
    }


def _records_quality_sum(records: list[dict]) -> Optional[float]:
    if records is None:
        return None
    return float(sum(_record_quality_signal(record) for record in records))


def _eval_batch_quality_sum(eval_batch) -> Optional[float]:
    if eval_batch is None:
        return None
    scores = list(getattr(eval_batch, "scores", None) or [])
    trajectories = list(getattr(eval_batch, "trajectories", None) or [])
    if not scores and not trajectories:
        return None
    records: list[dict] = []
    for idx, score in enumerate(scores):
        traj = trajectories[idx] if idx < len(trajectories) and isinstance(trajectories[idx], dict) else {}
        record = dict(traj)
        record["test_pass_ratio"] = float(score or 0.0)
        record["success"] = float(score or 0.0) >= 0.999
        records.append(record)
    return _records_quality_sum(records)


def _candidate_target_value(candidate: dict) -> str:
    payload = {
        "instruction": candidate.get("instruction", _default_instruction()),
        "temperature": candidate.get("temperature", _DEFAULT_TEMPERATURE),
        "top_p": candidate.get("top_p", _DEFAULT_TOP_P),
        "frequency_penalty": candidate.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY),
    }
    if candidate.get("model_id") in JOINT_MODEL_POOL:
        payload["model_id"] = candidate["model_id"]
    structured_prompt = _extract_structured_prompt(candidate.get("structured_prompt"))
    if structured_prompt is not None:
        payload["structured_prompt"] = structured_prompt
    return json.dumps(payload, sort_keys=True)


def _candidate_dict_from_target_value(target_value: object) -> Optional[dict]:
    if isinstance(target_value, dict):
        payload = target_value
    elif isinstance(target_value, str) and target_value.strip():
        try:
            payload = json.loads(target_value)
        except json.JSONDecodeError:
            return None
    else:
        return None
    if not isinstance(payload, dict):
        return None
    candidate = {
        "instruction": str(payload.get("instruction", _default_instruction()) or ""),
        "temperature": float(payload.get("temperature", _DEFAULT_TEMPERATURE) or _DEFAULT_TEMPERATURE),
        "top_p": float(payload.get("top_p", _DEFAULT_TOP_P) or _DEFAULT_TOP_P),
        "frequency_penalty": float(payload.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY) or 0.0),
    }
    if payload.get("model_id") in JOINT_MODEL_POOL:
        candidate["model_id"] = payload["model_id"]
    structured_prompt = _extract_structured_prompt(payload.get("structured_prompt"))
    if structured_prompt is not None:
        candidate["structured_prompt"] = structured_prompt
    return candidate


def _optional_candidate_float(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# Stage 2. Restrict the historical front to accepted candidates for this target.
def _accepted_target_history_pareto(adapter) -> tuple[list[tuple], set[tuple]]:
    pareto: list[tuple] = []
    accepted_signatures: set[tuple] = set()
    for row in getattr(adapter, "target_perf_history", []) or []:
        if not isinstance(row, dict) or not bool(row.get("accepted")):
            continue
        cand_dict = _candidate_dict_from_target_value(row.get("target_value"))
        if not cand_dict:
            continue
        ratio = _optional_candidate_float(row.get("gate_ratio"))
        if ratio is None or str(row.get("gate_reason") or "") == "not_evaluated":
            ratio = _optional_candidate_float(row.get("mini_new_ratio"))
        if ratio is None:
            ratio = _optional_candidate_float(row.get("mini_ratio"))
        if ratio is None:
            ratio = 0.0
        cost = _optional_candidate_float(row.get("gate_new_cost"))
        if cost is None or cost <= 0:
            cost = _optional_candidate_float(row.get("mini_new_cost"))
        if cost is None or cost <= 0:
            cost = adapter.get_avg_tokens(cand_dict)
        joint_cand = adapter._dict_to_joint_candidate(cand_dict)
        sig = _joint_candidate_signature(joint_cand)
        accepted_signatures.add(sig)
        pareto = _update_pareto_joint(pareto, joint_cand, float(ratio), float(cost))
    return pareto, accepted_signatures


def _joint_module_selector(state, trajectories, subsample_scores, candidate_idx: int, candidate: dict) -> list[str]:
    del state, trajectories, subsample_scores, candidate_idx
    return (["model_id"] if "model_id" in candidate else []) + list(_JOINT_UPDATE_COMPONENTS)


# ---------------------------------------------------------------------------
# CodeGenPhase2AdapterJoint — adapter for run_compas_phase2_search
# Candidate dict keys: instruction, temperature, top_p, frequency_penalty
# ---------------------------------------------------------------------------


class CodeGenPhase2AdapterJoint:
    """Joint Tuning adapter for reflection, mini-batch checks, and held-out gates."""

    def __init__(
        self,
        problems: list,
        evaluate_func: Callable,
        backend,
        model_id: str,
        n_samples: int,
        tokens_counter: list,
        holdout_problems: Optional[list] = None,
        seed: int = 42,
        gate_batch_size: int = 20,
        gate_min_extra_solved: int = 1,
        max_history_tokens: int = 10_000,
        reflect_max_failures: int = 10,
        reflect_max_successes: int = 10,
        reflect_leaderboard_size: int = 3,
        reflection_cache_bypass: bool = True,
        round_trace_dump: bool = True,
        round_trace_mode: str = _ROUND_TRACE_MODE_COMPACT,
        round_trace_full_on_error: bool = True,
        trace_path: Optional[str] = None,
        difficulty_group: Optional[str] = None,
        problem_type: Optional[str] = None,
        history_pack_by_group: Optional[dict[str, list[dict]]] = None,
        fix_instruction: bool = False,
        fix_sampling: bool = False,
        joint_model_search: bool = False,
    ):
        self.problems = problems
        self.holdout_problems = list(holdout_problems or [])
        all_problems = list(problems) + self.holdout_problems
        self.problem_map: dict = {_problem_id(p): p for p in all_problems}
        self.evaluate_func = evaluate_func
        self.backend = backend
        self.joint_model_search = joint_model_search
        self.model_id = model_id
        self.n_samples = n_samples
        self.tokens_counter = tokens_counter
        self.rng = random.Random(seed + 300)
        self.gate_batch_size = int(gate_batch_size)
        self.gate_min_extra_solved = int(gate_min_extra_solved)
        # Tracking
        self.reflect_tokens: int = 0
        self.reflect_calls: int = 0
        self._cand_token_costs: dict[str, list] = {}
        self._parent_eval_cache: dict[tuple[str, str, tuple[str, ...]], object] = {}
        # History used by reflection context.
        self.change_log: list[dict] = []
        self.call_round: int = 0
        self.iteration_history: list[dict] = []
        self.max_history_tokens: int = int(max_history_tokens)  # retained for compatibility
        self.reflect_max_failures = int(reflect_max_failures)
        self.reflect_max_successes = int(reflect_max_successes)
        self.reflect_leaderboard_size = int(reflect_leaderboard_size)
        self.reflection_cache_bypass = bool(reflection_cache_bypass)
        self._force_no_cache_once = False
        self.round_trace_dump = bool(round_trace_dump)
        mode = str(round_trace_mode or _ROUND_TRACE_MODE_COMPACT).strip().lower()
        self.round_trace_mode = mode if mode in {_ROUND_TRACE_MODE_COMPACT, _ROUND_TRACE_MODE_FULL} else _ROUND_TRACE_MODE_COMPACT
        self.round_trace_full_on_error = bool(round_trace_full_on_error)
        self.trace_path = trace_path
        self.target_perf_history: list[dict] = []
        self.target_pareto_front: list[dict] = []
        self.difficulty_group = difficulty_group
        raw_problem_type = str(problem_type or "").strip().lower()
        self.problem_type = raw_problem_type if raw_problem_type in {"functional", "stdin", "all"} else "unknown"
        self.history_pack_by_group = deepcopy(history_pack_by_group or {})
        self._history_eval_cache = self._build_history_eval_cache()
        self.fix_instruction = bool(fix_instruction)
        self.fix_sampling = bool(fix_sampling)
        # Best candidate this search has actually seen solve something (mini-batch
        # score improvement), independent of whether the gate later promoted it.
        # Used as the reuse target instead of reverting to the frozen parent/default
        # whenever a reflection round fails to produce a valid new proposal.
        self._best_seen_candidate: Optional[dict] = None
        self._best_seen_score: float = float("-inf")
        # Score of _best_seen_candidate re-evaluated on THIS round's mini-batch,
        # recomputed fresh every round before any comparison. self._best_seen_score
        # alone was measured on a different (earlier) round's random mini-batch --
        # comparing a new proposal's score against it directly compares two
        # different random samples, not a fair fixed yardstick, and lets a
        # candidate win purely because it drew an easier sample.
        self._best_seen_score_current_batch: float = float("-inf")
        self._load_best_seen_from_checkpoints()

    @staticmethod
    def _best_candidate_from_checkpoints_file(path: str) -> tuple[Optional[dict], float, int]:
        best_score = float("-inf")
        best_candidate: Optional[dict] = None
        rounds_loaded = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict) or row.get("stage") != "decision_after_eval":
                    continue
                candidate = row.get("proposed_candidate")
                if not isinstance(candidate, dict):
                    continue
                score = row.get("gate_pass_ratio")
                if score is None or float(score or 0.0) <= 0.0:
                    score = row.get("mini_new_ratio")
                try:
                    score = float(score or 0.0)
                except Exception:
                    continue
                rounds_loaded += 1
                if score > best_score + 1e-9:
                    best_score = score
                    best_candidate = candidate
        return best_candidate, best_score, rounds_loaded

    def _load_best_seen_from_checkpoints(self) -> None:
        """Resume support: if this run's OUT dir already has round checkpoints
        from a prior (preempted) attempt, seed `_best_seen_candidate` from the
        best mini/gate score ever recorded there, instead of starting the
        reuse-on-rejection logic with no memory of what this search already
        found.

        If the live checkpoints file doesn't exist -- e.g. because the job
        script archives any pre-existing `compas_offline` dir to a timestamped
        `compas_offline.stale_*` sibling before every run, so a genuinely
        different run never silently overwrites a prior one's search state --
        fall back to the most recent such archive instead of starting with no
        memory at all.
        """
        _, checkpoints_path, _ = self._checkpoint_paths()
        if not checkpoints_path:
            return
        candidate_paths = []
        if os.path.exists(checkpoints_path):
            candidate_paths.append(checkpoints_path)
        else:
            # trace_output_dir is .../compas_offline/<group_id>/, so its
            # parent's parent is the run's OUT dir; look for the most recent
            # compas_offline.stale_* sibling and its matching group subfolder.
            group_dir = os.path.dirname(checkpoints_path)
            group_id = os.path.basename(group_dir)
            compas_offline_dir = os.path.dirname(group_dir)
            out_dir = os.path.dirname(compas_offline_dir)
            try:
                stale_dirs = sorted(
                    name for name in os.listdir(out_dir)
                    if name.startswith("compas_offline.stale_")
                )
            except Exception:
                stale_dirs = []
            if stale_dirs:
                fallback = os.path.join(out_dir, stale_dirs[-1], group_id, "phase2_checkpoints.jsonl")
                if os.path.exists(fallback):
                    candidate_paths.append(fallback)
        if not candidate_paths:
            return
        path = candidate_paths[0]
        try:
            best_candidate, best_score, rounds_loaded = self._best_candidate_from_checkpoints_file(path)
        except Exception as e:
            print(f"  [Phase2-joint] resume: failed to read {path}: {e}", flush=True)
            return
        if best_candidate is not None:
            self._best_seen_candidate = dict(best_candidate)
            self._best_seen_score = best_score
            print(
                f"  [Phase2-joint] resume: loaded best_seen_candidate from "
                f"{rounds_loaded} prior rounds in {path} "
                f"(score={best_score:.3f})",
                flush=True,
            )

    def _history_candidate_key(self, row: dict) -> Optional[str]:
        candidate = row.get("candidate")
        if not isinstance(candidate, dict):
            candidate = {}
            for field in ("instruction", "temperature", "top_p", "frequency_penalty"):
                if field in row:
                    candidate[field] = row.get(field)
        if not candidate:
            return None
        normalized = dict(candidate)
        if self.joint_model_search:
            model = normalized.get("model_id") or row.get("model_id")
            if model not in JOINT_MODEL_POOL:
                return None
            normalized["model_id"] = model
        normalized.update(_normalize_instruction(normalized))
        return self._cand_key(normalized)

    def _history_row_has_trace_evidence(self, row: dict) -> bool:
        if not isinstance(row, dict):
            return False
        if float(row.get("test_pass_ratio", row.get("pass_at_1", 0.0)) or 0.0) >= 0.999:
            return True
        return any(
            [
                str(row.get("generated_code") or "").strip(),
                bool(row.get("failing_tests")),
                str(row.get("test_output_snippet") or "").strip(),
                str(row.get("expected_snippet") or "").strip(),
                str(row.get("predicted_snippet") or "").strip(),
                str(row.get("exception_msg") or "").strip(),
                bool(row.get("failed_cases")),
            ]
        )

    def _build_history_eval_cache(self) -> dict[tuple[str, str], dict]:
        cache: dict[tuple[str, str], dict] = {}
        for rows in self.history_pack_by_group.values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not self._history_row_has_trace_evidence(row):
                    continue
                problem_id = str(row.get("problem_id") or "").strip()
                if problem_id not in self.problem_map:
                    continue
                candidate_key = self._history_candidate_key(row)
                if not problem_id or not candidate_key:
                    continue
                cache[(candidate_key, problem_id)] = dict(row)
        return cache

    def _history_row_to_eval_trace(self, row: dict, problem) -> dict:
        ratio = float(row.get("test_pass_ratio", row.get("pass_at_1", 0.0)) or 0.0)
        if ratio >= 0.999:
            error_msg = "passed"
        else:
            error_msg = str(row.get("error_msg") or row.get("failure_bucket") or "tests_failed")
        return {
            "problem_id": str(row.get("problem_id") or _problem_id(problem)),
            "problem_desc": str(row.get("problem_desc") or getattr(problem, "prompt", "")),
            "generated_code": str(row.get("generated_code") or ""),
            "error_msg": error_msg,
            "pass_at_1": float(row.get("pass_at_1", ratio) or ratio),
            "test_pass_ratio": ratio,
            "model_id": row.get("model_id"),
            "tokens_in": row.get("tokens_in") or row.get("prompt_tokens"),
            "tokens_out": row.get("tokens_out") or row.get("completion_tokens"),
            "tokens": int(float(row.get("tokens", 0) or 0)),
            "cost_usd": row.get("cost_usd"),
            "input_price_per_1m": row.get("input_price_per_1m"),
            "output_price_per_1m": row.get("output_price_per_1m"),
            "price_missing": row.get("price_missing"),
            "runtime_s": row.get("runtime_s"),
            "cost_source": row.get("cost_source") or "history_pack",
            "cost_metric": row.get("cost_metric"),
            "fail_code": str(row.get("fail_code") or ""),
            "fail_kind": str(row.get("fail_kind") or row.get("failure_bucket") or ""),
            "fail_case_idx": row.get("fail_case_idx"),
            "fail_input_snippet": str(row.get("fail_input_snippet") or ""),
            "expected_snippet": str(row.get("expected_snippet") or ""),
            "predicted_snippet": str(row.get("predicted_snippet") or ""),
            "exception_type": str(row.get("exception_type") or ""),
            "exception_msg": str(row.get("exception_msg") or ""),
            "failed_cases": list(row.get("failed_cases") or [])[:10],
            "failing_tests": list(row.get("failing_tests") or [])[:10],
            "passing_tests": list(row.get("passing_tests") or [])[:10],
            "test_output_snippet": str(row.get("test_output_snippet") or ""),
            "history_cache_hit": True,
        }

    def _history_can_cover_batch(self, batch: list, candidate: dict) -> bool:
        candidate_norm = dict(candidate)
        candidate_norm.update(_normalize_instruction(candidate_norm))
        candidate_key = self._cand_key(candidate_norm)
        if not self._history_eval_cache:
            return False
        for item in batch:
            problem_id = str(
                item.get("problem_id") if isinstance(item, dict) else getattr(item, "problem_id", "")
            )
            if (candidate_key, problem_id) not in self._history_eval_cache:
                return False
        return True

    def _checkpoint_paths(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        if not self.trace_path:
            return None, None, None
        trace_dir = os.path.dirname(self.trace_path)
        if not trace_dir:
            return self.trace_path, None, None
        return (
            self.trace_path,
            os.path.join(trace_dir, "phase2_checkpoints.jsonl"),
            os.path.join(trace_dir, "phase2_latest_checkpoint.json"),
        )

    def _write_round_checkpoint(self, payload: dict) -> None:
        """Persist each phase-2 decision immediately so timeouts retain evidence."""
        trace_path, checkpoint_path, latest_path = self._checkpoint_paths()
        if not trace_path:
            return
        paths = [trace_path]
        if checkpoint_path and checkpoint_path != trace_path:
            paths.append(checkpoint_path)
        for path in paths:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=True) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        if latest_path:
            tmp_path = f"{latest_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=True)
                fh.write("\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, latest_path)

    def _compact_reflect_debug(
        self,
        reflect_debug: dict,
        *,
        mini_accepted: bool = False,
        gate_reason: str = "not_evaluated",
    ) -> dict:
        if not isinstance(reflect_debug, dict):
            return {}
        prompt_input = reflect_debug.get("prompt_input", {}) if isinstance(reflect_debug.get("prompt_input"), dict) else {}
        prompt_text = f"{str(prompt_input.get('system') or '')}\n\n{str(prompt_input.get('user') or '')}"
        raw_text = str(reflect_debug.get("raw_text") or "")
        sampling_fallback = reflect_debug.get("sampling_fallback") or {}
        invalid_sampling = bool((sampling_fallback.get("invalid_fields") or []))
        parse_error = bool(reflect_debug.get("parse_error")) or bool(reflect_debug.get("error"))
        anomalous_gate = bool(mini_accepted and gate_reason == "not_evaluated")
        include_full = (
            self.round_trace_mode == _ROUND_TRACE_MODE_FULL
            or (
                self.round_trace_full_on_error
                and (parse_error or invalid_sampling or anomalous_gate)
            )
        )
        compact = {
            "target": reflect_debug.get("target"),
            "difficulty_group": reflect_debug.get("difficulty_group"),
            "problem_type": reflect_debug.get("problem_type"),
            "difficulty_policy": reflect_debug.get("difficulty_policy"),
            "request_summary": reflect_debug.get("request_summary"),
            "sampling_fallback": sampling_fallback,
            "parse_error": reflect_debug.get("parse_error"),
            "failure_pattern": reflect_debug.get("failure_pattern"),
            "parsed": reflect_debug.get("parsed"),
            "prompt_hash": _text_hash(prompt_text),
            "raw_hash": _text_hash(raw_text),
            "full_snapshot_included": bool(include_full),
        }
        if include_full:
            compact["prompt_input"] = prompt_input
            compact["raw_text"] = raw_text
        return compact

    def _history_group_key(self) -> Optional[str]:
        if not self.difficulty_group:
            return None
        if self.problem_type in {"functional", "stdin", "all"}:
            return f"difficulty_{self.difficulty_group}__type_{self.problem_type}"
        return None

    def _load_static_history(self) -> list[dict]:
        group_key = self._history_group_key()
        if group_key:
            rows = self.history_pack_by_group.get(group_key, [])
            if isinstance(rows, list) and rows:
                allow_cross_problem = (
                    os.environ.get("COMPAS_PHASE2_HISTORY_ALLOW_CROSS_PROBLEM", "0").strip().lower()
                    in {"1", "true", "yes", "on"}
                )
                if allow_cross_problem:
                    return [row for row in rows if isinstance(row, dict)]
                scoped_rows = [
                    row for row in rows
                    if isinstance(row, dict)
                    and str(row.get("problem_id") or "").strip() in self.problem_map
                ]
                return scoped_rows
        # Strict mode: do not fall back to legacy general history files.
        return []

    def _current_target_pareto_front(self) -> list[dict]:
        return list(self.target_pareto_front)[: max(0, self.reflect_leaderboard_size)]

    def _update_target_pareto_front(
        self,
        *,
        candidate: dict,
        mini_ratio: Optional[float],
        gate_ratio: Optional[float],
        mini_cost: Optional[float],
        gate_cost: Optional[float],
    ) -> None:
        # COMPAS Framework, Joint Tuning: accepted evaluations update the
        # per-group front only when they remain non-dominated on score and cost.
        score, cost = _target_metrics_for_front(
            gate_ratio=gate_ratio,
            mini_ratio=mini_ratio,
            gate_cost=gate_cost,
            mini_cost=mini_cost,
        )
        if score is None or cost is None:
            return
        entry = {
            "target": _JOINT_TARGET,
            "score": float(score),
            "cost": float(cost),
            "mini_ratio": mini_ratio,
            "gate_ratio": gate_ratio,
            "mini_cost": mini_cost,
            "gate_cost": gate_cost,
            "target_value": _candidate_target_value(candidate),
            "round": self.call_round,
        }
        self.target_pareto_front = _update_target_front(self.target_pareto_front, entry, max_size=_MAX_PARETO_SIZE)

    def _cand_key(self, candidate: dict) -> str:
        return json.dumps(candidate, sort_keys=True)

    def _eval_cache_key(self, batch: list, candidate: dict, phase: str) -> tuple[str, str, tuple[str, ...]]:
        return (
            str(phase),
            self._cand_key(candidate),
            tuple(
                str(item.get("problem_id") if isinstance(item, dict) else getattr(item, "problem_id", ""))
                for item in batch
            ),
        )

    def _evaluate_parent_cached(self, batch: list, candidate: dict, phase: str):
        key = self._eval_cache_key(batch, candidate, phase)
        if key not in self._parent_eval_cache:
            self._parent_eval_cache[key] = self.evaluate(batch, candidate, capture_traces=True)
        return self._parent_eval_cache[key]

    def get_avg_tokens(self, candidate: dict) -> float:
        costs = self._cand_token_costs.get(self._cand_key(candidate), [])
        return float(sum(costs) / len(costs)) if costs else 1_000_000.0

    def _dict_to_joint_candidate(self, candidate: dict) -> CompasPhase2Candidate:
        normalized = _normalize_instruction(candidate)
        prompt = CompasPhase2Prompt(instruction=normalized["instruction"])
        return CompasPhase2Candidate(
            model_id=candidate.get("model_id"),
            prompt=prompt,
            temperature=float(candidate.get("temperature", _DEFAULT_TEMPERATURE)),
            top_p=float(candidate.get("top_p", _DEFAULT_TOP_P)),
            frequency_penalty=float(candidate.get("frequency_penalty", _DEFAULT_FREQUENCY_PENALTY)),
        )

    # ------------------------------------------------------------------
    # GEPAAdapter protocol
    # ------------------------------------------------------------------

    def evaluate(self, batch: list, candidate: dict, capture_traces: bool = False):
        from gepa.core.adapter import EvaluationBatch

        cand_key = self._cand_key(candidate)
        self._last_batch = list(batch)
        joint_cand = self._dict_to_joint_candidate(candidate)
        config = joint_cand.to_pipeline_config(self.model_id)

        outputs: list = []
        scores: list = []
        trajectories: list = []
        objective_scores: list = []

        for item in batch:
            problem_id = item.get("problem_id") if isinstance(item, dict) else getattr(item, "problem_id", None)
            problem = self.problem_map.get(problem_id)
            if problem is None:
                outputs.append(None)
                scores.append(0.0)
                objective_scores.append({
                    "pass_at_1": 0.0,
                    "test_pass_ratio": 0.0,
                    "neg_tokens": -1_000_000.0,
                    "neg_runtime_s": -0.0,
                })
                if capture_traces:
                    trajectories.append({
                        "problem_id": problem_id, "problem_desc": "",
                        "generated_code": "", "error_msg": "problem_not_found",
                        "pass_at_1": 0.0, "test_pass_ratio": 0.0, "tokens": 1_000_000, "runtime_s": None,
                    })
                continue
            history_row = None
            if not self._force_no_cache_once:
                history_row = self._history_eval_cache.get((cand_key, str(problem_id)))
            if history_row is not None:
                trace = self._history_row_to_eval_trace(history_row, problem)
                test_pass_ratio = float(trace.get("test_pass_ratio", 0.0) or 0.0)
                pass_at_1 = float(trace.get("pass_at_1", test_pass_ratio) or test_pass_ratio)
                tokens = int(trace.get("tokens") or 0)
                if "model_id" in candidate:
                    self.tokens_counter[0] += tokens
                runtime_s = _extract_runtime_s(trace)
                opt_cost, opt_cost_source = optimizer_cost_value(trace)
                costs = self._cand_token_costs.setdefault(cand_key, [])
                costs.append(float(tokens))
                outputs.append((pass_at_1, tokens, 0, float(runtime_s or 0.0), 0, trace))
                scores.append(test_pass_ratio)
                obj = {
                    "pass_at_1": test_pass_ratio,
                    "test_pass_ratio": test_pass_ratio,
                    "neg_tokens": -float(tokens),
                    "neg_runtime_s": -float(runtime_s) if runtime_s is not None else -0.0,
                }
                if opt_cost_source == "usd" and opt_cost is not None:
                    obj["neg_cost"] = -float(opt_cost)
                objective_scores.append(_sanitize_objective_scores(obj, problem_id=problem_id))
                if capture_traces:
                    trajectories.append(trace)
                continue
            try:
                disable_cache = bool(self._force_no_cache_once)
                prev_disable_cache = os.environ.get("COMPAS_DISABLE_DATASET_CACHE")
                if disable_cache:
                    os.environ["COMPAS_DISABLE_DATASET_CACHE"] = "1"
                try:
                    result = self.evaluate_func(problem, config, self.n_samples)
                finally:
                    if disable_cache:
                        if prev_disable_cache is None:
                            os.environ.pop("COMPAS_DISABLE_DATASET_CACHE", None)
                        else:
                            os.environ["COMPAS_DISABLE_DATASET_CACHE"] = prev_disable_cache
                pass_at_1 = float(result[0]) if len(result) >= 1 else 0.0
                tokens = int(result[1]) if len(result) >= 2 else 1
                trace = result[5] if len(result) >= 6 and isinstance(result[5], dict) else {}
                test_pass_ratio = _extract_test_pass_ratio(pass_at_1, trace)
                runtime_s = _extract_runtime_s(trace)
                opt_cost, opt_cost_source = optimizer_cost_value(trace)
                self.tokens_counter[0] += tokens
                costs = self._cand_token_costs.setdefault(cand_key, [])
                costs.append(float(tokens))
                outputs.append(result)
                scores.append(test_pass_ratio)
                obj = {
                    "pass_at_1": test_pass_ratio,
                    "test_pass_ratio": test_pass_ratio,
                    "neg_tokens": -float(tokens),
                    "neg_runtime_s": -float(runtime_s) if runtime_s is not None else -0.0,
                }
                if opt_cost_source == "usd" and opt_cost is not None:
                    obj["neg_cost"] = -float(opt_cost)
                objective_scores.append(_sanitize_objective_scores(obj, problem_id=problem_id))
                if capture_traces:
                    if test_pass_ratio >= 0.999:
                        err = "passed"
                    else:
                        err = (trace.get("error_msg") or "").strip()
                        if not err:
                            err = "compile_errors>0" if int(trace.get("compile_errors") or 0) > 0 else "tests_failed"
                    trajectories.append({
                        "problem_id": getattr(problem, "problem_id", problem_id),
                        "problem_desc": getattr(problem, "prompt", ""),
                        "generated_code": (trace.get("generated_code") or ""),
                        "error_msg": err,
                        "pass_at_1": pass_at_1,
                        "test_pass_ratio": test_pass_ratio,
                        "model_id": trace.get("model_id"),
                        "tokens_in": trace.get("tokens_in") or trace.get("prompt_tokens"),
                        "tokens_out": trace.get("tokens_out") or trace.get("completion_tokens"),
                        "tokens": tokens,
                        "cost_usd": trace.get("cost_usd"),
                        "input_price_per_1m": trace.get("input_price_per_1m"),
                        "output_price_per_1m": trace.get("output_price_per_1m"),
                        "price_missing": trace.get("price_missing"),
                        "runtime_s": runtime_s,
                        "cost_source": trace.get("cost_source") or ("runtime_s" if int(trace.get("tokens") or 0) <= 0 else "tokens"),
                        "cost_metric": trace.get("cost_metric"),
                        "fail_code": _normalize_fail_code(trace),
                        "fail_kind": str(trace.get("fail_kind") or ""),
                        "fail_case_idx": trace.get("fail_case_idx"),
                        "fail_input_snippet": str(trace.get("fail_input_snippet") or ""),
                        "expected_snippet": str(trace.get("expected_snippet") or ""),
                        "predicted_snippet": str(trace.get("predicted_snippet") or ""),
                        "exception_type": str(trace.get("exception_type") or ""),
                        "exception_msg": str(trace.get("exception_msg") or ""),
                        "failed_cases": list(trace.get("failed_cases") or [])[:10],
                        "failing_tests": list(trace.get("failing_tests") or [])[:10],
                        "passing_tests": list(trace.get("passing_tests") or [])[:10],
                        "test_output_snippet": str(trace.get("test_output_snippet") or ""),
                    })
            except Exception as e:
                print(f"  [Phase2-joint] eval error on {problem_id}: {e}", flush=True)
                outputs.append(None)
                scores.append(0.0)
                objective_scores.append({
                    "pass_at_1": 0.0,
                    "test_pass_ratio": 0.0,
                    "neg_tokens": -1_000_000.0,
                    "neg_runtime_s": -0.0,
                })
                if capture_traces:
                    trajectories.append({
                        "problem_id": problem_id,
                        "problem_desc": getattr(problem, "prompt", "") if problem else "",
                        "generated_code": "", "error_msg": str(e)[:200],
                        "pass_at_1": 0.0, "test_pass_ratio": 0.0, "tokens": 1_000_000, "runtime_s": None,
                    })

        self._force_no_cache_once = False
        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=(trajectories if capture_traces else None),
            objective_scores=objective_scores,
        )

    # Stage 2. Associate execution feedback with the candidate that produced each output.
    def make_reflective_dataset(self, candidate: dict, eval_batch, components_to_update: list) -> dict:
        del candidate, components_to_update
        records = []
        for traj, score in zip(eval_batch.trajectories or [], eval_batch.scores):
            if traj is None:
                continue
            ratio = float(traj.get("test_pass_ratio", score or 0.0) or 0.0)
            rec = {
                "problem_id": traj.get("problem_id"),
                "problem_desc": (traj.get("problem_desc") or ""),
                "generated_code": (traj.get("generated_code") or ""),
                "error_msg": traj.get("error_msg") or "",
                "test_pass_ratio": ratio,
                "model_id": traj.get("model_id"),
                "tokens_in": traj.get("tokens_in") or traj.get("prompt_tokens"),
                "tokens_out": traj.get("tokens_out") or traj.get("completion_tokens"),
                "tokens": traj.get("tokens"),
                "cost_usd": traj.get("cost_usd"),
                "input_price_per_1m": traj.get("input_price_per_1m"),
                "output_price_per_1m": traj.get("output_price_per_1m"),
                "price_missing": traj.get("price_missing"),
                "runtime_s": traj.get("runtime_s"),
                "cost_source": traj.get("cost_source"),
                "cost_metric": traj.get("cost_metric"),
                "fail_code": traj.get("fail_code"),
                "fail_kind": traj.get("fail_kind"),
                "fail_case_idx": traj.get("fail_case_idx"),
                "fail_input_snippet": traj.get("fail_input_snippet"),
                "expected_snippet": traj.get("expected_snippet"),
                "predicted_snippet": traj.get("predicted_snippet"),
                "exception_type": traj.get("exception_type"),
                "exception_msg": traj.get("exception_msg"),
                "failed_cases": list(traj.get("failed_cases") or [])[:10],
                "failing_tests": list(traj.get("failing_tests") or [])[:10],
                "passing_tests": list(traj.get("passing_tests") or [])[:10],
                "test_output_snippet": traj.get("test_output_snippet"),
                "success": bool(ratio >= 0.999),
            }
            records.append(rec)
        return {_JOINT_TARGET: records}

    # Equation (2). Test the proposal against its parent before updating the search state.
    def propose_new_texts(self, candidate: dict, reflective_dataset, components_to_update: list) -> dict:
        def _missing_trace_details(rec: dict) -> bool:
            if not rec:
                return False
            err = str(rec.get("error_msg") or "").strip().lower()
            if "tests_failed" not in err:
                return False
            return not any(
                [
                    rec.get("fail_case_idx") is not None,
                    str(rec.get("fail_input_snippet") or "").strip(),
                    str(rec.get("expected_snippet") or "").strip(),
                    str(rec.get("predicted_snippet") or "").strip(),
                    str(rec.get("exception_type") or "").strip(),
                    str(rec.get("exception_msg") or "").strip(),
                    bool(rec.get("failed_cases")),
                    str(rec.get("generated_code") or "").strip(),
                    bool(rec.get("failing_tests")),
                    str(rec.get("test_output_snippet") or "").strip(),
                ]
            )

        current_batch = getattr(self, "_last_batch", [])
        target = _JOINT_TARGET
        records: list[dict] = []
        mini_items = list(current_batch or [])
        if mini_items:
            # Always build reflection evidence from the current candidate mini-batch.
            # This keeps failures aligned with the active round and enables trace details.
            self._force_no_cache_once = bool(self.reflection_cache_bypass) and not self._history_can_cover_batch(
                mini_items,
                candidate,
            )
            mini_parent_eval_for_reflection = self.evaluate(mini_items, candidate, capture_traces=True)
            records = list(
                self.make_reflective_dataset(candidate, mini_parent_eval_for_reflection, components_to_update).get(
                    _JOINT_TARGET, []
                )
                or []
            )
            # If cached-style traces still leak through for failed mini-batch rows,
            # force one single-problem re-eval to collect concrete testcase details.
            item_by_pid = {
                str((it.get("problem_id") if isinstance(it, dict) else getattr(it, "problem_id", ""))): it
                for it in mini_items
            }
            for rec in records:
                if not _missing_trace_details(rec):
                    continue
                pid = str(rec.get("problem_id") or "")
                item = item_by_pid.get(pid)
                if item is None:
                    continue
                self._force_no_cache_once = True
                retry_eval = self.evaluate([item], candidate, capture_traces=True)
                retry_records = list(
                    self.make_reflective_dataset(candidate, retry_eval, components_to_update).get(_JOINT_TARGET, [])
                    or []
                )
                if not retry_records:
                    continue
                retry = retry_records[0]
                if _missing_trace_details(retry):
                    continue
                for field in (
                    "error_msg",
                    "fail_kind",
                    "fail_case_idx",
                    "fail_input_snippet",
                    "expected_snippet",
                    "predicted_snippet",
                    "exception_type",
                    "exception_msg",
                    "failed_cases",
                    "failing_tests",
                    "passing_tests",
                    "test_output_snippet",
                    "generated_code",
                ):
                    rec[field] = retry.get(field)
        else:
            records = list(reflective_dataset.get(_JOINT_TARGET) or [])
            if not records:
                for value in reflective_dataset.values():
                    if isinstance(value, list):
                        records = list(value)
                        break
        failures = [r for r in records if not r.get("success")]
        successes = [r for r in records if r.get("success")]
        token_values = []
        token_in_values = []
        token_out_values = []
        cost_usd_values = []
        runtime_values = []
        failure_buckets: dict[str, int] = {
            "passed": 0,
            "wrong_answer": 0,
            "no_patch": 0,
            "bad_patch": 0,
            "timeout": 0,
            "infra": 0,
            "unknown": 0,
        }
        patch_generated = 0

        def _record_has_patch_for_stats(record: dict) -> bool:
            return bool(str(record.get("generated_code") or "").strip())

        def _failure_bucket_for_stats(record: dict) -> str:
            return _record_failure_bucket_signal(record)

        for r in records:
            if _record_has_patch_for_stats(r):
                patch_generated += 1
            bucket = _failure_bucket_for_stats(r)
            failure_buckets[bucket] = failure_buckets.get(bucket, 0) + 1
            try:
                t = r.get("tokens")
                if t is not None:
                    token_values.append(float(t))
            except Exception:
                pass
            try:
                ti = r.get("tokens_in") or r.get("prompt_tokens")
                if ti is not None:
                    token_in_values.append(float(ti))
            except Exception:
                pass
            try:
                to = r.get("tokens_out") or r.get("completion_tokens")
                if to is not None:
                    token_out_values.append(float(to))
            except Exception:
                pass
            try:
                cu = r.get("cost_usd")
                if cu is not None:
                    cost_usd_values.append(float(cu))
            except Exception:
                pass
            try:
                rt = r.get("runtime_s")
                if rt is not None:
                    runtime_values.append(float(rt))
            except Exception:
                pass
        mini_batch_stats = {
            "n_problems": len(records),
            "n_unique_problems": len(
                {str(r.get("problem_id") or "") for r in records if str(r.get("problem_id") or "")}
            ),
            "n_failed": len(failures),
            "n_success": len(successes),
            "n_samples": int(self.n_samples),
            "mean_test_pass_ratio": (
                float(np.mean([float(r.get("test_pass_ratio", 0.0) or 0.0) for r in records]))
                if records else None
            ),
            "mean_cost_usd": float(np.mean(cost_usd_values)) if cost_usd_values else None,
            "mean_tokens_in": float(np.mean(token_in_values)) if token_in_values else None,
            "mean_tokens_out": float(np.mean(token_out_values)) if token_out_values else None,
            "mean_tokens": float(np.mean(token_values)) if token_values else None,
            "mean_runtime_s": float(np.mean(runtime_values)) if runtime_values else None,
            "failure_buckets": failure_buckets,
            "patch_generated": patch_generated,
            "patch_rate": (patch_generated / len(records)) if records else None,
        }
        trainable_failures = [
            record for record in failures
            if _failure_bucket_for_stats(record) != "infra"
        ]
        selected_failures = _select_diverse_records(
            trainable_failures or failures,
            max(0, self.reflect_max_failures),
            is_failure=True,
        )
        deduped_failures: list[dict] = []
        seen_failure_keys: set[tuple[str, str]] = set()
        for rec in selected_failures:
            key = (
                str(rec.get("problem_id") or ""),
                _text_hash(rec.get("generated_code") or ""),
            )
            if key in seen_failure_keys:
                continue
            seen_failure_keys.add(key)
            deduped_failures.append(rec)
        selected_failures = deduped_failures
        selected_successes = _select_diverse_records(
            successes,
            max(0, self.reflect_max_successes),
            is_failure=False,
        )

        # Hard invariant: selected failures should never carry an empty diagnostic card.
        for rec in selected_failures:
            has_any_detail = any(
                [
                    rec.get("fail_case_idx") is not None,
                    str(rec.get("fail_input_snippet") or "").strip(),
                    str(rec.get("expected_snippet") or "").strip(),
                    str(rec.get("predicted_snippet") or "").strip(),
                    str(rec.get("exception_type") or "").strip(),
                    str(rec.get("exception_msg") or "").strip(),
                    bool(rec.get("failed_cases")),
                    str(rec.get("generated_code") or "").strip(),
                    bool(rec.get("failing_tests")),
                    str(rec.get("test_output_snippet") or "").strip(),
                ]
            )
            if has_any_detail:
                continue
            rec["fail_case_idx"] = -1
            rec["fail_input_snippet"] = str(rec.get("fail_input_snippet") or "")
            msg = str(rec.get("error_msg") or "tests_failed").strip()
            rec["exception_msg"] = msg[:180] if msg else "tests_failed"
            rec["fail_code"] = str(rec.get("fail_code") or "UNKNOWN_FAIL")
            rec["fail_kind"] = str(rec.get("fail_kind") or "unknown")
        reflection_failures = [_clean_reflection_record(rec) for rec in selected_failures]

        # Target-local recent history and current Pareto front
        static_history_records = self._load_static_history()
        target_log = [e for e in self.change_log if e.get("target") == target][-6:]
        target_front = self._current_target_pareto_front()

        # Single LLM call for the selected optimisation target
        new_candidate, r_tokens, _, r_called, reflect_debug = reflect_v3_joint(
            self.backend,
            current_candidate=candidate,
            failure_examples=reflection_failures,
            success_examples=selected_successes,
            static_history_records=static_history_records,
            difficulty_group=self.difficulty_group,
            problem_type=self.problem_type,
            current_mini_batch_stats=mini_batch_stats,
            change_ledger=target_log,
            current_pareto_front=target_front,
            max_failures=self.reflect_max_failures,
            max_successes=self.reflect_max_successes,
            fix_instruction=self.fix_instruction,
            fix_sampling=self.fix_sampling,
            fallback_candidate=self._best_seen_candidate,
            allowed_problem_ids={str(_problem_id(p)) for p in self.problems},
        )
        if r_called:
            self.tokens_counter[0] += r_tokens
            self.reflect_tokens += r_tokens
            self.reflect_calls += 1
        if isinstance(reflect_debug, dict):
            reflect_debug["reflection_evidence_source"] = "fresh_minibatch"
            reflect_debug["cache_bypass_for_reflection"] = bool(self.reflection_cache_bypass)

        # Save proposed candidate before gate may revert it (for history recording)
        proposed_candidate = dict(new_candidate)
        difficulty_policy = _difficulty_search_policy(self.difficulty_group) if _agent_repair_mode() else None

        failure_summary = [_clean_reflection_record(rec) for rec in selected_failures]
        success_summary = [_clean_reflection_record(rec) for rec in selected_successes]

        if self.round_trace_dump and self.trace_path:
            parent_candidate_norm = dict(candidate)
            parent_candidate_norm.update(_normalize_instruction(parent_candidate_norm))
            proposed_candidate_norm = dict(proposed_candidate)
            proposed_candidate_norm.update(_normalize_instruction(proposed_candidate_norm))
            self._write_round_checkpoint(
                {
                    "round": self.call_round,
                    "stage": "proposal_before_eval",
                    "target": target,
                    "reflection_evidence_source": "fresh_minibatch",
                    "cache_bypass_for_reflection": bool(self.reflection_cache_bypass),
                    "difficulty": self.difficulty_group,
                    "type": self.problem_type,
                    "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
                    "components_to_update": components_to_update,
                    "parent_candidate": parent_candidate_norm,
                    "proposed_candidate": proposed_candidate_norm,
                    "proposal_evaluated": False,
                    "accepted": None,
                    "mini_batch_size": len(records),
                    "reflection_feed_summary": {
                        "failures_selected": failure_summary,
                        "successes_protected": success_summary,
                        "n_failures_raw": len(failures),
                        "n_failures_selected": len(selected_failures),
                        "n_successes_raw": len(successes),
                        "n_successes_protected": len(selected_successes),
                    },
                    "reflect_debug": self._compact_reflect_debug(reflect_debug),
                }
            )

        prompt_changed = _candidate_target_value(new_candidate) != _candidate_target_value(candidate)
        sampling_changed = (
            new_candidate.get("temperature") != candidate.get("temperature")
            or new_candidate.get("top_p") != candidate.get("top_p")
            or new_candidate.get("frequency_penalty") != candidate.get("frequency_penalty")
        )

        problem_results: dict = {}
        accepted = False
        mini_accepted = False
        mini_reason = "not_evaluated"
        gate_reason = "not_evaluated"
        new_pass = 0.0
        parent_pass = 0.0
        mini_parent_pass = 0.0
        mini_new_pass = 0.0
        mini_extra_solved = 0
        mini_parent_cost: Optional[float] = None
        mini_new_cost: Optional[float] = None
        gate_parent_cost: Optional[float] = None
        gate_new_cost: Optional[float] = None
        mini_parent_runtime: Optional[float] = None
        mini_new_runtime: Optional[float] = None
        gate_parent_runtime: Optional[float] = None
        gate_new_runtime: Optional[float] = None
        mini_parent_quality: Optional[float] = None
        mini_new_quality: Optional[float] = None
        gate_parent_quality: Optional[float] = None
        gate_new_quality: Optional[float] = None
        mini_failure_test_delta: dict = {}
        gate_failure_test_delta: dict = {}
        gate_selection_debug: dict = {}
        parent_solved = 0
        new_solved = 0
        extra_solved = 0
        mini_parent_solved = 0
        mini_new_solved = 0
        mini_problem_results: list[dict] = []
        gate_problem_results: list[dict] = []
        mini_broken_problem_ids: list[str] = []

        def _score_at(scores: list, idx: int) -> float:
            if idx >= len(scores):
                return 0.0
            try:
                return float(scores[idx] or 0.0)
            except Exception:
                return 0.0

        def _traj_at(trajectories: list, idx: int) -> dict:
            if idx < len(trajectories) and isinstance(trajectories[idx], dict):
                return trajectories[idx]
            return {}

        def _result_row(problem_obj, score: float, traj: dict) -> dict:
            return {
                "problem_id": _problem_id(problem_obj),
                "pass": bool(float(score or 0.0) >= 0.999),
                "test_pass_ratio": float(score or 0.0),
                "failure_bucket": _record_failure_bucket_signal(
                    dict(traj, test_pass_ratio=float(score or 0.0))
                ),
                "error": str((traj or {}).get("error_msg") or "")[:240],
                "fail_kind": str((traj or {}).get("fail_kind") or "")[:120],
                "failing_tests": list((traj or {}).get("failing_tests") or [])[:10],
                "model_id": (traj or {}).get("model_id"),
                "tokens_in": (traj or {}).get("tokens_in") or (traj or {}).get("prompt_tokens"),
                "tokens_out": (traj or {}).get("tokens_out") or (traj or {}).get("completion_tokens"),
                "tokens": (traj or {}).get("tokens"),
                "cost_usd": (traj or {}).get("cost_usd"),
                "input_price_per_1m": (traj or {}).get("input_price_per_1m"),
                "output_price_per_1m": (traj or {}).get("output_price_per_1m"),
                "price_missing": (traj or {}).get("price_missing"),
                "runtime_s": (traj or {}).get("runtime_s"),
                "cost_source": (traj or {}).get("cost_source"),
                "cost_metric": (traj or {}).get("cost_metric"),
            }

        if prompt_changed or sampling_changed:
            if mini_items:
                mini_parent_ratio_sum = float(sum(float(r.get("test_pass_ratio", 0.0) or 0.0) for r in records))
                mini_parent_cost = _sum_record_tokens(records)
                mini_parent_runtime = _sum_record_runtime(records)
                mini_parent_quality = _records_quality_sum(records)
                mini_parent_pass = mini_parent_ratio_sum / max(1, len(records))

                mini_new_eval = self.evaluate(mini_items, new_candidate, capture_traces=True)
                mini_new_ratio_sum = float(sum(mini_new_eval.scores or []))
                mini_new_pass = mini_new_ratio_sum / max(1, len(mini_new_eval.scores or []))
                mini_new_cost = _sum_eval_cost(mini_new_eval)
                mini_new_runtime = _sum_eval_runtime(mini_new_eval)
                mini_new_quality = _eval_batch_quality_sum(mini_new_eval)
                mini_parent_solved = sum(1 for r in records if float(r.get("test_pass_ratio", 0.0) or 0.0) >= 0.999)
                mini_new_solved = sum(1 for s in (mini_new_eval.scores or []) if float(s or 0.0) >= 0.999)
                mini_extra_solved = int(mini_new_solved - mini_parent_solved)
                mini_new_trajectories = list(getattr(mini_new_eval, "trajectories", None) or [])
                mini_problem_results = []
                for idx, item in enumerate(mini_items):
                    parent_record = records[idx] if idx < len(records) and isinstance(records[idx], dict) else {}
                    parent_score = float(parent_record.get("test_pass_ratio", 0.0) or 0.0)
                    new_score = _score_at(list(mini_new_eval.scores or []), idx)
                    mini_problem_results.append({
                        "problem_id": str(
                            item.get("problem_id") if isinstance(item, dict) else getattr(item, "problem_id", "")
                        ),
                        "parent": _result_row(item, parent_score, parent_record),
                        "candidate": _result_row(item, new_score, _traj_at(mini_new_trajectories, idx)),
                    })
                mini_failure_test_delta = _batch_failure_test_delta(mini_problem_results)
                mini_fixed_previous_failure = any(
                    float((records[idx] if idx < len(records) else {}).get("test_pass_ratio", 0.0) or 0.0) < 0.999
                    and float(score or 0.0) >= 0.999
                    for idx, score in enumerate(mini_new_eval.scores or [])
                )
                mini_broken_previous_success = sum(
                    1
                    for idx, score in enumerate(mini_new_eval.scores or [])
                    if float((records[idx] if idx < len(records) else {}).get("test_pass_ratio", 0.0) or 0.0) >= 0.999
                    and float(score or 0.0) < 0.999
                )
                mini_broken_problem_ids = [
                    _problem_id(mini_items[idx])
                    for idx, score in enumerate(mini_new_eval.scores or [])
                    if idx < len(mini_items)
                    and float((records[idx] if idx < len(records) else {}).get("test_pass_ratio", 0.0) or 0.0) >= 0.999
                    and float(score or 0.0) < 0.999
                ]
                mini_accepted, mini_reason = _score_cost_decision_with_difficulty_policy(
                    mini_parent_ratio_sum,
                    mini_new_ratio_sum,
                    mini_parent_cost,
                    mini_new_cost,
                    old_runtime_sum=mini_parent_runtime,
                    new_runtime_sum=mini_new_runtime,
                    difficulty_policy=difficulty_policy,
                    extra_solved=mini_extra_solved,
                    batch_size=len(mini_items),
                    min_extra_solved=self.gate_min_extra_solved,
                    old_quality_sum=mini_parent_quality,
                    new_quality_sum=mini_new_quality,
                    fixed_previous_failure=mini_fixed_previous_failure,
                    broken_previous_success=mini_broken_previous_success,
                    fixed_failing_tests=int(mini_failure_test_delta.get("fixed_count") or 0),
                    new_failing_tests=int(mini_failure_test_delta.get("new_count") or 0),
                    accept_tie_if_cost_not_worse=True,
                )
                had_prior_best_seen = self._best_seen_candidate is not None
                recheck_performed = False
                if had_prior_best_seen and mini_new_pass > self._best_seen_score:
                    recheck_performed = True
                    # Only worth rechecking when new beat its own history --
                    # if it didn't, it can't win a same-batch check either
                    # (best-seen's real same-batch score is >= 0, and new is
                    # already below best-seen's historical average).
                    new_scores_this_batch = list(mini_new_eval.scores or [])
                    n_total_this_batch = max(1, len(new_scores_this_batch))
                    failed_idx = [
                        idx for idx, s in enumerate(new_scores_this_batch)
                        if float(s or 0.0) < 0.999
                    ]
                    if failed_idx:
                        # Cheaper same-batch recheck: only re-evaluate best-seen
                        # on the subset the new candidate failed -- problems the
                        # new candidate already passed can't make best-seen look
                        # better by comparison (best case there is a tie), so
                        # they're credited to best-seen without spending a fresh
                        # call. Only the failed subset can actually change the
                        # verdict, so only it needs a real check.
                        failed_items_this_batch = [
                            mini_items[idx] for idx in failed_idx if idx < len(mini_items)
                        ]
                        best_seen_eval_failed_subset = self.evaluate(
                            failed_items_this_batch, self._best_seen_candidate, capture_traces=False
                        )
                        failed_subset_scores = list(best_seen_eval_failed_subset.scores or [])
                        n_passed_by_new = n_total_this_batch - len(failed_idx)
                        best_seen_total = n_passed_by_new + float(sum(failed_subset_scores))
                        self._best_seen_score_current_batch = best_seen_total / n_total_this_batch
                    else:
                        # New candidate passed every problem in this batch --
                        # best-seen cannot score higher than a perfect batch.
                        self._best_seen_score_current_batch = mini_new_pass
                else:
                    # Either no best-seen yet, or new didn't beat best-seen's
                    # historical score -- skip the recheck (no tokens spent).
                    # Also skip the round-rejected best-seen fallback below by
                    # leaving this at -inf rather than reusing the stale
                    # historical score for that decision, since that would
                    # reintroduce the exact cross-batch artifact this fix
                    # targets (just for the fallback path instead of the
                    # update path).
                    self._best_seen_score_current_batch = float("-inf")
                if _should_update_best_seen(
                    had_prior_best_seen,
                    recheck_performed,
                    mini_new_pass,
                    self._best_seen_score_current_batch,
                ):
                    self._best_seen_score = mini_new_pass
                    self._best_seen_score_current_batch = mini_new_pass
                    self._best_seen_candidate = dict(proposed_candidate)
                    print(
                        f"  [Phase2-joint] best_seen_candidate updated: score={mini_new_pass:.3f} "
                        f"extra_solved={mini_extra_solved} accepted={mini_accepted} target={target}",
                        flush=True,
                    )
                if not mini_accepted:
                    new_candidate = dict(candidate)
                    print(
                        f"  [Phase2-joint] mini_rejected: parent={mini_parent_pass:.3f} "
                        f"new={mini_new_pass:.3f} reason={mini_reason} target={target}",
                        flush=True,
                    )
                self._update_target_pareto_front(
                    candidate=proposed_candidate,
                    mini_ratio=mini_new_pass,
                    gate_ratio=None,
                    mini_cost=mini_new_cost,
                    gate_cost=None,
                )

            if mini_accepted:
                if _agent_repair_mode():
                    current_failure_rows_for_gate = [
                        row for row in records
                        if isinstance(row, dict)
                        and float(row.get("test_pass_ratio", 0.0) or 0.0) < 0.999
                    ]
                    dominant_failure_for_gate = str(
                        (reflect_debug.get("failure_pattern") or {}).get("dominant_failure")
                        if isinstance(reflect_debug, dict)
                        else ""
                    ) or "unknown"
                    gate_problems = _sample_failure_rich_gate_batch(
                        self.holdout_problems,
                        current_batch,
                        self.gate_batch_size,
                        evidence_records=[*static_history_records, *records],
                        current_failures=current_failure_rows_for_gate,
                        dominant_failure=dominant_failure_for_gate,
                    )
                    gate_selection_debug = {
                        "mode": "failure_rich_history_matched",
                        "dominant_failure": dominant_failure_for_gate,
                        "selected_problem_ids": [_problem_id(problem) for problem in gate_problems],
                        "candidate_pool_size": len(self.holdout_problems),
                        "evidence_rows": len(static_history_records) + len(records),
                    }
                else:
                    gate_problems = _sample_gate_batch(
                        self.holdout_problems,
                        current_batch,
                        self.gate_batch_size,
                        self.rng,
                    )
                    gate_selection_debug = {
                        "mode": "random_holdout",
                        "selected_problem_ids": [_problem_id(problem) for problem in gate_problems],
                        "candidate_pool_size": len(self.holdout_problems),
                    }
                if gate_problems:
                    # Equation (2), second condition. Evaluate both configurations on the same held-out tasks.
                    gate_items = [_problem_record(p) for p in gate_problems]
                    parent_eval = self._evaluate_parent_cached(gate_items, candidate, "gate_parent")
                    parent_pass = (
                        sum(parent_eval.scores) / len(parent_eval.scores)
                        if parent_eval.scores else 0.0
                    )
                    gate_parent_cost = _sum_eval_cost(parent_eval)
                    gate_parent_runtime = _sum_eval_runtime(parent_eval)
                    gate_parent_quality = _eval_batch_quality_sum(parent_eval)
                    parent_solved = sum(1 for s in (parent_eval.scores or []) if float(s) >= 0.999)
                    new_eval = self.evaluate(gate_items, new_candidate, capture_traces=True)
                    new_eval_outputs = getattr(new_eval, "outputs", None) or []
                    new_eval_trajectories = getattr(new_eval, "trajectories", None) or []
                    parent_eval_trajectories = getattr(parent_eval, "trajectories", None) or []

                    # Extract per-problem gate results for history
                    for prob, score, traj in zip(
                        gate_problems,
                        new_eval.scores or [],
                        new_eval_trajectories,
                    ):
                        pid = _problem_id(prob)
                        problem_results[pid] = {
                            "pass": bool(float(score or 0.0) >= 0.999),
                            "test_pass_ratio": float(score or 0.0),
                            "error": (traj or {}).get("error_msg", ""),
                            "problem_desc": (traj or {}).get("problem_desc", ""),
                            "generated_code": (traj or {}).get("generated_code", ""),
                            "model_id": (traj or {}).get("model_id"),
                            "tokens_in": (traj or {}).get("tokens_in") or (traj or {}).get("prompt_tokens"),
                            "tokens_out": (traj or {}).get("tokens_out") or (traj or {}).get("completion_tokens"),
                            "tokens": (traj or {}).get("tokens"),
                            "cost_usd": (traj or {}).get("cost_usd"),
                            "input_price_per_1m": (traj or {}).get("input_price_per_1m"),
                            "output_price_per_1m": (traj or {}).get("output_price_per_1m"),
                            "price_missing": (traj or {}).get("price_missing"),
                            "runtime_s": (traj or {}).get("runtime_s"),
                            "cost_source": (traj or {}).get("cost_source"),
                            "cost_metric": (traj or {}).get("cost_metric"),
                        }
                    gate_problem_results = []
                    for idx, prob in enumerate(gate_problems):
                        gate_problem_results.append({
                            "problem_id": _problem_id(prob),
                            "parent": _result_row(
                                prob,
                                _score_at(list(parent_eval.scores or []), idx),
                                _traj_at(parent_eval_trajectories, idx),
                            ),
                            "candidate": _result_row(
                                prob,
                                _score_at(list(new_eval.scores or []), idx),
                                _traj_at(new_eval_trajectories, idx),
                            ),
                        })
                    gate_failure_test_delta = _batch_failure_test_delta(gate_problem_results)

                    # If all outputs are None, the API rejected the config — skip gate
                    if all(o is None for o in new_eval_outputs):
                        print(
                            f"  [Phase2-joint] gate_skipped: API failure for all gate items "
                            f"comp={components_to_update}",
                            flush=True,
                        )
                    else:
                        new_pass = (
                            sum(new_eval.scores) / len(new_eval.scores)
                            if new_eval.scores else 0.0
                        )
                        gate_new_cost = _sum_eval_cost(new_eval)
                        gate_new_runtime = _sum_eval_runtime(new_eval)
                        gate_new_quality = _eval_batch_quality_sum(new_eval)
                        new_solved = sum(1 for s in (new_eval.scores or []) if float(s) >= 0.999)
                        extra_solved = int(new_solved - parent_solved)
                        gate_fixed_previous_failure = any(
                            float((parent_eval.scores or [])[idx] or 0.0) < 0.999
                            and float(score or 0.0) >= 0.999
                            for idx, score in enumerate(new_eval.scores or [])
                            if idx < len(parent_eval.scores or [])
                        )
                        gate_broken_previous_success = sum(
                            1
                            for idx, score in enumerate(new_eval.scores or [])
                            if idx < len(parent_eval.scores or [])
                            and float((parent_eval.scores or [])[idx] or 0.0) >= 0.999
                            and float(score or 0.0) < 0.999
                        )
                        gate_accepted, gate_reason = _score_cost_decision_with_difficulty_policy(
                            float(sum(parent_eval.scores or [])),
                            float(sum(new_eval.scores or [])),
                            gate_parent_cost,
                            gate_new_cost,
                            old_runtime_sum=gate_parent_runtime,
                            new_runtime_sum=gate_new_runtime,
                            difficulty_policy=difficulty_policy,
                            extra_solved=extra_solved,
                            batch_size=len(gate_items),
                            min_extra_solved=self.gate_min_extra_solved,
                            old_quality_sum=gate_parent_quality,
                            new_quality_sum=gate_new_quality,
                            fixed_previous_failure=gate_fixed_previous_failure,
                            broken_previous_success=gate_broken_previous_success,
                            fixed_failing_tests=int(gate_failure_test_delta.get("fixed_count") or 0),
                            new_failing_tests=int(gate_failure_test_delta.get("new_count") or 0),
                            accept_tie_if_cost_not_worse=mini_reason
                            == "score_gain"
                            or mini_reason.startswith("score_tie_fixed_failing_tests")
                            or mini_reason
                            in {
                                "score_tie_quality_gain",
                                "score_tie_fixed_previous_failure",
                                "score_tie_cost_not_worse_after_mini_gain",
                                "score_tie_lower_cost",
                            },
                        )
                        if not gate_accepted:
                            accept_mini_gain_failed_gate = (
                                os.environ.get("COMPAS_PHASE2_ACCEPT_MINI_GAIN_WITH_FAILED_GATE", "0") == "1"
                                and bool(mini_fixed_previous_failure)
                                and int(mini_broken_previous_success) == 0
                                and int(gate_broken_previous_success) == 0
                                and int(gate_failure_test_delta.get("new_count") or 0) == 0
                                and _cost_not_much_worse(gate_parent_cost, gate_new_cost)
                            )
                            if accept_mini_gain_failed_gate:
                                accepted = True
                                gate_reason = "mini_gain_gate_tie_replay_candidate"
                                gate_selection_debug = dict(gate_selection_debug)
                                gate_selection_debug["accepted_failed_gate_for_replay"] = True
                                self.change_log.append({
                                    "round": self.call_round,
                                    "target": target,
                                    "accepted": True,
                                    "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
                                    "mini_ratio": float(np.mean([float(r.get("test_pass_ratio", 0.0)) for r in records])) if records else 0.0,
                                    "mini_parent_cost": mini_parent_cost,
                                    "mini_new_cost": mini_new_cost,
                                    "mini_parent_quality": mini_parent_quality,
                                    "mini_new_quality": mini_new_quality,
                                    "mini_failure_test_delta": mini_failure_test_delta,
                                    "mini_reason": mini_reason,
                                    "gate_ratio": float(new_pass),
                                    "gate_parent_cost": gate_parent_cost,
                                    "gate_new_cost": gate_new_cost,
                                    "gate_parent_quality": gate_parent_quality,
                                    "gate_new_quality": gate_new_quality,
                                    "gate_failure_test_delta": gate_failure_test_delta,
                                    "gate_reason": gate_reason,
                                    "extra_solved": int(extra_solved),
                                    "target_value": _candidate_target_value(new_candidate),
                                })
                                print(
                                    f"  [Phase2-joint] gate_tie_accepted_for_replay: parent={parent_pass:.3f} "
                                    f"new={new_pass:.3f} mini_reason={mini_reason} target={target}",
                                    flush=True,
                                )
                            else:
                                new_candidate = dict(candidate)
                                print(
                                    f"  [Phase2-joint] gate_rejected: parent={parent_pass:.3f} "
                                    f"new={new_pass:.3f} reason={gate_reason} target={target}",
                                    flush=True,
                                )
                        else:
                            accepted = True
                            self.change_log.append({
                                "round": self.call_round,
                                "target": target,
                                "accepted": True,
                                "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
                                "mini_ratio": float(np.mean([float(r.get("test_pass_ratio", 0.0)) for r in records])) if records else 0.0,
                                "mini_parent_cost": mini_parent_cost,
                                "mini_new_cost": mini_new_cost,
                                "mini_parent_quality": mini_parent_quality,
                                "mini_new_quality": mini_new_quality,
                                "mini_failure_test_delta": mini_failure_test_delta,
                                "mini_reason": mini_reason,
                                "gate_ratio": float(new_pass),
                                "gate_parent_cost": gate_parent_cost,
                                "gate_new_cost": gate_new_cost,
                                "gate_parent_quality": gate_parent_quality,
                                "gate_new_quality": gate_new_quality,
                                "gate_failure_test_delta": gate_failure_test_delta,
                                "gate_reason": gate_reason,
                                "extra_solved": int(extra_solved),
                                "target_value": _candidate_target_value(new_candidate),
                            })
                            print(
                                f"  [Phase2-joint] gate_accepted: parent={parent_pass:.3f} "
                                f"new={new_pass:.3f} reason={gate_reason} target={target}",
                                flush=True,
                            )
                        self._update_target_pareto_front(
                            candidate=proposed_candidate,
                            mini_ratio=mini_new_pass,
                            gate_ratio=new_pass,
                            mini_cost=mini_new_cost,
                            gate_cost=gate_new_cost,
                        )
                else:
                    gate_selection_debug = dict(gate_selection_debug)
                    gate_selection_debug["gate_available"] = False
                    accept_without_gate = mini_accepted and any(
                        marker in mini_reason
                        for marker in (
                            "score_gain",
                            "fixed_previous_failure",
                            "fixed_failing_tests",
                            "quality_gain",
                        )
                    )
                    if accept_without_gate:
                        accepted = True
                        gate_reason = "mini_effectiveness_gain_no_gate_available"
                        parent_pass = mini_parent_pass
                        new_pass = mini_new_pass
                        parent_solved = mini_parent_solved
                        new_solved = mini_new_solved
                        extra_solved = mini_extra_solved
                        gate_parent_cost = mini_parent_cost
                        gate_new_cost = mini_new_cost
                        gate_parent_runtime = mini_parent_runtime
                        gate_new_runtime = mini_new_runtime
                        gate_parent_quality = mini_parent_quality
                        gate_new_quality = mini_new_quality
                        gate_failure_test_delta = mini_failure_test_delta
                        gate_selection_debug["accepted_without_gate"] = True
                        self.change_log.append({
                            "round": self.call_round,
                            "target": target,
                            "accepted": True,
                            "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
                            "mini_ratio": float(np.mean([float(r.get("test_pass_ratio", 0.0)) for r in records])) if records else 0.0,
                            "mini_parent_cost": mini_parent_cost,
                            "mini_new_cost": mini_new_cost,
                            "mini_parent_quality": mini_parent_quality,
                            "mini_new_quality": mini_new_quality,
                            "mini_failure_test_delta": mini_failure_test_delta,
                            "mini_reason": mini_reason,
                            "gate_ratio": float(new_pass),
                            "gate_parent_cost": gate_parent_cost,
                            "gate_new_cost": gate_new_cost,
                            "gate_parent_quality": gate_parent_quality,
                            "gate_new_quality": gate_new_quality,
                            "gate_failure_test_delta": gate_failure_test_delta,
                            "gate_reason": gate_reason,
                            "extra_solved": int(extra_solved),
                            "target_value": _candidate_target_value(new_candidate),
                        })
                        print(
                            f"  [Phase2-joint] mini_accepted_no_gate: parent={parent_pass:.3f} "
                            f"new={new_pass:.3f} reason={mini_reason} target={target}",
                            flush=True,
                        )
                        self._update_target_pareto_front(
                            candidate=proposed_candidate,
                            mini_ratio=mini_new_pass,
                            gate_ratio=new_pass,
                            mini_cost=mini_new_cost,
                            gate_cost=gate_new_cost,
                        )
                    else:
                        gate_reason = "no_gate_available"
                        print(
                            f"  [Phase2-joint] gate_unavailable: mini_parent={mini_parent_pass:.3f} "
                            f"mini_new={mini_new_pass:.3f} reason={mini_reason} target={target}",
                            flush=True,
                        )

        # Log rejected decisions too for reflection memory
        if not accepted:
            self.change_log.append({
                "round": self.call_round,
                "target": target,
                "accepted": False,
                "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
                "mini_ratio": float(np.mean([float(r.get("test_pass_ratio", 0.0)) for r in records])) if records else 0.0,
                "mini_parent_cost": mini_parent_cost,
                "mini_new_cost": mini_new_cost,
                "mini_parent_quality": mini_parent_quality,
                "mini_new_quality": mini_new_quality,
                "mini_failure_test_delta": mini_failure_test_delta,
                "mini_reason": mini_reason,
                "gate_ratio": float(new_pass),
                "gate_parent_cost": gate_parent_cost,
                "gate_new_cost": gate_new_cost,
                "gate_parent_quality": gate_parent_quality,
                "gate_new_quality": gate_new_quality,
                "gate_failure_test_delta": gate_failure_test_delta,
                "gate_reason": gate_reason,
                "extra_solved": int(extra_solved),
                "broken_problem_ids": list(mini_broken_problem_ids),
                "target_value": _candidate_target_value(proposed_candidate),
            })

        self.target_perf_history.append({
            "round": self.call_round,
            "target": target,
            "accepted": accepted,
            "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
            "mini_ratio": float(np.mean([float(r.get("test_pass_ratio", 0.0)) for r in records])) if records else 0.0,
            "mini_parent_cost": mini_parent_cost,
            "mini_new_cost": mini_new_cost,
            "mini_parent_quality": mini_parent_quality,
            "mini_new_quality": mini_new_quality,
            "mini_failure_test_delta": mini_failure_test_delta,
            "mini_reason": mini_reason,
            "gate_ratio": float(new_pass),
            "gate_parent_cost": gate_parent_cost,
            "gate_new_cost": gate_new_cost,
            "gate_parent_quality": gate_parent_quality,
            "gate_new_quality": gate_new_quality,
            "gate_failure_test_delta": gate_failure_test_delta,
            "gate_reason": gate_reason,
            "extra_solved": int(extra_solved),
            "target_value": _candidate_target_value(proposed_candidate if accepted else candidate),
        })

        # Record this round to iteration_history (always, regardless of accept/reject)
        self.iteration_history.append({
            "round": self.call_round,
            "target": target,
            "candidate": proposed_candidate,
            "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
            "mini_parent_ratio": mini_parent_pass,
            "mini_new_ratio": mini_new_pass,
            "mini_parent_cost": mini_parent_cost,
            "mini_new_cost": mini_new_cost,
            "mini_failure_test_delta": mini_failure_test_delta,
            "mini_reason": mini_reason,
            "gate_pass_ratio": new_pass,
            "gate_parent_cost": gate_parent_cost,
            "gate_new_cost": gate_new_cost,
            "gate_failure_test_delta": gate_failure_test_delta,
            "gate_reason": gate_reason,
            "delta_vs_parent": new_pass - parent_pass,
            "extra_solved": int(extra_solved),
            "accepted": accepted,
            "per_problem": problem_results,
        })

        if self.round_trace_dump and self.trace_path:
            os.makedirs(os.path.dirname(self.trace_path), exist_ok=True)
            parent_candidate_norm = dict(candidate)
            parent_candidate_norm.update(_normalize_instruction(parent_candidate_norm))
            proposed_candidate_norm = dict(proposed_candidate)
            proposed_candidate_norm.update(_normalize_instruction(proposed_candidate_norm))

            failure_summary = []
            for rec in selected_failures:
                failure_summary.append(_clean_reflection_record(rec))
            success_summary = []
            for rec in selected_successes:
                success_summary.append(_clean_reflection_record(rec))

            history_summary = []
            static_history_debug = (
                reflect_debug.get("static_history_selection", {})
                if isinstance(reflect_debug, dict) and isinstance(reflect_debug.get("static_history_selection"), dict)
                else {}
            )
            for row in static_history_debug.get("cards") or []:
                if isinstance(row, dict):
                    history_summary.append(dict(row))

            pareto_summary = []
            for row in target_front:
                pareto_summary.append(
                    {
                        "round": row.get("round"),
                        "score": row.get("score"),
                        "cost": row.get("cost"),
                        "mini_ratio": row.get("mini_ratio"),
                        "gate_ratio": row.get("gate_ratio"),
                        "mini_cost": row.get("mini_cost"),
                        "gate_cost": row.get("gate_cost"),
                        "target_value_hash": _text_hash(row.get("target_value")),
                    }
                )

            reflect_compact = self._compact_reflect_debug(
                reflect_debug,
                mini_accepted=mini_accepted,
                gate_reason=gate_reason,
            )

            trace_payload = {
                "round": self.call_round,
                "stage": "decision_after_eval",
                "target": target,
                "reflection_evidence_source": "fresh_minibatch",
                "cache_bypass_for_reflection": bool(self.reflection_cache_bypass),
                "difficulty": self.difficulty_group,
                "type": self.problem_type,
                "difficulty_policy": _difficulty_policy_debug(difficulty_policy),
                "components_to_update": components_to_update,
                "parent_candidate": parent_candidate_norm,
                "proposed_candidate": proposed_candidate_norm,
                "accepted": accepted,
                "proposal_evaluated": True,
                "mini_batch_size": len(records),
                "mini_parent_ratio": mini_parent_pass,
                "mini_new_ratio": mini_new_pass,
                "mini_parent_cost": mini_parent_cost,
                "mini_new_cost": mini_new_cost,
                "mini_parent_quality": mini_parent_quality,
                "mini_new_quality": mini_new_quality,
                "mini_failure_test_delta": mini_failure_test_delta,
                "mini_reason": mini_reason,
                "mini_parent_solved": mini_parent_solved if mini_parent_cost is not None else 0,
                "mini_new_solved": mini_new_solved if mini_new_cost is not None else 0,
                "mini_extra_solved": mini_extra_solved,
                "mini_problem_results": mini_problem_results,
                "gate_parent_ratio": parent_pass,
                "gate_new_ratio": new_pass,
                "gate_parent_cost": gate_parent_cost,
                "gate_new_cost": gate_new_cost,
                "gate_parent_quality": gate_parent_quality,
                "gate_new_quality": gate_new_quality,
                "gate_failure_test_delta": gate_failure_test_delta,
                "gate_reason": gate_reason,
                "gate_selection": gate_selection_debug,
                "gate_parent_solved": parent_solved,
                "gate_new_solved": new_solved,
                "extra_solved": extra_solved,
                "gate_problem_results": gate_problem_results,
                "reflection_feed_summary": {
                    "failures_selected": failure_summary,
                    "successes_protected": success_summary,
                    "history_selected": history_summary,
                    "pareto_selected": pareto_summary,
                    "n_failures_raw": len(failures),
                    "n_failures_selected": len(selected_failures),
                    "n_successes_raw": len(successes),
                    "n_successes_protected": len(selected_successes),
                    "n_failure_problem_ids": len({str(r.get("problem_id") or "") for r in selected_failures}),
                    "n_failure_error_types": len({_error_type(r) for r in selected_failures}),
                    "n_failures_with_case_idx": len(
                        [r for r in selected_failures if r.get("fail_case_idx") is not None]
                    ),
                    "n_failures_with_input_snippet": len(
                        [r for r in selected_failures if str(r.get("fail_input_snippet") or "").strip()]
                    ),
                    "n_history_selected": len(history_summary),
                    "n_pareto_selected": len(pareto_summary),
                },
                "reflect_debug": reflect_compact,
            }
            self._write_round_checkpoint(trace_payload)

        if not accepted:
            # A rejected proposal is NOT the same as reflection failing to
            # generate anything -- reflection genuinely produced proposed_candidate
            # and it was properly evaluated; it just didn't clear the accept bar
            # (e.g. it broke a protected success). Our own bookkeeping already
            # treats this correctly (change_log/pareto front use proposed_candidate
            # and the accepted=False flag independent of what we return here).
            # But if we return the frozen `candidate` (identical to the GEPA
            # engine's curr_prog) the vendored engine's own dedup check discards
            # the whole iteration as "no candidate proposed", which mislabels a
            # normal rejection as a stalled-reflection failure and burns the next
            # iteration's reflect+eval budget for nothing. Prefer, in order:
            # (1) a real best-seen candidate that's strictly better than this
            #     round's mini-batch parent, so the search keeps building on its
            #     best known result instead of resetting to square one; else
            # (2) this round's own rejected-but-genuinely-different proposal, so
            #     the engine still registers that a candidate WAS proposed and
            #     the next reflection call proceeds normally with the rejection
            #     recorded as extra evidence in the change ledger.
            if (
                self._best_seen_candidate is not None
                and self._best_seen_score_current_batch > mini_parent_pass + 1e-9
            ):
                new_candidate = dict(self._best_seen_candidate)
                print(
                    f"  [Phase2-joint] round_rejected: reusing best_seen_candidate "
                    f"(score={self._best_seen_score_current_batch:.3f} > parent={mini_parent_pass:.3f}, "
                    f"same-batch comparison) target={target}",
                    flush=True,
                )
            elif _candidate_changed(proposed_candidate, candidate):
                new_candidate = dict(proposed_candidate)
                print(
                    f"  [Phase2-joint] round_rejected: returning proposed-but-rejected "
                    f"candidate so the next reflection call sees this round's failure "
                    f"as extra evidence (not a stalled/no-op reflection) target={target}",
                    flush=True,
                )
            else:
                new_candidate = dict(candidate)

        self.call_round += 1
        # new_candidate can originate from self._best_seen_candidate (reloaded
        # from a prior, possibly-preempted run's checkpoint file via
        # _load_best_seen_from_checkpoints) or from proposed_candidate/candidate
        # copies above -- any of those can carry stray keys (e.g. "model_id")
        # that were never part of this call's own candidate schema (which
        # varies: plain "instruction", or the structured "system_role" /
        # "reasoning_instruction" / "constraints" / "output_format" fields).
        # The vendored GEPA engine asserts every returned key already exists on
        # its own curr_prog, which never has those extra keys, so an
        # unfiltered pass-through crashes with "<key> missing in candidate".
        # Restrict the return to exactly this call's own candidate keys.
        return {k: v for k, v in new_candidate.items() if k in candidate}


def confirm_checkpoint_incumbent_only(
    problems: list,
    difficulty: str,
    evaluate_func: Callable,
    backend,
    model_id: str,
    trace_output_dir: str,
    n_samples: int = 1,
    seed: int = 42,
    gate_batch_size: int = 20,
    gate_min_extra_solved: int = 1,
    difficulty_group: Optional[str] = None,
    problem_type: str = "functional",
    history_pack_by_group: Optional[dict[str, list[dict]]] = None,
    fix_instruction: bool = False,
    fix_sampling: bool = False,
    skip_confirmation: bool = False,
) -> Optional[tuple[list[dict], dict, float, float]]:
    """For a group the global token budget forced us to skip entirely --
    never even starting its own search this run -- check whether a PRIOR
    run's checkpoint left a real best-seen candidate worth deploying
    instead of blank Default."""
    holdout_ratio = float(os.environ.get("COMPAS_PHASE2_HOLDOUT_RATIO", "0.2"))
    train_by_difficulty, holdout_by_difficulty, _ = _split_problems_by_difficulty(
        {difficulty: problems},
        seed=seed,
        holdout_ratio=holdout_ratio,
    )
    train_problems = train_by_difficulty.get(difficulty, [])
    holdout_problems = holdout_by_difficulty.get(difficulty, [])
    difficulty_seed = _difficulty_seed(seed, difficulty)

    tokens_counter: list[int] = [0]
    trace_path = os.path.join(
        trace_output_dir, f"phase2_joint_rounds_{(difficulty_group or 'group').lower()}.jsonl"
    )
    adapter = CodeGenPhase2AdapterJoint(
        problems=train_problems,
        holdout_problems=holdout_problems,
        evaluate_func=evaluate_func,
        backend=backend,
        model_id=model_id,
        n_samples=n_samples,
        tokens_counter=tokens_counter,
        seed=difficulty_seed,
        gate_batch_size=gate_batch_size,
        gate_min_extra_solved=gate_min_extra_solved,
        trace_path=trace_path,
        difficulty_group=difficulty_group,
        problem_type=problem_type,
        history_pack_by_group=history_pack_by_group,
        fix_instruction=fix_instruction,
        fix_sampling=fix_sampling,
    )
    if adapter._best_seen_candidate is None or adapter._best_seen_score <= 1e-9:
        return None

    candidate_probe = dict(adapter._best_seen_candidate)

    if skip_confirmation:
        display_label = difficulty_group or "group"
        print(
            f"[Phase2-joint] difficulty={display_label} budget-exhausted-checkpoint-only "
            f"deploying resumed candidate DIRECTLY, no confirmation eval "
            f"(best_seen_score_at_resume={adapter._best_seen_score:.3f})",
            flush=True,
        )
        joint_cand = adapter._dict_to_joint_candidate(candidate_probe)
        cfg = joint_cand.to_pipeline_config(model_id)
        front = [{
            "config_id": cfg.config_id,
            "pass_at_1": float(adapter._best_seen_score),
            "cost": float(adapter.get_avg_tokens(candidate_probe)),
            "accepted": True,
        }]
        registry = {cfg.config_id: cfg}
        return front, registry, float(adapter.get_avg_tokens(candidate_probe)), 0.0


    probe_confirmation_items = []
    seen_probe_ids: set[str] = set()
    for item in [*problems, *holdout_problems]:
        pid = str(
            item.get("problem_id", "") if isinstance(item, dict)
            else getattr(item, "problem_id", "")
        )
        if pid and pid in seen_probe_ids:
            continue
        if pid:
            seen_probe_ids.add(pid)
        probe_confirmation_items.append(item)

    probe_default_candidate = _seed_candidate(fix_sampling=fix_sampling)
    probe_scores: list[float] = []
    probe_default_scores: list[float] = []
    probe_costs: list[float] = []
    probe_regressions: list[int] = []
    for _ in range(2):
        adapter._force_no_cache_once = False
        probe_default_eval = adapter.evaluate(
            probe_confirmation_items, probe_default_candidate, capture_traces=True
        )
        adapter._force_no_cache_once = False
        probe_eval = adapter.evaluate(probe_confirmation_items, candidate_probe, capture_traces=True)
        probe_default_scores.append(
            float(sum(probe_default_eval.scores or [])) / max(1, len(probe_default_eval.scores or []))
        )
        probe_scores.append(
            float(sum(probe_eval.scores or [])) / max(1, len(probe_eval.scores or []))
        )
        probe_costs.append(float(_sum_eval_cost(probe_eval) or adapter.get_avg_tokens(candidate_probe)))
        probe_regressions.append(sum(
            1
            for default_score, probe_score_value in zip(
                probe_default_eval.scores or [], probe_eval.scores or []
            )
            if float(default_score or 0.0) >= 0.999 and float(probe_score_value or 0.0) < 0.999
        ))
    probe_status = _incumbent_confirmation_status(probe_scores, probe_default_scores, probe_regressions)
    display_label = difficulty_group or "group"
    print(
        f"[Phase2-joint] difficulty={display_label} budget-exhausted-checkpoint-only "
        f"candidate confirmation status={probe_status} scores={probe_scores} "
        f"default={probe_default_scores} regressions={probe_regressions} "
        f"(best_seen_score_at_resume={adapter._best_seen_score:.3f})",
        flush=True,
    )
    if probe_status == "rejected":
        return None
    confirmed_score = float(statistics.median(probe_scores))
    confirmed_cost = float(statistics.median(probe_costs))
    joint_cand = adapter._dict_to_joint_candidate(candidate_probe)
    cfg = joint_cand.to_pipeline_config(model_id)
    front = [{
        "config_id": cfg.config_id,
        "pass_at_1": confirmed_score,
        "cost": confirmed_cost,
        "accepted": True,
    }]
    registry = {cfg.config_id: cfg}
    return front, registry, confirmed_cost, float(tokens_counter[0])


# ---------------------------------------------------------------------------
# run_compas_phase2_search — COMPAS joint entry point for compas_offline_runner.py
# ---------------------------------------------------------------------------


# Figure 1, Stage 2. Run the group search and collect candidates for its quality-cost front.
def run_compas_phase2_search(
    problems_by_difficulty: dict,
    evaluate_func: Callable,
    backend,
    model_id: str,
    token_budget_by_difficulty: dict,
    dataset: "EvaluationDataset",
    experiment_name: str,
    n_samples: int = 1,
    seed: int = 42,
    mini_batch_size: int = 20,
    gate_batch_size: int = 20,
    gate_min_extra_solved: int = 1,
    min_pass_delta: Optional[float] = None,
    max_history_tokens: int = 10_000,
    reflect_max_failures: int = 10,
    reflect_max_successes: int = 10,
    reflect_leaderboard_size: int = 3,
    round_trace_dump: bool = True,
    round_trace_mode: str = _ROUND_TRACE_MODE_COMPACT,
    round_trace_full_on_error: bool = True,
    trace_output_dir: Optional[str] = None,
    history_pack_by_group: Optional[dict[str, list[dict]]] = None,
    problem_type: str = "functional",
    display_difficulty_group: Optional[str] = None,
    fix_instruction: bool = False,
    fix_sampling: bool = False,
    joint_model_search: bool = False,
) -> tuple[dict, dict, dict, dict, dict]:
    """Run COMPAS joint phase-2 search per difficulty with one reflection update per round.

    Args:
        problems_by_difficulty: {"Easy": [...], "Medium": [...], "Hard": [...]}
        evaluate_func: Callable(problem, config, n_samples) -> (pass@1, tokens, ...)
        backend: Reflection LLM backend
        model_id: Fixed model for this phase-2 run (from Phase 1 model selection)
        token_budget_by_difficulty: {"Easy": int, "Medium": int, "Hard": int}
        dataset: EvaluationDataset for cluster Pareto front construction
        experiment_name: Experiment name for dataset queries
        n_samples: Samples per evaluation call
        seed: Random seed
        mini_batch_size: Problems per phase-2 iteration
        gate_batch_size: Holdout batch size for reflection gate
        gate_min_extra_solved: Minimum extra solved gate problems required for acceptance
        min_pass_delta: Deprecated compatibility arg (ignored)

    Returns:
        (pareto_by_difficulty, pareto_fronts_json, config_registry, tokens_by_difficulty, split_metadata_by_difficulty)
    """
    from gepa.api import optimize as _phase2_optimize

    np.random.seed(seed)

    holdout_ratio = float(os.environ.get("COMPAS_PHASE2_HOLDOUT_RATIO", "0.2"))
    train_by_difficulty, holdout_by_difficulty, split_metadata = _split_problems_by_difficulty(
        problems_by_difficulty,
        seed=seed,
        holdout_ratio=holdout_ratio,
    )

    pareto_by_difficulty: dict[str, list[tuple]] = {}
    accepted_signatures_by_difficulty: dict[str, set[tuple]] = {}
    config_registry: dict[str, PipelineConfig] = {}
    tokens_by_difficulty: dict[str, int] = {}
    confirmed_incumbent_by_difficulty: dict[str, tuple[dict, float, float]] = {}

    for difficulty in DIFFICULTY_ORDER:
        problems = train_by_difficulty.get(difficulty, [])
        holdout_problems = holdout_by_difficulty.get(difficulty, [])
        budget = token_budget_by_difficulty.get(difficulty, 0)
        difficulty_seed = _difficulty_seed(seed, difficulty)
        display_label = display_difficulty_group or difficulty

        if _agent_repair_mode() and os.environ.get("COMPAS_PHASE2_FAILURE_RICH_ORDER", "0") == "1":
            history_group_id = f"difficulty_{difficulty}__type_{problem_type}"
            history_rows = []
            if isinstance(history_pack_by_group, dict):
                maybe_rows = history_pack_by_group.get(history_group_id, [])
                if isinstance(maybe_rows, list):
                    history_rows = maybe_rows
            ordered = _rank_failure_rich_problems(
                list(problems_by_difficulty.get(difficulty, [])),
                history_rows,
            )
            if ordered:
                problems, holdout_problems = _split_failure_rich_search_pool(
                    ordered,
                    mini_batch_size,
                    gate_batch_size,
                )
                split_metadata.setdefault(difficulty, {})
                split_metadata[difficulty].update({
                    "failure_rich_order": True,
                    "failure_rich_evidence_rows": len(history_rows),
                    "n_train": len(problems),
                    "n_holdout": len(holdout_problems),
                    "train_problem_ids": [_problem_id(problem) for problem in problems],
                    "holdout_problem_ids": [_problem_id(problem) for problem in holdout_problems],
                    "gate_enabled": bool(holdout_problems),
                })

        if not problems or budget <= 0:
            pareto_by_difficulty[difficulty] = []
            accepted_signatures_by_difficulty[difficulty] = set()
            tokens_by_difficulty[difficulty] = 0
            print(
                f"[Phase2-joint] difficulty={display_label} skip: "
                f"problems={len(problems)} budget={budget}",
                flush=True,
            )
            continue

        effective_mini_batch, effective_gate_batch = _effective_swebench_search_batches(
            mini_batch_size,
            gate_batch_size,
            len(problems),
            len(holdout_problems),
        )
        if effective_mini_batch != mini_batch_size or effective_gate_batch != gate_batch_size:
            print(
                f"[Phase2-joint] difficulty={display_label} batch caps: "
                f"mini {mini_batch_size}->{effective_mini_batch} "
                f"(train={len(problems)}), "
                f"gate {gate_batch_size}->{effective_gate_batch} "
                f"(holdout={len(holdout_problems)})",
                flush=True,
            )

        print(
            f"[Phase2-joint] difficulty={display_label} start: "
            f"problems={len(problems)} budget={budget:,} model={model_id} "
            f"reflect_max_failures={reflect_max_failures} "
            f"reflect_max_successes={reflect_max_successes}",
            flush=True,
        )

        tokens_counter: list[int] = [0]
        trace_path = None
        if trace_output_dir:
            trace_path = os.path.join(trace_output_dir, f"phase2_joint_rounds_{difficulty.lower()}.jsonl")

        adapter = CodeGenPhase2AdapterJoint(
            problems=problems,
            holdout_problems=holdout_problems,
            evaluate_func=evaluate_func,
            backend=backend,
            model_id=model_id,
            joint_model_search=joint_model_search,
            n_samples=n_samples,
            tokens_counter=tokens_counter,
            seed=difficulty_seed,
            gate_batch_size=effective_gate_batch,
            gate_min_extra_solved=gate_min_extra_solved,
            max_history_tokens=max_history_tokens,
            reflect_max_failures=reflect_max_failures,
            reflect_max_successes=reflect_max_successes,
            reflect_leaderboard_size=reflect_leaderboard_size,
            round_trace_dump=round_trace_dump,
            round_trace_mode=round_trace_mode,
            round_trace_full_on_error=round_trace_full_on_error,
            trace_path=trace_path,
            difficulty_group=display_difficulty_group or difficulty,
            problem_type=problem_type,
            history_pack_by_group=history_pack_by_group,
            fix_instruction=fix_instruction,
            fix_sampling=fix_sampling,
        )
        # Disabled by default for every mode, including agent-repair (SWE-bench):
        # a nonzero default here would let the search stop after N rejected
        # rounds regardless of how much token budget remains, silently giving
        # SWE-bench COMPAS a much shallower search than EcoTune/PromiseTune,
        # which have no equivalent early-stop and always spend their full
        # budget. All methods must have equal opportunity to use the same
        # budget -- set COMPAS_PHASE2_MAX_REJECTED_REFLECTIONS explicitly if a
        # round cap is ever wanted again.
        rejected_reflection_limit = int(
            os.environ.get("COMPAS_PHASE2_MAX_REJECTED_REFLECTIONS", "0")
        )
        reflection_call_limit = int(os.environ.get("COMPAS_PHASE2_MAX_REFLECTION_CALLS", "0"))
        stop_after_accepted = os.environ.get("COMPAS_PHASE2_STOP_AFTER_ACCEPTED", "0") == "1"
        stopper = _CompositeStopper(
            TokenBudgetStopper(tokens_counter, budget),
            AgentNoAcceptanceStopper(adapter, rejected_reflection_limit),
            AgentReflectionCallStopper(adapter, reflection_call_limit),
            AgentAcceptedCandidateStopper(adapter, stop_after_accepted),
        )

        trainset = _build_phase2_items(problems, difficulty)
        valset = _build_phase2_items(holdout_problems, difficulty)
        if not valset:
            # Very small smoke groups can have no separate holdout. GEPA's
            # objective frontier still needs a non-empty validation set, so use
            # the train items only for this preflight case and mark it clearly.
            valset = list(trainset)
            split_metadata["by_difficulty"][difficulty]["valset_fallback_to_trainset"] = True
            print(
                f"[Phase2-joint] difficulty={display_label} validation fallback: "
                "holdout empty; using trainset for objective frontier",
                flush=True,
            )
        else:
            split_metadata["by_difficulty"][difficulty]["valset_fallback_to_trainset"] = False

        # Seed candidate: if history proves a real candidate already solved
        # problems in this group, start the search from that candidate instead
        # of the blank default -- never make reflection re-derive from scratch
        # something we already have concrete, working proof of.
        history_group_id = f"difficulty_{difficulty}__type_{problem_type}"
        history_rows = []
        if isinstance(history_pack_by_group, dict):
            maybe_rows = history_pack_by_group.get(history_group_id, [])
            if isinstance(maybe_rows, list):
                history_rows = [row for row in maybe_rows if isinstance(row, dict)]
        seed_candidate = _seed_candidate(fix_sampling=fix_sampling)
        if joint_model_search:
            seed_candidate["model_id"] = model_id
        trainset_problem_ids = {
            str(item.get("problem_id") if isinstance(item, dict) else getattr(item, "problem_id", ""))
            for item in trainset
        }
        known_good_candidates = (
            _successful_historical_candidates(
                history_rows, top_n=3, allowed_problem_ids=trainset_problem_ids,
                required_model_id=model_id, difficulty=difficulty,
            )
            if not fix_sampling
            else []
        )
        concrete_good_candidates = [
            kg for kg in known_good_candidates
            if kg["problem_ids"] != ["(group-aggregate evidence)"]
        ]
        if concrete_good_candidates:
            best = concrete_good_candidates[0]
            seed_candidate = dict(best["candidate"])
            if joint_model_search:
                seed_candidate.setdefault("model_id", model_id)
            print(
                f"[Phase2-joint] difficulty={display_label} seeding from a known-"
                f"successful candidate: solved {best['n_solved']} problem(s) "
                f"historically ({best['problem_ids']})",
                flush=True,
            )
        elif known_good_candidates:
            # Aggregate-only credit (no problem_id attribution) means this
            # candidate has zero per-problem trace rows in the history pack,
            # so it can never satisfy the history-first cache-coverage check
            # below -- seeding from it would guarantee a hard abort under
            # COMPAS_PHASE2_REQUIRE_HISTORY_FIRST_CACHE=1. Keep the plain
            # default as the seed instead.
            print(
                f"[Phase2-joint] difficulty={display_label} known-good candidate(s) have "
                "only aggregate-level evidence (no per-problem traces); not seeding from "
                "them to keep history-first cache coverage sound",
                flush=True,
            )
        incumbent_candidate: Optional[dict] = None
        incumbent_score: Optional[float] = None
        incumbent_cost: Optional[float] = None
        incumbent_status = "not_available"
        if concrete_good_candidates:
            # A tiny group may reuse its train set as validation.  Confirm each
            # external training problem once, rather than giving those tasks a
            # double vote merely because the objective needs a non-empty valset.
            confirmation_items = []
            seen_confirmation_problem_ids: set[str] = set()
            for item in [*trainset, *valset]:
                problem_id = str(
                    item.get("problem_id", "") if isinstance(item, dict)
                    else getattr(item, "problem_id", "")
                )
                if problem_id and problem_id in seen_confirmation_problem_ids:
                    continue
                if problem_id:
                    seen_confirmation_problem_ids.add(problem_id)
                confirmation_items.append(item)
            default_candidate = _seed_candidate(fix_sampling=fix_sampling)
            incumbent_scores: list[float] = []
            default_scores: list[float] = []
            incumbent_costs: list[float] = []
            incumbent_regressions: list[int] = []
            for _ in range(2):
                # Both default and the incumbent are backed by results we
                # already trust (default's persistent 44/44 cache; the
                # incumbent's own historical evidence that seeded it in the
                # first place) -- reuse cache for both rather than forcing an
                # expensive fresh re-run of work already on record.
                adapter._force_no_cache_once = False
                default_eval = adapter.evaluate(confirmation_items, default_candidate, capture_traces=True)
                adapter._force_no_cache_once = False
                incumbent_eval = adapter.evaluate(confirmation_items, seed_candidate, capture_traces=True)
                default_scores.append(float(sum(default_eval.scores or [])) / max(1, len(default_eval.scores or [])))
                incumbent_scores.append(float(sum(incumbent_eval.scores or [])) / max(1, len(incumbent_eval.scores or [])))
                incumbent_costs.append(float(_sum_eval_cost(incumbent_eval) or adapter.get_avg_tokens(seed_candidate)))
                incumbent_regressions.append(sum(
                    1
                    for default_score, incumbent_score_value in zip(default_eval.scores or [], incumbent_eval.scores or [])
                    if float(default_score or 0.0) >= 0.999 and float(incumbent_score_value or 0.0) < 0.999
                ))
            incumbent_status = _incumbent_confirmation_status(
                incumbent_scores,
                default_scores,
                incumbent_regressions,
            )
            split_metadata["by_difficulty"].setdefault(difficulty, {})["historical_incumbent"] = {
                "candidate": dict(seed_candidate),
                "historical_solved": int(best["n_solved"]),
                "historical_problem_ids": list(best["problem_ids"]),
                "incumbent_scores": incumbent_scores,
                "default_scores": default_scores,
                "incumbent_regressions": incumbent_regressions,
                "status": incumbent_status,
            }
            adapter._write_round_checkpoint({
                "stage": "historical_incumbent_confirmation",
                "difficulty": difficulty,
                "status": incumbent_status,
                "n_problems": len(confirmation_items),
                "incumbent_scores": incumbent_scores,
                "default_scores": default_scores,
                "incumbent_regressions": incumbent_regressions,
            })
            if incumbent_status != "rejected":
                incumbent_candidate = dict(seed_candidate)
                incumbent_score = float(statistics.median(incumbent_scores))
                incumbent_cost = float(statistics.median(incumbent_costs))
            print(
                f"[Phase2-joint] difficulty={display_label} historical incumbent "
                f"status={incumbent_status} scores={incumbent_scores} "
                f"default={default_scores} regressions={incumbent_regressions}",
                flush=True,
            )
        if history_rows:
            print(
                f"[Phase2-joint] difficulty={display_label} type={problem_type} "
                f"history_context_rows={len(history_rows)} seed=default_t0p{_initial_seed_top_p()}",
                flush=True,
            )

        module_selector = _joint_module_selector

        history_first_enabled = (
            _agent_repair_mode()
            and os.environ.get("COMPAS_PHASE2_HISTORY_FIRST_REFLECTION", "0") == "1"
            and bool(history_rows)
        )
        require_history_first_cache = (
            _agent_repair_mode()
            and os.environ.get("COMPAS_PHASE2_REQUIRE_HISTORY_FIRST_CACHE", "0") == "1"
        )
        if history_first_enabled:
            split_metadata["by_difficulty"].setdefault(difficulty, {})
            history_first_cache_covered = bool(
                adapter._history_can_cover_batch(trainset, seed_candidate)
            )
            split_metadata["by_difficulty"][difficulty].update({
                "history_first_reflection": True,
                "history_first_rows": len(history_rows),
                "history_first_cache_covered": history_first_cache_covered,
            })
            if history_first_cache_covered:
                adapter._last_batch = list(trainset)
                print(
                    f"[Phase2-joint] difficulty={display_label} history-first reflection: "
                    f"cached_parent_rows={len(trainset)}",
                    flush=True,
                )
                proposed_candidate = adapter.propose_new_texts(
                    seed_candidate,
                    {_JOINT_TARGET: []},
                    (["model_id"] if joint_model_search else []) + list(_JOINT_UPDATE_COMPONENTS),
                )
                accepted_rows = [
                    row for row in adapter.target_perf_history
                    if bool(row.get("accepted"))
                ]
                accepted = bool(accepted_rows)
                pareto: list[tuple] = []
                if accepted:
                    last = accepted_rows[-1]
                    score = float(
                        last.get("gate_ratio")
                        if last.get("gate_ratio") is not None
                        else last.get("mini_ratio", 0.0)
                    )
                    cost = float(
                        last.get("gate_new_cost")
                        if last.get("gate_new_cost") is not None
                        else last.get("mini_new_cost", adapter.get_avg_tokens(proposed_candidate))
                    )
                    joint_cand = adapter._dict_to_joint_candidate(proposed_candidate)
                    pareto = _update_pareto_joint(
                        pareto,
                        joint_cand,
                        score,
                        cost,
                    )
                    cfg = joint_cand.to_pipeline_config(model_id)
                    config_registry[cfg.config_id] = cfg
                pareto_by_difficulty[difficulty] = pareto
                accepted_signatures_by_difficulty[difficulty] = {
                    _joint_candidate_signature(row[0]) for row in pareto
                } if accepted else set()
                tokens_by_difficulty[difficulty] = tokens_counter[0]
                split_metadata["by_difficulty"][difficulty].update({
                    "history_first_accepted": accepted,
                    "history_first_reflect_calls": adapter.reflect_calls,
                    "history_first_tokens_used": tokens_counter[0],
                    "history_first_pareto_size": len(pareto),
                })
                print(
                    f"[Phase2-joint] difficulty={display_label} history-first done: "
                    f"accepted={accepted} pareto_size={len(pareto)} "
                    f"tokens_used={tokens_counter[0]:,} reflect_calls={adapter.reflect_calls}",
                    flush=True,
                )
                if accepted:
                    continue
                print(
                    f"[Phase2-joint] difficulty={display_label} history-first produced no accepted "
                    "candidate; falling through to regular phase-2 search",
                    flush=True,
                )
            else:
                print(
                    f"[Phase2-joint] difficulty={display_label} history-first skipped: "
                    "cache does not cover the current mini-batch",
                    flush=True,
                )
            if require_history_first_cache and not history_first_cache_covered:
                missing_ids = [
                    str(item.get("problem_id") if isinstance(item, dict) else getattr(item, "problem_id", ""))
                    for item in trainset
                    if not adapter._history_can_cover_batch([item], seed_candidate)
                ]
                raise RuntimeError(
                    "COMPAS_PHASE2_REQUIRE_HISTORY_FIRST_CACHE=1 but cached default rows "
                    f"do not cover difficulty={display_label}; missing_parent_rows={missing_ids[:20]}"
                )
        elif require_history_first_cache:
            raise RuntimeError(
                "COMPAS_PHASE2_REQUIRE_HISTORY_FIRST_CACHE=1 but history-first reflection "
                f"is not available for difficulty={display_label}; history_rows={len(history_rows)}"
            )

        result = _phase2_optimize(
            seed_candidate=seed_candidate,
            trainset=trainset,
            valset=valset,
            adapter=adapter,
            reflection_lm=None,
            frontier_type="objective",
            reflection_minibatch_size=effective_mini_batch,
            candidate_selection_strategy="pareto",
            module_selector=module_selector,
            stop_callbacks=stopper,
            seed=difficulty_seed,
            display_progress_bar=False,
            track_best_outputs=False,
        )

        print(
            f"[Phase2-joint] difficulty={display_label} done: "
            f"candidates={result.num_candidates} tokens_used={tokens_counter[0]:,} "
            f"reflect_calls={adapter.reflect_calls}",
            flush=True,
        )
        if (
            rejected_reflection_limit > 0
            and adapter.reflect_calls >= rejected_reflection_limit
            and not any(bool(row.get("accepted")) for row in adapter.target_perf_history)
        ):
            print(
                f"[Phase2-joint] difficulty={display_label} early_stop=no_accepted_candidate "
                f"after_reflect_calls={adapter.reflect_calls}",
                flush=True,
            )

        # Build Pareto for this difficulty
        pareto: list[tuple] = []
        for i, cand_dict in enumerate(result.candidates):
            avg_pass = (
                result.val_aggregate_scores[i]
                if i < len(result.val_aggregate_scores) else 0.0
            )
            avg_tokens = adapter.get_avg_tokens(cand_dict)
            joint_cand = adapter._dict_to_joint_candidate(cand_dict)
            pareto = _update_pareto_joint(pareto, joint_cand, avg_pass, avg_tokens)

        accepted_pareto, accepted_signatures = _accepted_target_history_pareto(adapter)
        for joint_cand, avg_pass, avg_tokens, _ in accepted_pareto:
            pareto = _update_pareto_joint(pareto, joint_cand, avg_pass, avg_tokens)

        # Neither a historical seed nor COMPAS's strict accept gate gave us
        # something to deploy -- before falling all the way back to blank
        # Default, try every remaining candidate source we have, in priority
        # order, confirming each the same safe way the historical incumbent
        # above is confirmed (two fresh, cache-bypassed comparisons against
        # Default, rejected on any regression). Stop at the first one that
        # survives. This is what stops a group with no usable per-problem
        # history but *some* other real evidence (this run's own search, the
        # untouched seed itself, or aggregate-only historical evidence) from
        # deploying Default anyway.
        if incumbent_candidate is None and not accepted_signatures:
            probe_options: list[tuple[str, dict]] = []
            if result.candidates:
                best_idx, best_score = None, -1.0
                for i in range(1, len(result.candidates)):
                    score_i = result.val_aggregate_scores[i] if i < len(result.val_aggregate_scores) else 0.0
                    if score_i > best_score + 1e-9:
                        best_score, best_idx = score_i, i
                seed_score = result.val_aggregate_scores[0] if result.val_aggregate_scores else 0.0
                if best_idx is not None and best_score > seed_score + 1e-9:
                    probe_options.append(("best-found", result.candidates[best_idx]))
                # The untouched seed itself deserves a shot too -- e.g. it's
                # already perfect and nothing needed to beat it, but it was
                # never a historical incumbent or formally "accepted", so a
                # group whose seed already solves everything shouldn't end
                # up running literal Default (a different config) just
                # because nothing needed to reflect on it.
                if seed_score > 1e-9:
                    probe_options.append(("seed-itself", result.candidates[0]))
            if (
                adapter._best_seen_candidate is not None
                and adapter._best_seen_score > 1e-9
                and not any(
                    dict(adapter._best_seen_candidate) == dict(cand)
                    for _, cand in probe_options
                )
            ):
                probe_options.append(("best-seen-mini-batch", dict(adapter._best_seen_candidate)))
            # Aggregate-only historical evidence (candidate scored well
            # historically, but without exact per-problem overlap with this
            # run's specific pool) was previously never even tried -- worth
            # a shot via the same safe confirmation rather than discarding
            # it outright, as long as it's real, ranked evidence (top of
            # known_good_candidates), not just made up.
            aggregate_only_candidates = [
                kg for kg in known_good_candidates if kg not in concrete_good_candidates
            ]
            if aggregate_only_candidates:
                probe_options.append(("aggregate-historical", dict(aggregate_only_candidates[0]["candidate"])))

            for probe_label, candidate_probe in probe_options:
                probe_confirmation_items = []
                seen_probe_ids: set[str] = set()
                for item in [*trainset, *valset]:
                    pid = str(
                        item.get("problem_id", "") if isinstance(item, dict)
                        else getattr(item, "problem_id", "")
                    )
                    if pid and pid in seen_probe_ids:
                        continue
                    if pid:
                        seen_probe_ids.add(pid)
                    probe_confirmation_items.append(item)
                probe_default_candidate = _seed_candidate(fix_sampling=fix_sampling)
                probe_scores: list[float] = []
                probe_default_scores: list[float] = []
                probe_costs: list[float] = []
                probe_regressions: list[int] = []
                for _ in range(2):
                    adapter._force_no_cache_once = False
                    probe_default_eval = adapter.evaluate(
                        probe_confirmation_items, probe_default_candidate, capture_traces=True
                    )
                    adapter._force_no_cache_once = False
                    probe_eval = adapter.evaluate(probe_confirmation_items, candidate_probe, capture_traces=True)
                    probe_default_scores.append(
                        float(sum(probe_default_eval.scores or [])) / max(1, len(probe_default_eval.scores or []))
                    )
                    probe_scores.append(
                        float(sum(probe_eval.scores or [])) / max(1, len(probe_eval.scores or []))
                    )
                    probe_costs.append(float(_sum_eval_cost(probe_eval) or adapter.get_avg_tokens(candidate_probe)))
                    probe_regressions.append(sum(
                        1
                        for default_score, probe_score_value in zip(
                            probe_default_eval.scores or [], probe_eval.scores or []
                        )
                        if float(default_score or 0.0) >= 0.999 and float(probe_score_value or 0.0) < 0.999
                    ))
                probe_status = _incumbent_confirmation_status(
                    probe_scores, probe_default_scores, probe_regressions
                )
                print(
                    f"[Phase2-joint] difficulty={display_label} {probe_label} candidate "
                    f"confirmation status={probe_status} scores={probe_scores} "
                    f"default={probe_default_scores} regressions={probe_regressions}",
                    flush=True,
                )
                if probe_status != "rejected":
                    incumbent_candidate = dict(candidate_probe)
                    incumbent_score = float(statistics.median(probe_scores))
                    incumbent_cost = float(statistics.median(probe_costs))
                    break

        if incumbent_candidate is not None:
            confirmed_incumbent_by_difficulty[difficulty] = (
                dict(incumbent_candidate),
                float(incumbent_score or 0.0),
                float(incumbent_cost or adapter.get_avg_tokens(incumbent_candidate)),
            )

        # A historical candidate (or best-found candidate above) that
        # survived two fresh, cache-bypassed comparisons is a deployable
        # incumbent.  If reflection produced no accepted replacement,
        # retain it for the final replay instead of silently falling back
        # to the generic default.
        if incumbent_candidate is not None and not accepted_signatures:
            incumbent_joint = adapter._dict_to_joint_candidate(incumbent_candidate)
            incumbent_signature = _joint_candidate_signature(incumbent_joint)
            pareto = [(
                incumbent_joint,
                float(incumbent_score or 0.0),
                float(incumbent_cost or adapter.get_avg_tokens(incumbent_candidate)),
                incumbent_signature,
            )]
            accepted_signatures = {incumbent_signature}
            split_metadata["by_difficulty"].setdefault(difficulty, {}).setdefault(
                "historical_incumbent", {}
            )["selected_for_replay"] = True
            print(
                f"[Phase2-joint] difficulty={display_label} retaining historical "
                f"incumbent for replay (status={incumbent_status}; "
                "no newly accepted reflection candidate)",
                flush=True,
            )

        # Fallback: seed candidate if pareto is empty. Records the seed's
        # real valset score and real average cost -- not a hardcoded
        # 0.0/1,000,000 placeholder, which lied about the seed's actual
        # performance in split_metadata/pareto_by_difficulty even though
        # this entry is never marked "accepted" and so never survives the
        # final front-selection stage below (that stage decides Default
        # vs deploy; this fallback only affects what gets *recorded*).
        if not pareto:
            init_cand = adapter._dict_to_joint_candidate(seed_candidate)
            real_seed_score = result.val_aggregate_scores[0] if result.val_aggregate_scores else 0.0
            real_seed_cost = adapter.get_avg_tokens(seed_candidate)
            pareto = [(init_cand, float(real_seed_score), float(real_seed_cost), _joint_candidate_signature(init_cand))]

        pareto_by_difficulty[difficulty] = pareto
        accepted_signatures_by_difficulty[difficulty] = accepted_signatures
        tokens_by_difficulty[difficulty] = tokens_counter[0]

        for cand_entry, _, _, _ in pareto:
            cfg = cand_entry.to_pipeline_config(model_id)
            config_registry[cfg.config_id] = cfg

        print(
            f"[Phase2-joint] difficulty={display_label} pareto_size={len(pareto)} "
            f"tokens_used={tokens_counter[0]:,}",
            flush=True,
        )

    # Build per-difficulty Pareto fronts JSON
    router = COMPASRouter()
    pareto_fronts_json: dict[str, list] = {}
    for difficulty in problems_by_difficulty.keys():
        group_id = f"difficulty_{difficulty}"
        pareto = pareto_by_difficulty.get(difficulty, [])
        accepted_signatures = accepted_signatures_by_difficulty.get(difficulty, set())
        global_front = [
            {
                "config_id": c.to_pipeline_config(model_id).config_id,
                "pass_at_1": p,
                "cost": t,
                "accepted": sig in accepted_signatures,
            }
            for c, p, t, sig in pareto
        ]
        front = router._compute_pareto_front(global_front)
        accepted_front = [row for row in global_front if bool(row.get("accepted"))]
        if accepted_front:
            if not any(bool(row.get("accepted")) for row in front):
                front = router._compute_pareto_front(accepted_front)
        else:
            confirmed = confirmed_incumbent_by_difficulty.get(difficulty)
            if confirmed is not None:
                cand_dict, cand_score, cand_cost = confirmed
                joint_cand = adapter._dict_to_joint_candidate(cand_dict)
                cfg = joint_cand.to_pipeline_config(model_id)
                config_registry[cfg.config_id] = cfg
                front = [{
                    "config_id": cfg.config_id,
                    "pass_at_1": cand_score,
                    "cost": cand_cost,
                    "accepted": True,
                }]
                print(
                    f"[Phase2-joint] {group_id} recovered a confirmed incumbent "
                    "that the normal retention path lost (last-resort safety "
                    f"net) -- deploying it instead of Default (score={cand_score:.3f})",
                    flush=True,
                )
            else:
                front = []
                seed_row_score = global_front[0]["pass_at_1"] if global_front else 0.0
                print(
                    f"[Phase2-joint] {group_id} WARNING: falling back to Default -- "
                    f"no candidate was ever accepted for this group "
                    f"(seed's own recorded score was {seed_row_score:.3f}, "
                    f"{len(global_front)} candidate(s) considered, none accepted).",
                    flush=True,
                )
        pareto_fronts_json[group_id] = front

    return (
        pareto_by_difficulty,
        pareto_fronts_json,
        config_registry,
        tokens_by_difficulty,
        split_metadata["by_difficulty"],
    )
