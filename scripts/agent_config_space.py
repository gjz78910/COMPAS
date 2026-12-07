"""Config space for SWE-bench agent tuner baselines (EcoTune, PromiseTune).

The agent's COMPAS search tunes free-text `instruction_prefix` + sampling only
(see src/agent_evaluator.py), not a fixed template grid like LiveCodeBench.
This module defines a small hand-authored instruction-variant library so the
LCB tuner baselines (which assume a template grid) can be ported: each variant
gets a descriptive id stored in PipelineConfig.template_id, with the actual
prompt text carried in instruction_prefix.
"""

from __future__ import annotations

from itertools import product

from src.config import PipelineConfig

AGENT_INSTRUCTION_VARIANTS: dict[str, str] = {
    "targeted-patch": (
        "Fix the failing issue with the smallest possible patch. Be direct: "
        "locate the faulty code, change only what is necessary, and verify "
        "the fix addresses the reported behavior."
    ),
    "root-cause-planning": (
        "Before editing, reason step by step about the root cause of the "
        "issue, the affected code paths, and why the current behavior is "
        "wrong. Only after that analysis, make the minimal edit that fixes it."
    ),
    "unified-diff": (
        "Produce a patch in unified diff format. Keep the diff minimal and "
        "self-contained: touch only the lines required to resolve the issue, "
        "and avoid unrelated formatting or refactoring changes."
    ),
    "minimal-diff": (
        "Prioritize the smallest possible diff. Prefer a one-line or few-line "
        "fix over a broader rewrite, even if a larger refactor would also work. "
        "Only expand the change if a minimal fix cannot resolve the issue."
    ),
}


def build_agent_config_library(
    model_ids: list[str],
    sampling_ids: list[str],
    instruction_variants: dict[str, str] = AGENT_INSTRUCTION_VARIANTS,
) -> list[PipelineConfig]:
    """Build the agent tuner config library: model x instruction-variant x sampling.

    template_id carries the descriptive variant id (e.g. "targeted-patch");
    strategy_id is fixed at "single_pass" (unused placeholder in agent mode);
    instruction_prefix carries the actual variant text.
    """
    configs = []
    for mid, (variant_id, variant_text), sid in product(
        model_ids, instruction_variants.items(), sampling_ids
    ):
        configs.append(
            PipelineConfig(
                model_id=mid,
                template_id=variant_id,
                strategy_id="single_pass",
                sampling_id=sid,
                instruction_prefix=variant_text,
            )
        )
    return configs
