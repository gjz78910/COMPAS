"""Ablation study configuration for COMPAS experiments.

Usage:
    from src.compas_ablation import parse_ablate_arg, build_runner_kwargs

    ablation = parse_ablate_arg("history-pack,gate")
    kwargs = build_runner_kwargs(ablation, base_kwargs)
    run_compas_search(train_problems, **kwargs)
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Tables 6 and 7. Each switch isolates a search component or a grouping choice.

VALID_COMPONENTS: frozenset[str] = frozenset({
    "history-pack",        # disable phase-2 history pack (start from zero_shot seed only)
    "no-prompt-opt",       # fix instruction; evolve sampling params only
    "no-sampling-opt",     # fix sampling; evolve instruction only
    "no-difficulty-grouping",  # merge all difficulties into one group per type
    "no-type-grouping",    # merge all problem types into one group per difficulty
    "no-model-selection",  # skip Stage 1 model selection (multi-model pool only)
    "gate",                # disable acceptance gate (always accept new candidates)
    "reflection-context",  # remove history/leaderboard from reflection LLM context
})


@dataclass(frozen=True)
class AblationConfig:
    components: frozenset[str] = field(default_factory=frozenset)

    def __contains__(self, item: str) -> bool:
        return item in self.components

    def __repr__(self) -> str:
        if not self.components:
            return "AblationConfig(none)"
        return f"AblationConfig({', '.join(sorted(self.components))})"


def parse_ablate_arg(arg: str) -> AblationConfig:
    """Parse a comma-separated ablation string into an AblationConfig.

    Args:
        arg: Comma-separated component names, e.g. "history-pack,gate".
             Empty string produces an empty (no-op) config.

    Raises:
        ValueError: If any component name is not in VALID_COMPONENTS.
    """
    parts: set[str] = {c.strip() for c in arg.split(",") if c.strip()}
    unknown = parts - VALID_COMPONENTS
    if unknown:
        raise ValueError(
            f"Unknown --phase2-ablate component(s): {sorted(unknown)}. "
            f"Valid components: {sorted(VALID_COMPONENTS)}"
        )
    return AblationConfig(components=frozenset(parts))


def build_runner_kwargs(config: AblationConfig, base_kwargs: dict) -> dict:
    """Return a copy of base_kwargs with ablation overrides applied.

    Only keys that are valid parameters of run_compas_search are overridden.
    All ablation defaults preserve the full COMPAS behaviour when the
    corresponding component is NOT in config.
    """
    kw = dict(base_kwargs)

    if "history-pack" in config:
        kw["phase2_history_pack_path"] = None

    if "gate" in config:
        kw["phase2_gate_min_extra_solved"] = 0

    if "reflection-context" in config:
        kw["phase2_reflect_max_failures"] = 0
        kw["phase2_reflect_max_successes"] = 0
        kw["phase2_reflect_leaderboard_size"] = 0

    if "no-model-selection" in config:
        kw["stage1_budget_share"] = 0.0

    if "no-prompt-opt" in config:
        kw["fix_instruction"] = True

    if "no-sampling-opt" in config:
        kw["fix_sampling"] = True

    if "no-difficulty-grouping" in config:
        kw["group_by_difficulty"] = False

    if "no-type-grouping" in config:
        kw["group_by_type"] = False

    return kw
