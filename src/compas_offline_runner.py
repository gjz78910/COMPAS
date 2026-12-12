"""COMPAS offline search runner: hierarchical model-selection + phase-2 joint search (run_compas_search)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from typing import Callable, Optional

import numpy as np

from src.compas_offline_core import (
    DIFFICULTY_ORDER,
    DIFFICULTY_WEIGHTS,
    GroupSpec,
    allocate_weighted_tokens,
    build_model_probe_groups,
)
from src.config import (
    MODEL_REGISTRY,
    PipelineConfig,
    SamplingParams,
)
from src.data import CodeProblem, load_mbpp_few_shot_examples
from src.evaluation_dataset import EvaluationDataset, get_dataset
from src.evaluator import create_evaluator as create_evaluator_shared


DEFAULT_PHASE2_HISTORY_PACK_PATH = "results/seed_history/phase2_history_pack.json"


def create_evaluator(
    model_id: str,
    few_shot_examples: Optional[list[dict]] = None,
    dataset: Optional[EvaluationDataset] = None,
    experiment_name: Optional[str] = None,
) -> Callable:
    """Create evaluator for NSGA-II phases."""
    return create_evaluator_shared(
        model_id=model_id,
        few_shot_examples=few_shot_examples,
        use_flash_attention=False,
        use_quantization=None,
        dataset=dataset,
        experiment_name=experiment_name,
    )


# Stage 2. Load prior search feedback to seed reflection for the current group.
def _load_phase2_history_pack(path: str) -> dict[str, list[dict]]:
    if not path:
        return {}
    if not os.path.exists(path):
        print(f"[Phase2-history] WARNING: history pack file not found: {path}", flush=True)
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except Exception as exc:
        print(f"[Phase2-history] WARNING: failed to parse history pack file: {exc}", flush=True)
        return {}

    if not isinstance(payload, dict):
        print("[Phase2-history] WARNING: invalid history pack payload (not an object)", flush=True)
        return {}

    setup_key = str(os.environ.get("COMPAS_PHASE2_HISTORY_SETUP_KEY", "") or "").strip()

    def _matching_rows(rows: list[dict]) -> list[dict]:
        if not setup_key:
            return [row for row in rows if isinstance(row, dict)]
        kept: list[dict] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            row_setup = str(row.get("setup_key") or payload.get("setup_key") or "").strip()
            if row_setup == setup_key:
                kept.append(row)
        return kept

    out: dict[str, list[dict]] = {}
    by_group = payload.get("by_group")
    if isinstance(by_group, dict):
        for difficulty in DIFFICULTY_ORDER:
            for test_type in ("functional", "stdin", "all"):
                group_id = f"difficulty_{difficulty}__type_{test_type}"
                rows = by_group.get(group_id, [])
                out[group_id] = _matching_rows(rows) if isinstance(rows, list) else []
        return out

    # Backward-compatible fallback (difficulty-only payload).
    by_diff = payload.get("by_difficulty", {})
    if isinstance(by_diff, dict):
        for difficulty in DIFFICULTY_ORDER:
            rows = by_diff.get(difficulty, [])
            normalized = _matching_rows(rows) if isinstance(rows, list) else []
            for test_type in ("functional", "stdin", "all"):
                out[f"difficulty_{difficulty}__type_{test_type}"] = list(normalized)
        return out

    print("[Phase2-history] WARNING: invalid history pack payload (missing by_group/by_difficulty)", flush=True)
    return out




def _resolve_history_pack_for_active_groups(
    *,
    active_group_ids: set[str],
    requested_path: Optional[str],
    default_path: str = DEFAULT_PHASE2_HISTORY_PACK_PATH,
) -> tuple[dict[str, list[dict]], dict[str, str], Optional[str]]:
    """Resolve active-group history rows with requested-pack first, default fallback."""
    if not requested_path:
        return {}, {}, None

    requested_path = str(requested_path)
    requested_pack = _load_phase2_history_pack(requested_path) if os.path.exists(requested_path) else {}
    if not requested_pack:
        print(
            f"[Phase2-history] WARNING: requested pack unavailable/empty: {requested_path}",
            flush=True,
        )

    fallback_pack: dict[str, list[dict]] = {}
    default_abs = os.path.abspath(default_path)
    requested_abs = os.path.abspath(requested_path)
    if default_abs != requested_abs and os.path.exists(default_path):
        fallback_pack = _load_phase2_history_pack(default_path)
        if not fallback_pack:
            print(
                f"[Phase2-history] WARNING: default fallback pack unavailable/empty: {default_path}",
                flush=True,
            )

    resolved: dict[str, list[dict]] = {}
    source_by_group: dict[str, str] = {}
    missing: list[str] = []
    for gid in sorted(active_group_ids):
        rows = requested_pack.get(gid, [])
        if rows:
            resolved[gid] = list(rows)
            source_by_group[gid] = "requested_pack"
            continue
        fallback_rows = fallback_pack.get(gid, [])
        if fallback_rows:
            resolved[gid] = list(fallback_rows)
            source_by_group[gid] = "default_fallback"
            continue
        missing.append(gid)

    if missing:
        # Legitimate cold-start case (e.g. a grouping ablation that merges
        # groups into keys the pack was never populated for) rather than a
        # sign of corrupted/misconfigured data — degrade to no history for
        # just those groups instead of crashing the whole run.
        print(
            "[Phase2-history] WARNING: no history rows for active groups "
            f"{', '.join(missing)} in requested_path={requested_path} or "
            f"default_path={default_path}; starting these groups with no history",
            flush=True,
        )
        for gid in missing:
            resolved[gid] = []
            source_by_group[gid] = "none_cold_start"

    return resolved, source_by_group, requested_path






def _compas_p2_group_id(difficulty: str, test_type: str) -> str:
    return f"difficulty_{difficulty}__type_{test_type}"


def _compas_internal_difficulty(difficulty: str) -> str:
    return difficulty if difficulty in DIFFICULTY_ORDER else "Medium"


def _compas_internal_test_type(test_type: str) -> str:
    return test_type if test_type in {"functional", "stdin", "all"} else "functional"


def _ordered_p2_group_keys(groups_by_key: dict[tuple[str, str], list[CodeProblem]]) -> list[tuple[str, str]]:
    ordered: list[tuple[str, str]] = []
    for difficulty in DIFFICULTY_ORDER:
        for test_type in ("functional", "stdin", "all"):
            key = (difficulty, test_type)
            if key in groups_by_key:
                ordered.append(key)
    for key in (("Global", "all"), ("Global", "functional"), ("Global", "stdin")):
        if key in groups_by_key and key not in ordered:
            ordered.append(key)
    for key in sorted(groups_by_key):
        if key not in ordered:
            ordered.append(key)
    return ordered


def _cap_phase2_problem_group(problems: list, max_probs: int, rng: random.Random) -> list:
    """Budget cap for phase-2 search without destroying deterministic failure-rich order."""
    if len(problems) <= max_probs:
        return list(problems)
    if os.environ.get("COMPAS_PHASE2_FAILURE_RICH_ORDER", "0") == "1":
        return list(problems)[:max_probs]
    return rng.sample(list(problems), max_probs)


def _phase2_budget_cap_size(
    *,
    group_size: int,
    budget_tokens: int,
    avg_tokens_per_eval: int,
    target_epochs: int,
    mini_batch_size: int,
    gate_batch_size: int,
) -> int:
    """Cap phase-2 tasks while preserving enough tasks for mini plus gate."""
    min_group_size = max(
        int(mini_batch_size),
        int(mini_batch_size) + max(0, int(gate_batch_size)),
    )
    if (
        int(budget_tokens) <= 0
        or int(avg_tokens_per_eval) <= 0
        or int(group_size) <= min_group_size
    ):
        return int(group_size)
    budget_cap = int(
        int(budget_tokens)
        / (int(avg_tokens_per_eval) * max(1, int(target_epochs)))
    )
    return min(int(group_size), max(min_group_size, budget_cap))


# Appendix E.2. Bound both batches by the available tasks and the group's remaining budget.
def _phase2_safe_batch_sizes(
    *,
    budget_tokens: int,
    avg_tokens_per_eval: int,
    mini_batch_size: int,
    gate_batch_size: int,
    min_batch_size: int = 4,
) -> tuple[int, int]:
    """Shrink mini/gate batch sizes so one phase-2 iteration fits the group's budget."""
    mini_batch_size = int(mini_batch_size)
    gate_batch_size = int(gate_batch_size)
    if int(budget_tokens) <= 0 or int(avg_tokens_per_eval) <= 0:
        return mini_batch_size, gate_batch_size
    per_eval_cost = 2 * int(avg_tokens_per_eval)
    max_total_batch = max(
        2 * min_batch_size,
        int(budget_tokens) // per_eval_cost,
    )
    current_total = mini_batch_size + gate_batch_size
    if current_total <= max_total_batch:
        return mini_batch_size, gate_batch_size
    scale = max_total_batch / current_total
    safe_mini = max(min_batch_size, int(mini_batch_size * scale))
    safe_gate = max(min_batch_size, int(gate_batch_size * scale))
    return safe_mini, safe_gate










def _default_phase2_max_batch_total(model_pool: list[str]) -> int:
    """8 normally; wider for Mistral-backed pools (see phase2_max_batch_total's
    docstring note on the call site) since an 8-problem group (6 train + 2
    holdout) was confirmed too noisy for the accept gate to generalize on
    Devstral -- 4 of 6 groups found nothing at all in a full run. Scoped to
    Mistral specifically (backend == "mistral_api") rather than applied
    everywhere, since DeepSeek/Qwen runs already have established, compared
    results at the size-8 pool and shouldn't shift underneath them.
    """
    is_mistral = any(
        getattr(MODEL_REGISTRY.get(mid), "backend", None) == "mistral_api"
        for mid in model_pool
    )
    return 10 if is_mistral else 8


# Figure 1. Probe the model pool first, then tune prompt and decoding for each group.
def run_compas_search(
    train_problems: list[CodeProblem],
    model_pool: Optional[list[str]] = None,
    n_samples: int = 1,
    output_dir: str = "results/compas",
    seed: int = 42,
    max_tokens: int = 0,
    stage1_budget_share: float = 0.10,
    experiment_name: str = "compas",
    evaluate_func_map: Optional[dict[str, Callable]] = None,
    initial_tokens: int = 0,
    count_cached_tokens: bool = True,
    strict_cache_replay: bool = False,
    problem_type: str = "functional",
    phase2_mini_batch_size: int = 20,
    phase2_gate_batch_size: int = 20,
    phase2_max_batch_total: Optional[int] = None,
    phase2_gate_min_extra_solved: int = 1,
    phase2_avg_tokens_per_eval: int = 8000,
    phase2_target_epochs: int = 2,
    phase2_reflect_max_failures: int = 10,
    phase2_reflect_max_successes: int = 10,
    phase2_reflect_leaderboard_size: int = 3,
    phase2_round_trace_dump: bool = True,
    phase2_round_trace_mode: str = "compact",
    phase2_round_trace_full_on_error: bool = True,
    phase2_history_pack_path: Optional[str] = DEFAULT_PHASE2_HISTORY_PACK_PATH,
    phase2_inline_history_pack_by_group: Optional[dict[str, list[dict]]] = None,
    fix_instruction: bool = False,
    fix_sampling: bool = False,
    group_by_difficulty: bool = True,
    group_by_type: bool = True,
    backend=None,
    joint_model_search: bool = False,
):
    """Run the COMPAS Framework offline search.

    Difficulty-Aware Search partitions tasks before two stages: Fast Model
    Selection fixes one model per group, then Joint Tuning evolves prompt and
    decoding settings while keeping a per-group quality-cost front.

    Motivation: template × temperature interaction strength = 0.116 (strongest
    pairwise interaction in DeepSeek data); fixing sampling during phase-2 evolution
    misses joint optima.  Both prompt and sampling must be tuned simultaneously.

    Non-thinking models only.
    """
    from src.config import assert_v3_model_valid
    from src.compas_phase2 import confirm_checkpoint_incumbent_only, run_compas_phase2_search

    if model_pool is None or not model_pool:
        raise ValueError("run_compas_search requires model_pool with at least one model")

    if phase2_max_batch_total is None:
        phase2_max_batch_total = _default_phase2_max_batch_total(model_pool)
        print(f"[Phase2] phase2_max_batch_total auto-resolved to {phase2_max_batch_total}", flush=True)

    # Only enforce thinking-model restriction when phase-2 search will actually run.
    # Pure replay runs (max_tokens=0) never invoke phase-2 search, so thinking models are allowed.
    if max_tokens > 0:
        for mid in model_pool:
            assert_v3_model_valid(mid)

    base_model_id = model_pool[0]

    random.seed(seed)
    np.random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    dataset = get_dataset()
    few_shot_examples = load_mbpp_few_shot_examples(n=3)

    offline_search_start = time.time()
    cumulative_tokens = [max(0, int(initial_tokens))]
    cumulative_time = [0.0]

    # Stage 1 implements Observation 2 with a bounded model probe; it is used
    # only when multiple models are available.
    if joint_model_search:
        if tuple(model_pool) != ("deepseek-v4-flash", "deepseek-v4-pro") or not (group_by_difficulty and group_by_type):
            raise ValueError("Joint model search requires the Flash/Pro pool and six task groups")
        stage1_budget_share = 0.0
    stage1_budget = int(max_tokens * stage1_budget_share) if (max_tokens > 0 and len(model_pool) > 1) else 0
    stage2_budget = max(0, max_tokens - stage1_budget) if max_tokens > 0 else 0

    print("=" * 80)
    print("COMPAS Offline Search (2-phase: Model Selection → Joint Phase-2 Search)")
    print("=" * 80)
    print(f"Model pool: {model_pool}")
    print(f"Base model: {base_model_id}")
    print(f"Problems: {len(train_problems)}  problem_type={problem_type}")
    print(f"n_samples: {n_samples}")
    if max_tokens > 0:
        print(f"Token budget: {max_tokens:,} (stage1={stage1_budget:,}, stage2={stage2_budget:,})")
    print(
        "Phase-2 cap: "
        f"avg_tokens_per_eval={phase2_avg_tokens_per_eval}, "
        f"target_epochs={phase2_target_epochs}"
    )
    history_pack_by_group: dict[str, list[dict]] = {}
    history_pack_source_by_group: dict[str, str] = {}
    history_pack_path = phase2_history_pack_path

    print("Step 1: Loading problems...")
    problems = list(train_problems)
    print(f"  Loaded {len(problems)} problems")
    problem_ids = [p.problem_id for p in problems]

    def _normalize_test_type(problem: CodeProblem) -> str:
        tt = str(problem.test_type or "").strip().lower()
        if tt in {"functional", "stdin"}:
            return tt
        if problem.starter_code:
            return "functional"
        return "stdin"

    # Build difficulty groups
    model_probe_groups = build_model_probe_groups(problems)
    problems_by_difficulty: dict[str, list] = {
        g.difficulty: g.problems for g in model_probe_groups
    }

    # Create evaluators
    print("Step 2: Creating evaluators...")
    evaluators: dict[str, Callable] = {}
    for mid in model_pool:
        if evaluate_func_map and mid in evaluate_func_map:
            evaluators[mid] = evaluate_func_map[mid]
        else:
            evaluators[mid] = create_evaluator(
                model_id=mid,
                few_shot_examples=few_shot_examples,
                dataset=dataset,
                experiment_name=experiment_name,
            )
    base_evaluator = evaluators[base_model_id]

    # =========================================================================
    print("\n" + "=" * 80)
    print("Phase 1: Model Selection (per difficulty × test type)")
    print("=" * 80)
    # =========================================================================

    selected_model_by_group: dict[str, str] = {}
    selected_model_by_difficulty: dict[str, str] = {}
    stage1_metadata: dict = {"models_evaluated": list(model_pool), "stage1_tokens_used": 0}
    stage1_start_tokens = cumulative_tokens[0]

    phase1_group_order = [(d, tt) for d in DIFFICULTY_ORDER for tt in ("functional", "stdin")]
    problems_by_group: dict[tuple[str, str], list[CodeProblem]] = {}
    for difficulty, test_type in phase1_group_order:
        group_problems = [
            problem for problem in problems_by_difficulty.get(difficulty, [])
            if _normalize_test_type(problem) == test_type
        ]
        problems_by_group[(difficulty, test_type)] = group_problems

    # Always defined (even for a single-model pool, where Phase 1 is
    # trivially skipped) so Phase 2's group-pool setup can safely check it.
    phase1_probe_by_group: dict[tuple[str, str], list[CodeProblem]] = {}

    if joint_model_search or len(model_pool) <= 1:
        for difficulty, test_type in phase1_group_order:
            selected_model_by_group[f"difficulty_{difficulty}__type_{test_type}"] = base_model_id
        for difficulty in DIFFICULTY_ORDER:
            selected_model_by_difficulty[difficulty] = base_model_id
        print(
            f"  Single model pool: {base_model_id} selected for all difficulty×type groups.",
            flush=True,
        )
        stage1_metadata["skipped"] = True
    else:
        # Evaluate each model with default zero_shot+single_pass config per difficulty×type group
        default_sampling = SamplingParams(temperature=0.0, top_p=0.75)
        nonempty_phase1_groups = [
            (difficulty, test_type)
            for difficulty, test_type in phase1_group_order
            if problems_by_group.get((difficulty, test_type))
        ]
        phase1_probe_by_group: dict[tuple[str, str], list[CodeProblem]] = {}
        if stage1_budget > 0 and nonempty_phase1_groups:
            # Phase 1 is only for model selection. Keep the probe shared across
            # models and bounded so it cannot consume the Phase 2 search budget.
            # The default token estimate is intentionally conservative for LCB.
            est_tokens_per_eval = max(1, int(max(phase2_avg_tokens_per_eval, 3000)))
            max_total_problem_probes = max(
                len(nonempty_phase1_groups),
                stage1_budget // max(1, est_tokens_per_eval * len(model_pool)),
            )
            base_per_group = max(1, max_total_problem_probes // len(nonempty_phase1_groups))
            remainder = max(0, max_total_problem_probes - base_per_group * len(nonempty_phase1_groups))
            rng_p1 = random.Random(seed + 1701)
            for idx, (difficulty, test_type) in enumerate(nonempty_phase1_groups):
                probs = list(problems_by_group[(difficulty, test_type)])
                # Capped at the same ceiling as Stage 2's group pool (see
                # phase2_max_batch_total below) so the model-selection probe
                # and the prompt/config search pool can be the same problems
                # -- the model choice then gets validated on exactly the
                # problems it later tunes on, and Stage 2's baseline candidate
                # can reuse Stage 1's already-paid-for cache hits on overlap.
                max_for_group = min(8, base_per_group + (1 if idx < remainder else 0))
                if len(probs) > max_for_group:
                    probs = rng_p1.sample(probs, max_for_group)
                phase1_probe_by_group[(difficulty, test_type)] = probs
            print(
                "[Phase1] bounded model-selection probe: "
                f"budget={stage1_budget:,}, est_tokens_per_eval={est_tokens_per_eval:,}, "
                f"groups={len(nonempty_phase1_groups)}, "
                f"problems_per_model={sum(len(v) for v in phase1_probe_by_group.values())}",
                flush=True,
            )
        else:
            phase1_probe_by_group = {
                key: list(value) for key, value in problems_by_group.items()
            }
        model_cost_by_group: dict[str, dict[str, float]] = {}
        model_pass_by_group: dict[str, dict[str, float]] = {
            f"difficulty_{difficulty}__type_{test_type}": {}
            for difficulty, test_type in phase1_group_order
        }

        for difficulty, test_type in phase1_group_order:
            group_id = f"difficulty_{difficulty}__type_{test_type}"
            probs = phase1_probe_by_group.get((difficulty, test_type), [])
            if not probs:
                continue
            if stage1_budget > 0 and cumulative_tokens[0] - stage1_start_tokens >= stage1_budget:
                print(
                    f"  [Phase1] budget exhausted before {group_id}: "
                    f"used={cumulative_tokens[0] - stage1_start_tokens:,}/{stage1_budget:,}",
                    flush=True,
                )
                break

            group_stats = {
                mid: {"pass_total": 0.0, "count": 0, "tokens_total": 0}
                for mid in model_pool
            }
            group_stopped_for_budget = False
            for problem in probs:
                if stage1_budget > 0 and cumulative_tokens[0] - stage1_start_tokens >= stage1_budget:
                    group_stopped_for_budget = True
                    print(
                        f"  [Phase1] budget stop in {group_id}: "
                        f"used={cumulative_tokens[0] - stage1_start_tokens:,}/{stage1_budget:,}",
                        flush=True,
                    )
                    break
                # Evaluate each model on the same problem before checking the
                # next problem. This keeps model selection paired and fair while
                # bounding Phase 1 to at most one paired-probe overshoot.
                for mid in model_pool:
                    if mid not in evaluators:
                        evaluators[mid] = create_evaluator(
                            model_id=mid, few_shot_examples=few_shot_examples,
                            dataset=dataset, experiment_name=experiment_name,
                        )
                    eval_fn = evaluators[mid]
                    cfg = PipelineConfig(
                        model_id=mid,
                        template_id="zero_shot",
                        strategy_id="single_pass",
                        sampling_id=default_sampling.sampling_id,
                    )
                    try:
                        result = eval_fn(problem, cfg, n_samples)
                        if len(result) >= 1:
                            group_stats[mid]["pass_total"] += float(result[0])
                            if len(result) >= 2:
                                tok = int(result[1])
                                cumulative_tokens[0] += tok
                                group_stats[mid]["tokens_total"] += tok
                            group_stats[mid]["count"] += 1
                    except Exception as e:
                        print(
                            f"  [Phase1] eval error {mid}/{difficulty}/{test_type}: {e}",
                            flush=True,
                        )
            if group_stopped_for_budget and not any(
                stats["count"] > 0 for stats in group_stats.values()
            ):
                break
            for mid in model_pool:
                pass_total = group_stats[mid]["pass_total"]
                count = group_stats[mid]["count"]
                avg = pass_total / count if count > 0 else 0.0
                avg_tokens = (
                    group_stats[mid]["tokens_total"] / count if count > 0 else 0.0
                )
                model_pass_by_group[group_id][mid] = avg
                model_cost_by_group.setdefault(group_id, {})[mid] = avg_tokens
                print(
                    f"[Phase1] model={mid} group={group_id} avg_pass={avg:.3f} "
                    f"avg_tokens={avg_tokens:.0f}",
                    flush=True,
                )

        # Model selection is Pareto/cost-aware, not pure pass-rate: a model that
        # is only marginally better but far more expensive should not always
        # win, especially on Easy where a cheap model is often good enough.
        # Uses the same alpha-by-difficulty convention as the online router
        # (Easy favors cost, Hard favors quality; see src/compas_router.py).
        _P1_ALPHA_BY_DIFFICULTY = {"Easy": 0.2, "Medium": 0.5, "Hard": 0.8}

        # Equation (1). Combine normalized quality and inverse cost with the group's quality weight.
        def _select_cost_aware_model(
            group_id: str, difficulty: str, scores: dict[str, float]
        ) -> tuple[str, str]:
            """Return (selected_model_id, reason) for one difficulty x type group."""
            if not scores:
                return base_model_id, "no_scores_fallback"
            token_costs = model_cost_by_group.get(group_id, {})
            # $ cost requires real per-model pricing for every candidate model;
            # if any model in the pool lacks pricing, $ comparison would be
            # apples-to-oranges, so fall back to pure pass-rate (old behavior)
            # rather than silently mixing tokens and dollars.
            dollar_costs: dict[str, float] = {}
            for mid in scores:
                info = MODEL_REGISTRY.get(mid)
                in_price = getattr(info, "api_input_price_per_1m", None) if info else None
                out_price = getattr(info, "api_output_price_per_1m", None) if info else None
                if in_price is None or out_price is None:
                    dollar_costs = {}
                    break
                # Approximation: no in/out token split is available from Phase 1
                # probing, so use the blended (input+output)/2 rate. Good enough
                # to compare models; not an exact per-call dollar figure.
                blended_price_per_1m = (float(in_price) + float(out_price)) / 2.0
                dollar_costs[mid] = (
                    token_costs.get(mid, 0.0) / 1_000_000.0
                ) * blended_price_per_1m
            if not dollar_costs:
                best = max(scores, key=lambda m: scores[m])
                return best, "pass_rate_only_missing_pricing"

            alpha = _P1_ALPHA_BY_DIFFICULTY.get(difficulty, 0.5)
            pass_vals = list(scores.values())
            cost_vals = list(dollar_costs.values())
            max_pass, min_pass = max(pass_vals), min(pass_vals)
            max_cost, min_cost = max(cost_vals), min(cost_vals)

            def utility(mid: str) -> float:
                p = scores[mid]
                c = dollar_costs.get(mid, 0.0)
                norm_pass = (p - min_pass) / (max_pass - min_pass + 1e-9)
                # Invert cost so higher is better (cheaper), then normalize.
                norm_inv_cost = (
                    (1.0 / (c + 1e-9) - 1.0 / (max_cost + 1e-9))
                    / (1.0 / (min_cost + 1e-9) - 1.0 / (max_cost + 1e-9) + 1e-9)
                )
                return alpha * norm_pass + (1.0 - alpha) * norm_inv_cost

            best = max(scores, key=utility)
            return best, f"cost_aware_alpha={alpha}"

        for difficulty, test_type in phase1_group_order:
            group_id = f"difficulty_{difficulty}__type_{test_type}"
            scores = model_pass_by_group[group_id]
            best_mid, selection_reason = _select_cost_aware_model(
                group_id, difficulty, scores
            )
            selected_model_by_group[group_id] = best_mid
            print(
                f"[Phase1] selected model for {group_id}: {best_mid} "
                f"(pass={scores.get(best_mid, 0.0):.3f}, reason={selection_reason})",
                flush=True,
            )

        # Backward-compatible difficulty summary in metadata/logs.
        for difficulty in DIFFICULTY_ORDER:
            group_models = [
                selected_model_by_group.get(f"difficulty_{difficulty}__type_{tt}", base_model_id)
                for tt in ("functional", "stdin")
            ]
            selected_model_by_difficulty[difficulty] = (
                group_models[0] if len(set(group_models)) == 1 else "mixed"
            )
        stage1_metadata["model_pass_by_group"] = {g: dict(v) for g, v in model_pass_by_group.items()}
        stage1_metadata["probe_problem_count_by_group"] = {
            f"difficulty_{difficulty}__type_{test_type}": len(
                phase1_probe_by_group.get((difficulty, test_type), [])
            )
            for difficulty, test_type in phase1_group_order
        }
        stage1_metadata["skipped"] = False

    stage1_metadata["stage1_tokens_used"] = max(0, cumulative_tokens[0] - stage1_start_tokens)
    stage1_metadata["selected_model_by_group"] = dict(selected_model_by_group)
    stage1_metadata["selected_model_by_difficulty"] = dict(selected_model_by_difficulty)

    # =========================================================================
    print("\n" + "=" * 80)
    print("Phase 2: Joint Search — Prompt + Sampling (per difficulty × test type)")
    print("=" * 80)
    # =========================================================================

    # Stage 2 implements Observation 1's joint prompt and decoding search and
    # receives the budget remaining after the Stage 1 model probe.
    stage1_tokens_used = stage1_metadata["stage1_tokens_used"]
    initial_fronts, initial_registry, initialization_tokens = {}, {}, 0
    if joint_model_search:
        from src.joint_initialization import initialize_groups

        def evaluate_candidate(problem, config, samples):
            return evaluators[config.model_id](problem, config, samples)

        groups = {f"difficulty_{d}__type_{t}": items for (d, t), items in problems_by_group.items() if items}
        initial_fronts, initial_registry, initialization_tokens = initialize_groups(
            groups, model_pool, seed, evaluate_candidate, output_dir, max_tokens
        )
        cumulative_tokens[0] += initialization_tokens
        selected_model_by_group.update({g: rows[0]["model_id"] for g, rows in initial_fronts.items()})
        stage1_metadata.update(models_evaluated=[], initialization_tokens=initialization_tokens)
    stage2_budget = max(0, max_tokens - stage1_tokens_used - initialization_tokens) if max_tokens > 0 else 0

    # Observation 3: allocate Stage 2 budget across difficulty × test-type groups.
    stage2_groups_by_key: dict[tuple[str, str], list[CodeProblem]] = {}
    for difficulty in DIFFICULTY_ORDER:
        for test_type in ("functional", "stdin"):
            group_problems = [
                problem for problem in problems_by_difficulty.get(difficulty, [])
                if _normalize_test_type(problem) == test_type
            ]
            if group_problems:
                eff_difficulty = difficulty if group_by_difficulty else "Global"
                eff_type = test_type if group_by_type else "all"
                key = (eff_difficulty, eff_type)
                stage2_groups_by_key.setdefault(key, [])
                stage2_groups_by_key[key].extend(group_problems)

    if history_pack_path:
        active_group_ids = {
            _compas_p2_group_id(difficulty, test_type)
            for (difficulty, test_type), group_problems in stage2_groups_by_key.items()
            if group_problems
        }
        history_compatible_group_ids = {
            gid for gid in active_group_ids
            if any(gid.startswith(f"difficulty_{d}__type_") for d in DIFFICULTY_ORDER)
        }
        if history_compatible_group_ids:
            history_pack_by_group, history_pack_source_by_group, history_pack_path = _resolve_history_pack_for_active_groups(
                active_group_ids=history_compatible_group_ids,
                requested_path=history_pack_path,
                default_path=DEFAULT_PHASE2_HISTORY_PACK_PATH,
            )
            print(f"Using static phase-2 history pack: {history_pack_path} (read-only)", flush=True)
            for gid in sorted(history_compatible_group_ids):
                source = history_pack_source_by_group.get(gid, "unknown")
                count = len(history_pack_by_group.get(gid, []))
                print(f"  [Phase2-history] {gid}: {count} records (history_source={source})", flush=True)
            print()
        else:
            print("[Phase2-history] skipped: active grouping has no compatible difficulty/type groups", flush=True)
            history_pack_path = None

    if phase2_inline_history_pack_by_group:
        inline_count = 0
        for gid, rows in phase2_inline_history_pack_by_group.items():
            if not isinstance(rows, list) or not rows:
                continue
            history_pack_by_group.setdefault(gid, [])
            history_pack_by_group[gid] = list(rows) + list(history_pack_by_group.get(gid, []))
            history_pack_source_by_group[gid] = (
                "inline_training_default_rows"
                if gid not in history_pack_source_by_group
                else f"inline_training_default_rows+{history_pack_source_by_group[gid]}"
            )
            inline_count += len(rows)
        if inline_count:
            print(
                f"[Phase2-history] merged inline training default rows: {inline_count}",
                flush=True,
            )

    stage2_group_specs = [
        GroupSpec(
            group_id=_compas_p2_group_id(difficulty, test_type),
            difficulty=_compas_internal_difficulty(difficulty),
            problems=group_problems,
        )
        for (difficulty, test_type), group_problems in stage2_groups_by_key.items()
    ]
    stage2_budget_by_group = allocate_weighted_tokens(
        stage2_budget, stage2_group_specs
    ) if max_tokens > 0 else {g.group_id: 0 for g in stage2_group_specs}

    phase2_problems_by_group: dict[tuple[str, str], list[CodeProblem]] = {
        key: list(group_problems)
        for key, group_problems in stage2_groups_by_key.items()
    }
    rng_cap = random.Random(seed + 999)
    effective_target_epochs = max(1, phase2_target_epochs)
    safe_batch_sizes_by_group: dict[str, tuple[int, int]] = {}
    for (difficulty, test_type), probs_d in list(phase2_problems_by_group.items()):
        budget_d = stage2_budget_by_group.get(f"difficulty_{difficulty}__type_{test_type}", 0)

        # Compute the batch sizes that will actually be used FIRST, then size
        # the pool floor off those -- not off the raw requested mini/gate
        # sizes, which get shrunk to fit budget anyway and are never really
        # used. Using the unshrunk 20+20 as the pool floor forced a 40-problem
        # pool even when the real (shrunk) per-round batch was only 4+4=8,
        # making the mandatory seed+baseline full-pool sweep 5x more
        # expensive than the search could actually afford.
        safe_mini, safe_gate = _phase2_safe_batch_sizes(
            budget_tokens=budget_d,
            avg_tokens_per_eval=phase2_avg_tokens_per_eval,
            mini_batch_size=phase2_mini_batch_size,
            gate_batch_size=phase2_gate_batch_size,
        )
        if phase2_max_batch_total is not None and safe_mini + safe_gate > phase2_max_batch_total:
            scale = phase2_max_batch_total / (safe_mini + safe_gate)
            safe_mini = max(1, int(safe_mini * scale))
            safe_gate = max(1, int(safe_gate * scale))
        max_probs = _phase2_budget_cap_size(
            group_size=len(probs_d),
            budget_tokens=budget_d,
            avg_tokens_per_eval=phase2_avg_tokens_per_eval,
            target_epochs=effective_target_epochs,
            mini_batch_size=safe_mini,
            gate_batch_size=safe_gate,
        )
        # The pool itself (fully swept for the seed-baseline + gate-check)
        # must also respect the same ceiling -- budget_cap alone can still
        # exceed it when a difficulty has generous raw budget, even after
        # safe_mini/safe_gate above were already capped.
        if phase2_max_batch_total is not None:
            max_probs = min(max_probs, phase2_max_batch_total)
        # Reuse Stage 1's exact model-selection probe as the start of Stage
        # 2's pool, instead of an independent resample. The model choice is
        # therefore validated on the same problems it later tunes on, and the
        # Stage 2 baseline candidate can hit Stage 1's already-paid-for cache entries on
        # the overlap instead of re-paying for them.
        stage1_probe = phase1_probe_by_group.get((difficulty, test_type), [])
        if stage1_probe and len(probs_d) > max_probs:
            aligned = list(stage1_probe)[:max_probs]
            if len(aligned) < max_probs:
                remaining_pool = [p for p in probs_d if p not in aligned]
                extra_needed = max_probs - len(aligned)
                if len(remaining_pool) > extra_needed:
                    aligned.extend(rng_cap.sample(remaining_pool, extra_needed))
                else:
                    aligned.extend(remaining_pool)
            phase2_problems_by_group[(difficulty, test_type)] = aligned
            print(
                f"  [budget-cap] difficulty={difficulty} type={test_type}: "
                f"{len(probs_d)} -> {len(aligned)} problems "
                f"(aligned with Phase 1 probe, {len(stage1_probe)} shared)"
            )
        elif len(probs_d) > max_probs:
            phase2_problems_by_group[(difficulty, test_type)] = _cap_phase2_problem_group(
                probs_d,
                max_probs,
                rng_cap,
            )
            print(
                f"  [budget-cap] difficulty={difficulty} type={test_type}: "
                f"{len(probs_d)} -> {max_probs} problems"
            )

        group_key = f"difficulty_{difficulty}__type_{test_type}"
        safe_batch_sizes_by_group[group_key] = (safe_mini, safe_gate)
        if (safe_mini, safe_gate) != (phase2_mini_batch_size, phase2_gate_batch_size):
            print(
                f"  [budget-cap] difficulty={difficulty} type={test_type}: "
                f"mini {phase2_mini_batch_size}->{safe_mini}, "
                f"gate {phase2_gate_batch_size}->{safe_gate} "
                f"(one iteration must fit budget={budget_d:,})"
            )

    all_pareto_fronts_json: dict[str, list] = dict(initial_fronts)
    all_config_registry: dict[str, PipelineConfig] = dict(initial_registry)
    phase2_tokens_total = initialization_tokens
    phase2_meta_by_group: dict[str, dict] = {}
    stage2_group_order = _ordered_p2_group_keys(phase2_problems_by_group)

    for difficulty, test_type in stage2_group_order:
        group_id = _compas_p2_group_id(difficulty, test_type)
        probs = phase2_problems_by_group.get((difficulty, test_type), [])
        internal_difficulty = _compas_internal_difficulty(difficulty)
        internal_test_type = _compas_internal_test_type(test_type)
        reflection_problem_type = (
            problem_type
            if str(problem_type or "").strip().lower() not in {"", "functional", "stdin", "all"}
            else internal_test_type
        )
        model_id_d = selected_model_by_group.get(
            group_id,
            selected_model_by_difficulty.get(internal_difficulty, base_model_id),
        )
        if model_id_d not in MODEL_REGISTRY:
            # Stage 1 selects per functional/stdin sub-group; if Stage 2 uses a
            # coarser grouping (e.g. no-type-grouping ablation), group_id
            # here won't match any Phase 1 key, and the difficulty-level
            # fallback can be the "mixed" placeholder (not a real model)
            # when functional/stdin picked different models. Fall back to
            # the base model rather than crash on an invalid model_id.
            model_id_d = base_model_id
        budget_d = stage2_budget_by_group.get(group_id, 0)
        trace_dir = os.path.join(output_dir, group_id)
        checkpoint_path = os.path.join(trace_dir, "phase2_checkpoints.jsonl")
        has_prior_checkpoint = bool(probs) and os.path.exists(checkpoint_path)
        checkpoint_confirm_only_mode = os.environ.get("COMPAS_CHECKPOINT_CONFIRM_ONLY", "0") == "1"
        force_skip_confirmation_groups = {
            g.strip() for g in os.environ.get("COMPAS_SKIP_CONFIRM_GROUPS", "").split(",") if g.strip()
        }

        def _try_confirm_checkpoint_incumbent(skip_confirmation: bool = False) -> bool:
            """Attempt the checkpoint-reuse path (resume the checkpointed
            best-seen candidate, zero new exploration) for this group.
            Always resolves the group one way or another (candidate or
            Default) -- returns True either way; caller should `continue`
            after calling this."""
            nonlocal phase2_tokens_total
            eval_fn_d = evaluators.get(model_id_d)
            if eval_fn_d is None:
                eval_fn_d = create_evaluator(
                    model_id=model_id_d, few_shot_examples=few_shot_examples,
                    dataset=dataset, experiment_name=experiment_name,
                )
                evaluators[model_id_d] = eval_fn_d
            os.makedirs(trace_dir, exist_ok=True)
            group_seed_confirm = (
                seed
                + DIFFICULTY_ORDER.index(internal_difficulty) * 1009
                + (0 if internal_test_type == "functional" else 503)
            )
            checkpoint_confirmed = confirm_checkpoint_incumbent_only(
                problems=probs,
                difficulty=internal_difficulty,
                evaluate_func=eval_fn_d,
                backend=backend,
                model_id=model_id_d,
                trace_output_dir=trace_dir,
                n_samples=n_samples,
                seed=group_seed_confirm,
                gate_batch_size=phase2_gate_batch_size,
                gate_min_extra_solved=phase2_gate_min_extra_solved,
                difficulty_group=difficulty,
                problem_type=(
                    problem_type
                    if str(problem_type or "").strip().lower() not in {"", "functional", "stdin", "all"}
                    else internal_test_type
                ),
                history_pack_by_group=history_pack_by_group,
                fix_instruction=fix_instruction,
                fix_sampling=fix_sampling,
                skip_confirmation=skip_confirmation,
            )
            if checkpoint_confirmed is not None:
                front, registry, confirmed_cost, tokens_spent = checkpoint_confirmed
                all_pareto_fronts_json[group_id] = front
                all_config_registry.update(registry)
                cumulative_tokens[0] += tokens_spent
                phase2_tokens_total += tokens_spent
                phase2_meta_by_group[group_id] = {
                    "difficulty": difficulty,
                    "test_type": test_type,
                    "model_id": model_id_d,
                    "budget": budget_d,
                    "tokens_used": tokens_spent,
                    "pareto_size": len(front),
                    "skip_reason": "checkpoint_confirmed_no_fresh_search",
                }
                print(
                    f"[checkpoint-reuse] {group_id}: confirmed checkpointed incumbent, "
                    f"deploying it instead of running a fresh search "
                    f"(cost={confirmed_cost:.3f}, tokens_spent={tokens_spent:,.0f})",
                    flush=True,
                )
            else:
                all_pareto_fronts_json[group_id] = initial_fronts.get(group_id, [])
                phase2_meta_by_group[group_id] = {
                    "difficulty": difficulty,
                    "test_type": test_type,
                    "skipped": True,
                    "skip_reason": "checkpoint_rejected_no_fresh_search",
                    "budget": budget_d,
                }
                print(
                    f"[checkpoint-reuse] {group_id}: checkpointed incumbent did not "
                    f"survive confirmation -- deploying Default, not re-running search",
                    flush=True,
                )
            return True

        # Opt-in escape hatch (see flag comment above): skip fresh search
        # entirely for every group that already has checkpoint history.
        # Keeps the real 2x confirmation (not skip_confirmation) -- a
        # group's checkpointed best-seen candidate can look good on its own
        # small mini-batch but genuinely regress vs Default on a broader
        # check (confirmed for real: Medium/functional's own history looks
        # promising at first glance but is actually worse than Default).
        # Skipping that check would silently deploy a regression instead of
        # Default. 5 of 6 groups confirm/reject in seconds; only one group
        # (the one with genuinely unresolved history) costs real time here.
        if has_prior_checkpoint and checkpoint_confirm_only_mode:
            _try_confirm_checkpoint_incumbent(
                skip_confirmation=group_id in force_skip_confirmation_groups
            )
            continue

        if max_tokens > 0 and cumulative_tokens[0] >= max_tokens:
            if has_prior_checkpoint:
                _try_confirm_checkpoint_incumbent(skip_confirmation=True)
                continue
            all_pareto_fronts_json[group_id] = initial_fronts.get(group_id, [])
            phase2_meta_by_group[group_id] = {
                "difficulty": difficulty,
                "test_type": test_type,
                "skipped": True,
                "skip_reason": "global_budget_exhausted",
                "budget": budget_d,
            }
            print(
                f"[budget-guard] global cap reached "
                f"({cumulative_tokens[0]:,}/{max_tokens:,} tokens); skipping group "
                f"{group_id}; default will be deployed for it",
                flush=True,
            )
            continue

        if not probs or budget_d <= 0:
            all_pareto_fronts_json[group_id] = initial_fronts.get(group_id, [])
            phase2_meta_by_group[group_id] = {
                "difficulty": difficulty,
                "test_type": test_type,
                "skipped": True,
                "budget": budget_d,
            }
            continue

        eval_fn_d = evaluators.get(model_id_d)
        if eval_fn_d is None:
            eval_fn_d = create_evaluator(
                model_id=model_id_d, few_shot_examples=few_shot_examples,
                dataset=dataset, experiment_name=experiment_name,
            )
            evaluators[model_id_d] = eval_fn_d

        if backend is None:
            print(
                f"[Phase2] WARNING: no backend provided for phase-2 reflection; "
                f"difficulty={difficulty} type={test_type} will run without reflection.",
                flush=True,
            )

        group_seed = (
            seed
            + DIFFICULTY_ORDER.index(internal_difficulty) * 1009
            + (0 if internal_test_type == "functional" else 503)
        )
        os.makedirs(trace_dir, exist_ok=True)
        safe_mini_d, safe_gate_d = safe_batch_sizes_by_group.get(
            group_id, (phase2_mini_batch_size, phase2_gate_batch_size)
        )
        pareto_d, fronts_json_d, registry_d, tokens_d, split_meta_d = run_compas_phase2_search(
            problems_by_difficulty={internal_difficulty: probs},
            evaluate_func=evaluate_candidate if joint_model_search else eval_fn_d,
            joint_model_search=joint_model_search,
            backend=backend,
            model_id=model_id_d,
            token_budget_by_difficulty={internal_difficulty: budget_d},
            dataset=dataset,
            experiment_name=experiment_name,
            n_samples=n_samples,
            seed=group_seed,
            mini_batch_size=safe_mini_d,
            gate_batch_size=safe_gate_d,
            gate_min_extra_solved=phase2_gate_min_extra_solved,
            reflect_max_failures=phase2_reflect_max_failures,
            reflect_max_successes=phase2_reflect_max_successes,
            reflect_leaderboard_size=phase2_reflect_leaderboard_size,
            round_trace_dump=phase2_round_trace_dump,
            round_trace_mode=phase2_round_trace_mode,
            round_trace_full_on_error=phase2_round_trace_full_on_error,
            trace_output_dir=trace_dir,
            history_pack_by_group=history_pack_by_group,
            problem_type=reflection_problem_type,
            display_difficulty_group=difficulty,
            fix_instruction=fix_instruction,
            fix_sampling=fix_sampling,
        )
        remapped_front = fronts_json_d.get(f"difficulty_{internal_difficulty}", [])
        all_pareto_fronts_json[group_id] = remapped_front or initial_fronts.get(group_id, [])
        all_config_registry.update(registry_d)
        group_tokens = sum(tokens_d.values())
        phase2_tokens_total += group_tokens
        cumulative_tokens[0] += group_tokens
        phase2_meta_by_group[group_id] = {
            "difficulty": difficulty,
            "test_type": test_type,
            "model_id": model_id_d,
            "budget": budget_d,
            "tokens_used": group_tokens,
            "pareto_size": len(pareto_d.get(internal_difficulty, [])),
            "split": split_meta_d.get(internal_difficulty, {}),
            "round_trace_file": (
                os.path.join(trace_dir, f"phase2_joint_rounds_{internal_difficulty.lower()}.jsonl")
                if phase2_round_trace_dump else None
            ),
        }

    phase2_meta_by_difficulty: dict[str, dict] = {}
    for difficulty in DIFFICULTY_ORDER:
        group_entries = [
            meta for gid, meta in phase2_meta_by_group.items()
            if meta.get("difficulty") == difficulty and not meta.get("skipped")
        ]
        if not group_entries:
            phase2_meta_by_difficulty[difficulty] = {"skipped": True, "budget": 0}
            continue
        model_ids = sorted({
            str(meta.get("model_id", base_model_id))
            for meta in group_entries
            if meta.get("model_id")
        })
        phase2_meta_by_difficulty[difficulty] = {
            "model_id": model_ids[0] if len(model_ids) == 1 else "mixed",
            "model_ids": model_ids,
            "budget": sum(int(meta.get("budget", 0)) for meta in group_entries),
            "tokens_used": sum(int(meta.get("tokens_used", 0)) for meta in group_entries),
            "pareto_size": sum(int(meta.get("pareto_size", 0)) for meta in group_entries),
            "groups": {
                gid: meta for gid, meta in phase2_meta_by_group.items()
                if meta.get("difficulty") == difficulty
            },
        }

    # Save outputs
    pareto_file = os.path.join(output_dir, "pareto_fronts.json")
    with open(pareto_file, "w") as fh:
        json.dump(all_pareto_fronts_json, fh, indent=2)

    # Save config registry so online phase can reconstruct PipelineConfig with instruction_prefix
    registry_file = os.path.join(output_dir, "config_registry.json")
    registry_data = {
        cid: {
            "model_id": cfg.model_id,
            "template_id": cfg.template_id,
            "strategy_id": cfg.strategy_id,
            "sampling_id": cfg.sampling_id,
            "instruction_prefix": cfg.instruction_prefix,
        }
        for cid, cfg in all_config_registry.items()
    }
    with open(registry_file, "w") as fh:
        json.dump(registry_data, fh, indent=2)

    # Update global prompt library: hash → instruction_prefix text, persisted across runs.
    # The eval dataset stores only config_id (hash); the library lets future runs resolve the text.
    prompt_library_file = os.path.join(output_dir, "prompt_library.json")
    prompt_library: dict[str, str] = {}
    if os.path.exists(prompt_library_file):
        try:
            with open(prompt_library_file) as _f:
                prompt_library = json.load(_f)
        except Exception:
            prompt_library = {}
    for cfg in all_config_registry.values():
        if cfg.instruction_prefix is not None:
            import hashlib as _hashlib
            h = _hashlib.sha256(cfg.instruction_prefix.encode()).hexdigest()[:8]
            prompt_library[h] = cfg.instruction_prefix
    with open(prompt_library_file, "w") as fh:
        json.dump(prompt_library, fh, indent=2)

    metadata = {
        "compas_version": "v3",
        "n_problems": len(problems),
        "train_problem_ids": problem_ids,
        "model_pool": list(model_pool),
        "base_model_id": base_model_id,
        "problem_type": problem_type,
        "grouping": {
            "group_by_difficulty": bool(group_by_difficulty),
            "group_by_type": bool(group_by_type),
            "active_group_ids": sorted(all_pareto_fronts_json),
        },
        "n_samples": n_samples,
        "seed": seed,
        "max_tokens": max_tokens,
        "initial_tokens": initial_tokens,
        "offline_search_time_s": float(time.time() - offline_search_start),
        "offline_tokens": cumulative_tokens[0],
        "budget_split": {
            "stage1_budget": stage1_budget,
            "stage2_budget": stage2_budget,
            "stage1_share": stage1_budget_share if len(model_pool) > 1 else 0.0,
        },
        "difficulty_weights": DIFFICULTY_WEIGHTS,
        "problem_assignments": {
            problem.problem_id: {
                "difficulty": problem.difficulty or "Medium",
                "test_type": _normalize_test_type(problem),
                "group_id": f"difficulty_{problem.difficulty or 'Medium'}__type_{_normalize_test_type(problem)}",
                "effective_group_id": _compas_p2_group_id(
                    (problem.difficulty or "Medium") if group_by_difficulty else "Global",
                    _normalize_test_type(problem) if group_by_type else "all",
                ),
            }
            for problem in problems
        },
        "phase1": stage1_metadata,
        "phase2": {
            "phase2_update_mode": "joint_single_update",
            "phase2_tokens_total": phase2_tokens_total,
            "phase2_avg_tokens_per_eval": phase2_avg_tokens_per_eval,
            "phase2_target_epochs": phase2_target_epochs,
            "phase2_reflect_max_failures": int(phase2_reflect_max_failures),
            "phase2_reflect_max_successes": int(phase2_reflect_max_successes),
            "phase2_reflect_leaderboard_size": int(phase2_reflect_leaderboard_size),
            "phase2_gate_min_extra_solved": int(phase2_gate_min_extra_solved),
            "phase2_round_trace_dump": bool(phase2_round_trace_dump),
            "phase2_round_trace_mode": str(phase2_round_trace_mode),
            "phase2_round_trace_full_on_error": bool(phase2_round_trace_full_on_error),
            "phase2_history_pack_path": history_pack_path,
            "phase2_history_pack_count_by_group": {
                f"difficulty_{d}__type_{tt}": len(history_pack_by_group.get(f"difficulty_{d}__type_{tt}", []))
                for d in DIFFICULTY_ORDER for tt in ("functional", "stdin")
            },
            "phase2_history_source_by_group": {
                f"difficulty_{d}__type_{tt}": history_pack_source_by_group.get(
                    f"difficulty_{d}__type_{tt}",
                    "none",
                )
                for d in DIFFICULTY_ORDER for tt in ("functional", "stdin")
            },
            "by_difficulty": phase2_meta_by_difficulty,
            "by_group": phase2_meta_by_group,
        },
        "pareto_sizes_by_difficulty": {
            d: sum(
                len(all_pareto_fronts_json.get(f"difficulty_{d}__type_{test_type}", []))
                for test_type in ("functional", "stdin", "all")
            )
            for d in DIFFICULTY_ORDER
        },
        "pareto_sizes_by_group": {
            group_id: len(front or [])
            for group_id, front in all_pareto_fronts_json.items()
        },
    }

    metadata_file = os.path.join(output_dir, "metadata.json")
    with open(metadata_file, "w") as fh:
        json.dump(metadata, fh, indent=2)

    print("\n" + "=" * 80)
    print("COMPAS Offline Search Complete")
    print("=" * 80)
    print(f"Saved Pareto fronts: {pareto_file}")
    print(f"Saved metadata: {metadata_file}")
    print(f"Total tokens used: {cumulative_tokens[0]:,}")
    for d in DIFFICULTY_ORDER:
        model_d = selected_model_by_difficulty.get(d, base_model_id)
        func_model = selected_model_by_group.get(f"difficulty_{d}__type_functional", base_model_id)
        stdin_model = selected_model_by_group.get(f"difficulty_{d}__type_stdin", base_model_id)
        n_front = sum(
            len(all_pareto_fronts_json.get(f"difficulty_{d}__type_{test_type}", []))
            for test_type in ("functional", "stdin")
        )
        print(
            f"  {d}: model={model_d} "
            f"(functional={func_model}, stdin={stdin_model}) pareto_size={n_front}"
        )
    extra_group_ids = [
        gid for gid in sorted(all_pareto_fronts_json)
        if not any(gid.startswith(f"difficulty_{d}__") for d in DIFFICULTY_ORDER)
    ]
    for gid in extra_group_ids:
        meta = phase2_meta_by_group.get(gid, {})
        print(
            f"  {gid}: model={meta.get('model_id', base_model_id)} "
            f"pareto_size={len(all_pareto_fronts_json.get(gid, []))}"
        )

    return all_pareto_fronts_json, metadata


__all__ = [
    "create_evaluator",
    "run_compas_search",
]
