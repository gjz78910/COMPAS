"""RouteLLM baseline (adapted): Model-only routing (strong vs weak), no config tuning.

Adapted from RouteLLM (Ong et al., "RouteLLM: Learning to Route LLMs with
Preference Data", ICLR 2025; arXiv:2406.18665). The official routers are trained
on chat *preference* data to route between two fixed models by general answer
quality, which does not transfer to per-problem code pass@1 routing between our
model pair. We therefore keep RouteLLM's core idea — route each query to the
strong or weak model — but learn the router in-domain: evaluate both models on
train problems with a default config and build a k-NN index over problem
embeddings labelled by which model wins. Reviewers should read this as a
faithful adaptation of the routing concept, not the official preference-router.

Key design (as a baseline for COMPAS):
  - Offline: Evaluate SMALL and LARGE models on training problems using a default config.
    Label each problem with the better model. Build k-NN routing index.
  - Online: Route each test problem to SMALL or LARGE via k-NN. Use default config.
  - Routes MODELS only — does not tune templates, strategies, or sampling params.

This tests: "Is full-config routing (COMPAS) better than model-only routing (RouteLLM)?"

Budget usage:
  - RouteLLM spends 2 × |train_problems| LLM calls (one SMALL + one LARGE per problem).
  - This is typically much less than the total offline budget, but that's the design
    limitation of model-only routing — it can't use extra budget productively.
"""

from typing import Callable, Optional
import json
import numpy as np
import os
import sys

from src.config import PipelineConfig
from src.data import CodeProblem

# Default config used by RouteLLM (no config tuning)
DEFAULT_TEMPLATE = "zero_shot"
DEFAULT_STRATEGY = "single_pass"
DEFAULT_SAMPLING = "low_temperature_decoding"


def routellm_offline(
    problems: list[CodeProblem],
    small_model_id: str,
    large_model_id: str,
    embedding_func: Callable,
    evaluate_func: Optional[Callable] = None,
    large_evaluate_func: Optional[Callable] = None,
    dataset=None,
    experiment_name: Optional[str] = None,
    count_cached_tokens: bool = True,
    n_samples: int = 1,
    k: int = 5,
    margin: float = 0.05,
    seed: int = 42,
    template_id: str = DEFAULT_TEMPLATE,
    strategy_id: str = DEFAULT_STRATEGY,
    sampling_id: str = DEFAULT_SAMPLING,
    progress_path: Optional[str] = None,
    max_tokens: int = 0,
) -> tuple[dict, dict]:
    """RouteLLM offline: evaluate both models on training data, build routing index."""
    print(f"[RouteLLM] Building model routing index on {len(problems)} problems...")
    sys.stdout.flush()

    resumed_small: dict[str, dict] = {}
    resumed_large: dict[str, dict] = {}
    if progress_path and os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("phase") == "small":
                    resumed_small[row["problem_id"]] = row
                elif row.get("phase") == "large":
                    resumed_large[row["problem_id"]] = row
        print(
            f"[RouteLLM] resume: {len(resumed_small)} SMALL + {len(resumed_large)} LARGE "
            f"completed rows from {progress_path}"
        )
        sys.stdout.flush()

    def _append_progress(row: dict) -> None:
        if not progress_path:
            return
        os.makedirs(os.path.dirname(progress_path) or ".", exist_ok=True)
        with open(progress_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    # Build embeddings
    embeddings = []
    problem_ids = []
    for problem in problems:
        emb = embedding_func(problem)
        embeddings.append(emb)
        problem_ids.append(problem.problem_id)
    embeddings = np.array(embeddings)

    # Default configs for SMALL and LARGE
    small_config = PipelineConfig(
        model_id=small_model_id,
        template_id=template_id,
        strategy_id=strategy_id,
        sampling_id=sampling_id,
    )
    large_config = PipelineConfig(
        model_id=large_model_id,
        template_id=template_id,
        strategy_id=strategy_id,
        sampling_id=sampling_id,
    )

    # Evaluate both models in two phases to avoid loading both models at once.
    model_labels = {}  # problem_id -> selected model_id
    small_pass_by_problem: dict[str, float] = {}
    large_pass_by_problem: dict[str, float] = {}
    n_eval_calls = 0
    cumulative_tokens = 0
    cumulative_runtime_s = 0.0
    small_tokens_used = 0
    large_tokens_used = 0
    small_budget = max_tokens // 2 if max_tokens > 0 else 0
    large_budget = (max_tokens - small_budget) if max_tokens > 0 else 0

    print("  Phase 1/2: SMALL model")
    sys.stdout.flush()
    for i, problem in enumerate(problems):
        if small_budget > 0 and small_tokens_used >= small_budget:
            print(
                f"  [SMALL] budget exhausted ({small_tokens_used:,}/{small_budget:,}) -- "
                f"stopping at {i}/{len(problems)}, remaining problems default to SMALL",
                flush=True,
            )
            break
        if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
            print(f"  [SMALL] {i+1}/{len(problems)} {problem.problem_id}")
            sys.stdout.flush()

        small_pass = None

        resumed_row = resumed_small.get(problem.problem_id)
        if resumed_row is not None:
            small_pass = resumed_row["pass_at_1"]
            resumed_tokens = int(resumed_row.get("tokens") or 0)
            cumulative_tokens += resumed_tokens
            small_tokens_used += resumed_tokens
            cumulative_runtime_s += float(resumed_row.get("runtime_s") or 0.0)

        # Try dataset lookup first for SMALL
        if small_pass is None and dataset is not None:
            small_record = dataset.get_evaluation(
                problem_id=problem.problem_id,
                config_id=small_config.config_id,
                model_id=small_model_id,
                n_samples=n_samples,
                experiment_name=experiment_name,
                dataset=problem.dataset,
            )
            if small_record:
                small_pass = small_record.pass_at_1
                cumulative_runtime_s += float(small_record.time_generation_s or 0.0)
                if count_cached_tokens:
                    cumulative_tokens += int(small_record.tokens_total)
                    small_tokens_used += int(small_record.tokens_total)

        # Evaluate SMALL if not in dataset
        if small_pass is None and evaluate_func is not None:
            if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
                print(f"    Evaluating SMALL model on {problem.problem_id}...")
                sys.stdout.flush()
            result = evaluate_func(problem, small_config, n_samples)
            small_pass = result[0]
            cumulative_tokens += result[1]
            small_tokens_used += result[1]
            cumulative_runtime_s += float(result[3]) if len(result) > 3 else 0.0
            n_eval_calls += 1
            _append_progress({
                "problem_id": problem.problem_id,
                "phase": "small",
                "pass_at_1": small_pass,
                "tokens": result[1],
                "runtime_s": float(result[3]) if len(result) > 3 else 0.0,
            })
            if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
                print(f"    SMALL model: pass@1={small_pass:.3f}, tokens={result[1]:,}")
                sys.stdout.flush()

        if small_pass is None:
            small_pass = 0.0

        small_pass_by_problem[problem.problem_id] = small_pass

    print("  Phase 2/2: LARGE model")
    sys.stdout.flush()
    for i, problem in enumerate(problems):
        if large_budget > 0 and large_tokens_used >= large_budget:
            print(
                f"  [LARGE] budget exhausted ({large_tokens_used:,}/{large_budget:,}) -- "
                f"stopping at {i}/{len(problems)}, remaining problems default to SMALL",
                flush=True,
            )
            break
        if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
            print(f"  [LARGE] {i+1}/{len(problems)} {problem.problem_id}")
            sys.stdout.flush()

        large_pass = None

        resumed_row = resumed_large.get(problem.problem_id)
        if resumed_row is not None:
            large_pass = resumed_row["pass_at_1"]
            resumed_tokens = int(resumed_row.get("tokens") or 0)
            cumulative_tokens += resumed_tokens
            large_tokens_used += resumed_tokens
            cumulative_runtime_s += float(resumed_row.get("runtime_s") or 0.0)

        # Try dataset lookup first for LARGE
        if large_pass is None and dataset is not None:
            large_record = dataset.get_evaluation(
                problem_id=problem.problem_id,
                config_id=large_config.config_id,
                model_id=large_model_id,
                n_samples=n_samples,
                experiment_name=experiment_name,
                dataset=problem.dataset,
            )
            if large_record:
                large_pass = large_record.pass_at_1
                cumulative_runtime_s += float(large_record.time_generation_s or 0.0)
                if count_cached_tokens:
                    cumulative_tokens += int(large_record.tokens_total)
                    large_tokens_used += int(large_record.tokens_total)

        # Evaluate LARGE if not in dataset
        if large_pass is None:
            large_eval = large_evaluate_func if large_evaluate_func is not None else evaluate_func
            if large_eval is not None:
                if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
                    print(f"    Evaluating LARGE model on {problem.problem_id}...")
                    sys.stdout.flush()
                result = large_eval(problem, large_config, n_samples)
                large_pass = result[0]
                cumulative_tokens += result[1]
                large_tokens_used += result[1]
                cumulative_runtime_s += float(result[3]) if len(result) > 3 else 0.0
                n_eval_calls += 1
                _append_progress({
                    "problem_id": problem.problem_id,
                    "phase": "large",
                    "pass_at_1": large_pass,
                    "tokens": result[1],
                    "runtime_s": float(result[3]) if len(result) > 3 else 0.0,
                })
                if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
                    print(f"    LARGE model: pass@1={large_pass:.3f}, tokens={result[1]:,}")
                    sys.stdout.flush()

        if large_pass is None:
            large_pass = 0.0

        large_pass_by_problem[problem.problem_id] = large_pass

    # Build routing labels after both phases
    for i, problem in enumerate(problems):
        small_pass = small_pass_by_problem.get(problem.problem_id, 0.0)
        large_pass = large_pass_by_problem.get(problem.problem_id, 0.0)
        model_labels[problem.problem_id] = (
            large_model_id if large_pass > small_pass + margin else small_model_id
        )
        if i == 0 or (i + 1) % 10 == 0 or i == len(problems) - 1:
            selected_model = "LARGE" if model_labels[problem.problem_id] == large_model_id else "SMALL"
            print(
                f"  Labeled {i+1}/{len(problems)}: {problem.problem_id} -> {selected_model} "
                f"(small={small_pass:.3f}, large={large_pass:.3f}, tokens={cumulative_tokens:,})"
            )
            sys.stdout.flush()

    routing_data = {
        "embeddings": embeddings,
        "problem_ids": problem_ids,
        "model_labels": model_labels,
        "small_model_id": small_model_id,
        "large_model_id": large_model_id,
        "small_config": small_config,
        "large_config": large_config,
        "k": k,
    }

    n_large = sum(1 for m in model_labels.values() if m == large_model_id)
    n_small = sum(1 for m in model_labels.values() if m == small_model_id)

    metadata = {
        "method": "RouteLLM",
        "n_problems": len(problems),
        "n_eval_calls": n_eval_calls,
        "offline_tokens": cumulative_tokens,
        "offline_simulated_time_s": cumulative_runtime_s,
        "n_large": n_large,
        "n_small": n_small,
        "k": k,
        "margin": margin,
        "max_tokens": max_tokens,
        "small_budget": small_budget,
        "large_budget": large_budget,
        "small_tokens_used": small_tokens_used,
        "large_tokens_used": large_tokens_used,
    }

    print(
        f"  Routing index built: {n_large} LARGE, {n_small} SMALL "
        f"({n_eval_calls} new evals, offline_tokens={cumulative_tokens:,}"
        + (f"/{max_tokens:,}" if max_tokens > 0 else "")
        + f", sim_time={cumulative_runtime_s:.1f}s)"
    )
    sys.stdout.flush()

    return routing_data, metadata


def routellm_online(
    test_problem: CodeProblem,
    routing_data: dict,
    embedding_func: Callable,
) -> tuple[str, PipelineConfig]:
    """RouteLLM online: route test problem to SMALL or LARGE via k-NN.

    Returns model ID AND the default config for that model.

    Args:
        test_problem: Test problem to route
        routing_data: Routing data from routellm_offline
        embedding_func: Function(problem) -> embedding vector

    Returns:
        Tuple of (selected_model_id, selected_config)
    """
    from sklearn.metrics.pairwise import cosine_similarity

    test_emb = embedding_func(test_problem)
    test_emb = np.array(test_emb).reshape(1, -1)

    train_embeddings = routing_data["embeddings"]
    model_labels = routing_data["model_labels"]
    problem_ids = routing_data["problem_ids"]
    k = routing_data["k"]
    small_model_id = routing_data["small_model_id"]
    large_model_id = routing_data["large_model_id"]

    # k-NN with distance-weighted voting
    similarities = cosine_similarity(test_emb, train_embeddings)[0]
    top_k_indices = np.argsort(similarities)[-k:][::-1]

    votes = {small_model_id: 0.0, large_model_id: 0.0}
    for idx in top_k_indices:
        pid = problem_ids[idx]
        model_id = model_labels[pid]
        votes[model_id] += similarities[idx]

    selected_model = max(votes.items(), key=lambda x: x[1])[0]

    # Return the default config for the selected model
    if selected_model == large_model_id:
        selected_config = routing_data["large_config"]
    else:
        selected_config = routing_data["small_config"]

    return selected_model, selected_config
