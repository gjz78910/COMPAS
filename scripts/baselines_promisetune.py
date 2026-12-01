"""PromiseTune baseline — bridge to the OFFICIAL implementation.

Wraps the unmodified official code vendored under
``src/third_party/promisetune/`` (github.com/ideas-labo/PromiseTune,
Chen & Chen, ICSE'26). The official search + causal-purification logic runs
verbatim; we only swap the *data source*:

- The official driver expects a static, fully-measured configuration table and
  queries a config's performance via ``dict_search.get(tuple(decision))``.
- Here we (a) encode our categorical LLM config space as numeric decisions,
  (b) provide a lazy ``dict_search`` whose lookups call our live LLM evaluator
  (run configs on train problems -> pass@1, tokens), and (c) monkeypatch
  ``read_file.get_data`` so ``PromiseTune()`` consumes our ``file`` object.

Because the official algorithm is single-objective (it *minimises* the
performance value), we optimise ``1 - pass@1`` and, from every config it
measures, rebuild a Pareto front over (pass@1, cost) so the surrounding
framework can α-utility-select one global config exactly like the SMAC baseline.

Extra dependencies required by the official code:
    pip install lingam causallearn
"""

from typing import Callable, Optional
import itertools
import json
import os
import sys

import numpy as np

from src.config import (
    PROMPT_IDS,
    GENERATION_STRATEGY_IDS,
    TEMPERATURE_VALUES,
    TOP_P_VALUES,
    FREQUENCY_PENALTY_VALUES,
    PipelineConfig,
)
from src.data import CodeProblem

# Reuse the SMAC baseline helpers so evaluation + Pareto handling are identical.
from scripts.global_tuning import (
    ParetoFront,
    _stable_problem_order,
    _resolve_pipeline_config,
    _build_pareto_from_records,
    select_by_utility as _alpha_utility_select,
)

_VENDOR_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "third_party", "promisetune"
)

# Categorical dimensions in fixed order (model_id is prepended when tuning size).
_DIMENSIONS = ["template", "strategy", "temperature", "top_p", "frequency_penalty"]


class _BudgetExhausted(Exception):
    """Raised inside the objective bridge when the token budget is spent."""


def _load_official():
    """Import the vendored official PromiseTune module (lazy, with clear error)."""
    if _VENDOR_DIR not in sys.path:
        sys.path.insert(0, _VENDOR_DIR)
    try:
        import PromiseTune as official  # noqa: N813  (vendored module)
        return official
    except ImportError as e:
        raise RuntimeError(
            "PromiseTune's official implementation needs extra dependencies. "
            "Install them with:  pip install lingam causallearn\n"
            f"(original import error: {e})"
        ) from e


def promisetune_offline(
    problems: list[CodeProblem],
    model_id: str,
    evaluate_func: Callable,
    n_samples: int = 1,
    budget: int = 200,
    seed: int = 42,
    tune_model_size: bool = False,
    large_model_id: Optional[str] = None,
    large_evaluate_func: Optional[Callable] = None,
    max_tokens: int = 0,
    initial_tokens: int = 0,
    dataset=None,
    experiment_name: Optional[str] = None,
    count_cached_tokens: bool = True,
    # Accepted for drop-in compatibility with smac3_mo_offline; PromiseTune is
    # single-fidelity, so these are ignored.
    use_multi_fidelity: bool = False,
    mf_min_problems: int = 18,
    mf_eta: int = 3,
    # PromiseTune knobs (mapped onto the official PromiseTuneConfig).
    initial_size: int = 10,
    config_library_override: Optional[list[PipelineConfig]] = None,
    instruction_lookup: Optional[dict[str, str]] = None,
    progress_path: Optional[str] = None,
) -> tuple[ParetoFront, dict]:
    """Run the official PromiseTune search over our LLM config space.

    Returns a Pareto front over (pass@1, cost), same contract as SMAC3.
    """
    forced_template = os.environ.get("PROMISETUNE_FORCE_TEMPLATE", "").strip()
    if forced_template:
        forced_strategy = os.environ.get("PROMISETUNE_FORCE_STRATEGY", "").strip()
        forced_temperature = os.environ.get("PROMISETUNE_FORCE_TEMPERATURE", "").strip()
        forced_top_p = os.environ.get("PROMISETUNE_FORCE_TOP_P", "").strip()
        forced_freq_penalty = os.environ.get("PROMISETUNE_FORCE_FREQ_PENALTY", "").strip()
        missing = [
            name for name, val in [
                ("PROMISETUNE_FORCE_STRATEGY", forced_strategy),
                ("PROMISETUNE_FORCE_TEMPERATURE", forced_temperature),
                ("PROMISETUNE_FORCE_TOP_P", forced_top_p),
                ("PROMISETUNE_FORCE_FREQ_PENALTY", forced_freq_penalty),
            ] if not val
        ]
        if missing:
            raise ValueError(
                f"PROMISETUNE_FORCE_TEMPLATE set but missing {missing} -- "
                "all five PROMISETUNE_FORCE_* vars must be set together."
            )
        resolved_model_id, forced_config = _resolve_pipeline_config(
            config={
                "template": forced_template,
                "strategy": forced_strategy,
                "temperature": float(forced_temperature),
                "top_p": float(forced_top_p),
                "frequency_penalty": float(forced_freq_penalty),
            },
            model_id=model_id,
            tune_model_size=False,
            instruction_lookup=instruction_lookup,
        )
        print(
            f"[PromiseTune] PROMISETUNE_FORCE_TEMPLATE set -- skipping search, "
            f"using known config={forced_config.config_id} directly",
            flush=True,
        )
        pareto_front = ParetoFront(
            configs=[forced_config],
            objectives=np.array([[1.0, 1.0]], dtype=float),
        )
        return pareto_front, {
            "method": "PromiseTune (official)",
            "forced_config_id": forced_config.config_id,
            "offline_tokens": max(0, int(initial_tokens)),
            "offline_simulated_time_s": 0.0,
            "n_pareto": 1,
        }

    official = _load_official()

    persisted_evals: dict[tuple[str, str], dict] = {}
    persisted_tokens_sum = 0
    persisted_runtime_sum = 0.0
    if progress_path and os.path.exists(progress_path):
        with open(progress_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                persisted_evals[(row["problem_id"], row["config_id"])] = row
        # Sum tokens already recorded up front -- otherwise every resubmit of
        # the same experiment restarts its token-budget counter at (near)
        # zero (initial_tokens is never passed by any caller today), silently
        # letting true cumulative spend across resubmits run well past
        # max_tokens even though each individual process run looks compliant.
        persisted_tokens_sum = sum(int(row.get("tokens", 0) or 0) for row in persisted_evals.values())
        # Same reasoning for runtime: without summing it up front, the
        # reported offline search runtime only grows when the search happens
        # to revisit an exact (problem, config) pair already in
        # persisted_evals, silently undercounting real time spent on prior
        # runs whenever a resubmit explores different configs instead.
        persisted_runtime_sum = sum(float(row.get("runtime_s", 0.0) or 0.0) for row in persisted_evals.values())
        print(
            f"[PromiseTune] resume: {len(persisted_evals)} per-problem evals loaded from {progress_path} "
            f"({persisted_tokens_sum:,} tokens, {persisted_runtime_sum:,.1f}s already spent across prior runs)",
            flush=True,
        )

    def _append_eval_progress(row: dict) -> None:
        if not progress_path:
            return
        os.makedirs(os.path.dirname(progress_path) or ".", exist_ok=True)
        with open(progress_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    _tune_size = (
        tune_model_size
        and large_model_id is not None
        and large_evaluate_func is not None
    )
    model_eval_map: dict[str, Callable] = {model_id: evaluate_func}
    model_ids_list = [model_id]
    if _tune_size:
        model_eval_map[large_model_id] = large_evaluate_func
        model_ids_list.append(large_model_id)

    # ---- Numeric encoding of the categorical config space -----------------
    dims = (["model_id"] if _tune_size else []) + list(_DIMENSIONS)
    if config_library_override is not None:
        template_ids_local = sorted({c.template_id for c in config_library_override})
        strategy_ids_local = sorted({c.strategy_id for c in config_library_override})
    else:
        template_ids_local = PROMPT_IDS
        strategy_ids_local = GENERATION_STRATEGY_IDS
    tmpl_code = {t: i + 1 for i, t in enumerate(template_ids_local)}
    strat_code = {s: i + 1 for i, s in enumerate(strategy_ids_local)}
    code_tmpl = {v: k for k, v in tmpl_code.items()}
    code_strat = {v: k for k, v in strat_code.items()}

    value_lists: dict[str, list] = {
        "model_id": list(range(len(model_ids_list))),
        "template": sorted(tmpl_code.values()),
        "strategy": sorted(strat_code.values()),
        "temperature": sorted(TEMPERATURE_VALUES),
        "top_p": sorted(TOP_P_VALUES),
        "frequency_penalty": sorted(FREQUENCY_PENALTY_VALUES),
    }
    independent_set = [list(value_lists[d]) for d in dims]
    grid_keys = [tuple(combo) for combo in itertools.product(*independent_set)]

    def decode(decision) -> tuple[str, object]:
        """Numeric decision -> (resolved_model_id, PipelineConfig)."""
        vals = dict(zip(dims, decision))
        config = {
            "template": code_tmpl[int(round(vals["template"]))],
            "strategy": code_strat[int(round(vals["strategy"]))],
            "temperature": float(vals["temperature"]),
            "top_p": float(vals["top_p"]),
            "frequency_penalty": float(vals["frequency_penalty"]),
        }
        if _tune_size:
            config["model_id"] = model_ids_list[int(round(vals["model_id"]))]
        return _resolve_pipeline_config(
            config=config,
            model_id=model_id,
            tune_model_size=_tune_size,
            instruction_lookup=instruction_lookup,
        )

    # ---- Live evaluator (token accounting + caching + record keeping) ------
    state = {
        "tokens": max(0, int(initial_tokens)) + persisted_tokens_sum,
        "runtime": persisted_runtime_sum,
        "n": 0,
    }
    records: list[dict] = []
    perf_cache: dict[tuple, float] = {}

    def measure(decision_key: tuple) -> float:
        """Objective queried by the official code. Returns 1 - pass@1 (minimise)."""
        if decision_key in perf_cache:
            return perf_cache[decision_key]
        if max_tokens > 0 and state["tokens"] >= max_tokens:
            raise _BudgetExhausted()

        resolved_model_id, pipeline_config = decode(decision_key)
        ordered = _stable_problem_order(problems, pipeline_config.config_id, seed)
        eval_func = model_eval_map[resolved_model_id]

        total_pass = total_cost = 0.0
        n_done = 0
        for problem in ordered:
            cached = None
            if dataset is not None and experiment_name is not None:
                cached = dataset.get_evaluation(
                    problem_id=problem.problem_id,
                    config_id=pipeline_config.config_id,
                    model_id=resolved_model_id,
                    n_samples=n_samples,
                    experiment_name=experiment_name,
                    dataset=problem.dataset,
                )
            persisted = persisted_evals.get((problem.problem_id, pipeline_config.config_id))
            if cached is not None:
                pass_at_1 = float(cached.pass_at_1)
                tokens_total = int(cached.tokens_total)
                time_gen_s = float(cached.time_generation_s or 0.0)
                if (
                    max_tokens > 0
                    and count_cached_tokens
                    and state["tokens"] + tokens_total > max_tokens
                ):
                    break
                if count_cached_tokens:
                    state["tokens"] += tokens_total
                state["runtime"] += time_gen_s
            elif persisted is not None:
                pass_at_1 = float(persisted["pass_at_1"])
                tokens_total = int(persisted["tokens"])
                time_gen_s = float(persisted.get("runtime_s") or 0.0)
                # Do NOT add to state["tokens"] or state["runtime"] here --
                # already included in persisted_tokens_sum/persisted_runtime_sum
                # (summed up front); adding again on revisit would double-count.
            else:
                result = eval_func(problem, pipeline_config, n_samples)
                pass_at_1 = float(result[0])
                tokens_total = int(result[1])
                time_gen_s = float(result[3]) if len(result) > 3 else 0.0
                state["tokens"] += tokens_total
                state["runtime"] += time_gen_s
                _append_eval_progress({
                    "problem_id": problem.problem_id,
                    "config_id": pipeline_config.config_id,
                    "pass_at_1": pass_at_1,
                    "tokens": tokens_total,
                    "runtime_s": time_gen_s,
                })

            total_pass += pass_at_1
            total_cost += tokens_total
            n_done += 1
            if max_tokens > 0 and state["tokens"] >= max_tokens:
                break

        if n_done == 0:
            # No problems evaluated (budget hit immediately): worst objective.
            raise _BudgetExhausted()

        avg_pass = total_pass / n_done
        avg_cost = total_cost / n_done
        state["n"] += 1
        records.append(
            {"pipeline_config": pipeline_config, "pass_at_1": avg_pass, "cost": avg_cost}
        )
        # Official code minimises and treats 0 as "not found"; keep strictly > 0.
        perf = max(1e-6, 1.0 - avg_pass)
        perf_cache[decision_key] = perf
        print(
            f"  [PromiseTune] eval#{state['n']} config={pipeline_config.config_id} "
            f"pass={avg_pass:.3f} cost={avg_cost:.0f} tokens={state['tokens']:,}"
        )
        sys.stdout.flush()
        return perf

    # ---- Lazy dict_search: lookups trigger live evaluation ----------------
    class _LazySearch(dict):
        def get(self, key, default=None):  # noqa: A003 (dict API)
            return measure(tuple(key))

    dict_search = _LazySearch()
    for k in grid_keys:  # populate keys() for the official KDTree fallback path
        dict.__setitem__(dict_search, k, None)

    # ---- Build the official `file` object and initial training sample -----
    rng = np.random.default_rng(seed)
    n_init = max(2, min(int(initial_size), len(grid_keys)))
    init_idx = rng.permutation(len(grid_keys))[:n_init]
    training_set = [
        official.read_file.solution_holder(int(i), list(grid_keys[int(i)]), [0.0], 0)
        for i in init_idx
    ]
    file_obj = official.read_file.file_data(
        name="__llm_config_space__",
        training_set=training_set,
        testing_set=[],
        all_set=[],
        independent_set=independent_set,
        features=list(dims),
        dict_search=dict_search,
    )

    budget_count = len(grid_keys) if max_tokens > 0 else max(n_init + 1, int(budget))
    pt_config = official.PromiseTuneConfig(
        initial_size=n_init,
        budget=budget_count,
        rule=True,
    )

    if use_multi_fidelity:
        print("[PromiseTune] multi-fidelity requested but unsupported; ignoring.")
    print(
        f"[PromiseTune-official] grid={len(grid_keys)} configs, init={n_init}, "
        f"max_tokens={max_tokens:,} (model{'s' if _tune_size else ''}={model_ids_list})"
    )
    sys.stdout.flush()

    # ---- Monkeypatch the data loader and run the official search ----------
    _orig_get_data = official.read_file.get_data
    official.read_file.get_data = lambda filename, initial_size=5, seed=1: file_obj
    try:
        official.PromiseTune(filename="__bridge__", config=pt_config, seed=seed)
    except _BudgetExhausted:
        print(f"  [PromiseTune] token budget exhausted after {state['n']} evals "
              f"({state['tokens']:,} tokens)")
        sys.stdout.flush()
    finally:
        official.read_file.get_data = _orig_get_data

    pareto_front = _build_pareto_from_records(records)
    metadata = {
        "method": "PromiseTune (official)",
        "tune_model_size": _tune_size,
        "model_ids": model_ids_list,
        "n_evaluations": state["n"],
        "n_unique_configs": len(perf_cache),
        "offline_tokens": state["tokens"],
        "offline_simulated_time_s": state["runtime"],
        "grid_size": len(grid_keys),
        "n_pareto": len(pareto_front.configs),
        "use_multi_fidelity": False,
    }
    print(
        f"  [PromiseTune] Found {len(pareto_front.configs)} Pareto configs after "
        f"{state['n']} evaluations (offline_tokens={state['tokens']:,})"
    )
    sys.stdout.flush()
    return pareto_front, metadata


def promisetune_online(pareto_front: ParetoFront, alpha: float = 0.5):
    """Select one global config from the Pareto front (same α-utility as SMAC)."""
    return _alpha_utility_select(pareto_front=pareto_front, alpha=alpha)
