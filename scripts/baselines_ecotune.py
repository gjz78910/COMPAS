"""EcoTune baseline: token-aware multi-fidelity global tuner.

Faithful reimplementation of EcoTune (Xu, Chen & Wen, "EcoTune: Token-Efficient
Multi-Fidelity Hyperparameter Optimization for Large Language Model Inference",
EMNLP 2025). The authors did not release code, so this follows the paper's
described method: a Gaussian-Process surrogate with Expected-Improvement
acquisition over the LLM decoding-config space, using a multi-fidelity ladder
where fidelity = number of train problems evaluated per config (Hyperband-style
levels), with token-aware promotion so cheap low-fidelity screening precedes
expensive high-fidelity confirmation. Outputs one global config for all test
problems.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

from scripts.global_tuning import _build_problem_budget_levels, _stable_problem_order
from src.config import (
    FREQUENCY_PENALTY_VALUES,
    TEMPERATURE_VALUES,
    TOP_P_VALUES,
    PipelineConfig,
    GENERATION_STRATEGY_IDS,
    PROMPT_IDS,
    build_config_library,
)
from src.data import CodeProblem


@dataclass
class EcoTuneRecord:
    config: PipelineConfig
    fidelity: int
    pass_at_1: float
    avg_cost: float
    n_done: int
    total_cost: float


def _std_norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _std_norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _expected_improvement(mu: float, sigma: float, best: float) -> float:
    if sigma <= 1e-12:
        return max(mu - best, 0.0)
    z = (mu - best) / sigma
    return max((mu - best) * _std_norm_cdf(z) + sigma * _std_norm_pdf(z), 0.0)


def _encode_config(
    config: PipelineConfig,
    model_ids: list[str],
    fidelity: int,
    fidelity_max: int,
    template_ids: Optional[list[str]] = None,
    strategy_ids: Optional[list[str]] = None,
) -> np.ndarray:
    params = config.sampling_params
    template_ids = template_ids if template_ids is not None else PROMPT_IDS
    strategy_ids = strategy_ids if strategy_ids is not None else GENERATION_STRATEGY_IDS
    return np.array(
        [
            float(model_ids.index(config.model_id)),
            float(template_ids.index(config.template_id)),
            float(strategy_ids.index(config.strategy_id)),
            float(TEMPERATURE_VALUES.index(params.temperature)),
            float(TOP_P_VALUES.index(params.top_p)),
            float(FREQUENCY_PENALTY_VALUES.index(params.frequency_penalty)),
            float(fidelity) / float(max(1, fidelity_max)),
        ],
        dtype=float,
    )


def ecotune_offline(
    problems: list[CodeProblem],
    model_id: str,
    evaluate_func: Callable,
    n_samples: int = 1,
    seed: int = 42,
    tune_model_size: bool = False,
    large_model_id: Optional[str] = None,
    large_evaluate_func: Optional[Callable] = None,
    max_tokens: int = 0,
    initial_tokens: int = 0,
    dataset=None,
    experiment_name: Optional[str] = None,
    count_cached_tokens: bool = True,
    min_problems: int = 18,
    eta: int = 3,
    threshold: float = 0.9,
    candidates_per_iter: int = 256,
    evaluate_func_map: Optional[dict[str, Callable]] = None,
    config_library_override: Optional[list[PipelineConfig]] = None,
    progress_path: Optional[str] = None,
) -> tuple[PipelineConfig, dict]:
    """Run EcoTune-style token-aware multi-fidelity search and return one global config."""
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
        # Sum tokens already recorded in the progress file up front, not just
        # when the search happens to revisit one of these exact (problem,
        # config) pairs -- otherwise every resubmit of the same experiment
        # restarts its token-budget counter at (near) zero, silently letting
        # the true cumulative spend across resubmits run well past max_tokens
        # even though each individual process run looks compliant on its own.
        persisted_tokens_sum = sum(int(row.get("tokens", 0) or 0) for row in persisted_evals.values())
        # Same reasoning as tokens above: sum runtime already recorded in the
        # progress file up front. Without this, cumulative_runtime_s only grows
        # when the search happens to revisit an exact (problem, config) pair
        # already in persisted_evals -- a resubmitted search that moves on to
        # exploring new configs instead would silently undercount real time
        # already spent across prior runs, even though the token accounting
        # (fixed above) is correct.
        persisted_runtime_sum = sum(float(row.get("runtime_s", 0.0) or 0.0) for row in persisted_evals.values())
        print(
            f"[EcoTune] resume: {len(persisted_evals)} per-problem evals loaded from {progress_path} "
            f"({persisted_tokens_sum:,} tokens, {persisted_runtime_sum:,.1f}s already spent across prior runs)",
            flush=True,
        )

    def _append_eval_progress(row: dict) -> None:
        if not progress_path:
            return
        os.makedirs(os.path.dirname(progress_path) or ".", exist_ok=True)
        with open(progress_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    rng = np.random.default_rng(seed)
    max_problems = len(problems)
    levels = _build_problem_budget_levels(max_problems=max_problems, min_problems=min_problems, eta=eta)
    full_fidelity = int(levels[-1])

    use_two_model = bool(
        tune_model_size
        and large_model_id is not None
        and large_evaluate_func is not None
        and large_model_id != model_id
    )
    model_ids = [model_id, large_model_id] if use_two_model else [model_id]
    eval_map = evaluate_func_map or {model_id: evaluate_func}
    if use_two_model:
        eval_map[large_model_id] = large_evaluate_func

    if config_library_override is not None:
        config_library = config_library_override
    else:
        config_library = build_config_library(
            model_ids=model_ids,
            template_ids=PROMPT_IDS,
            strategy_ids=GENERATION_STRATEGY_IDS,
            use_full_sampling_grid=True,
        )
    template_ids_local = sorted({c.template_id for c in config_library})
    strategy_ids_local = sorted({c.strategy_id for c in config_library})
    config_by_id = {c.config_id: c for c in config_library}
    freq_values = sorted({float(c.sampling_params.frequency_penalty) for c in config_library})

    forced_config_id = os.environ.get("ECOTUNE_FORCE_CONFIG_ID", "").strip()
    if forced_config_id:
        if forced_config_id not in config_by_id:
            raise ValueError(
                f"ECOTUNE_FORCE_CONFIG_ID={forced_config_id!r} not found in this run's "
                f"config_library ({len(config_by_id)} configs) -- refusing to guess."
            )
        print(
            f"[EcoTune] ECOTUNE_FORCE_CONFIG_ID set -- skipping search, "
            f"using known config={forced_config_id} directly",
            flush=True,
        )
        return config_by_id[forced_config_id], {
            "offline_tokens": persisted_tokens_sum,
            "offline_simulated_time_s": persisted_runtime_sum,
            "forced_config_id": forced_config_id,
            "n_promotions": 0,
        }

    cumulative_tokens = max(0, int(initial_tokens)) + persisted_tokens_sum
    cumulative_runtime_s = persisted_runtime_sum
    records: dict[tuple[str, int], EcoTuneRecord] = {}
    by_config: dict[str, list[EcoTuneRecord]] = {}
    max_fidelity_done: dict[str, int] = {}
    n_promotions = 0

    gp: Optional[GaussianProcessRegressor] = None
    gp_x: list[np.ndarray] = []
    gp_y: list[float] = []

    global_cost_per_problem = 2000.0
    if max_problems > 0:
        global_cost_per_problem = 1500.0

    def _remaining_ratio() -> float:
        if max_tokens <= 0:
            return 1.0
        return max(0.0, min(1.0, (max_tokens - cumulative_tokens) / max_tokens))

    def _estimate_tokens(config_id: str, fidelity: int) -> float:
        history = by_config.get(config_id, [])
        if len(history) >= 2:
            xs = np.array([float(r.fidelity) for r in history], dtype=float)
            ys = np.array([float(r.total_cost) for r in history], dtype=float)
            a, b = np.polyfit(xs, ys, deg=1)
            pred = a * float(fidelity) + b
            return float(max(1.0, pred))
        return float(max(1.0, global_cost_per_problem * float(fidelity)))

    def _next_level(config_id: str) -> Optional[int]:
        prev = max_fidelity_done.get(config_id, 0)
        rem_ratio = _remaining_ratio()
        eta_t = 1.0 + (max(2, int(eta)) - 1.0) * rem_ratio
        if prev <= 0:
            start = levels[0]
        else:
            start = min(full_fidelity, int(math.ceil(prev * eta_t)))
        for lev in levels:
            if lev >= start and (config_id, int(lev)) not in records:
                return int(lev)
        for lev in levels:
            if (config_id, int(lev)) not in records:
                return int(lev)
        return None

    def _next_strict_level(config_id: str) -> Optional[int]:
        """Next fidelity strictly above the max evaluated one for this config."""
        prev = max_fidelity_done.get(config_id, 0)
        for lev in levels:
            if lev > prev and (config_id, int(lev)) not in records:
                return int(lev)
        return None

    def _predict(config: PipelineConfig, fidelity: int) -> tuple[float, float]:
        if gp is None:
            hist = by_config.get(config.config_id, [])
            if hist:
                vals = np.array([r.pass_at_1 for r in hist], dtype=float)
                return float(vals.mean()), float(vals.std() + 1e-3)
            return 0.0, 0.2
        x = _encode_config(
            config,
            model_ids=model_ids,
            fidelity=fidelity,
            fidelity_max=full_fidelity,
            template_ids=template_ids_local,
            strategy_ids=strategy_ids_local,
        ).reshape(1, -1)
        mu, sigma = gp.predict(x, return_std=True)
        return float(mu[0]), float(max(1e-6, sigma[0]))

    def _rebuild_gp() -> None:
        nonlocal gp
        if len(gp_y) < 4:
            gp = None
            return
        X = np.stack(gp_x, axis=0)
        y = np.array(gp_y, dtype=float)
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=np.ones(X.shape[1])) + WhiteKernel(noise_level=1e-3)
        gp = GaussianProcessRegressor(
            kernel=kernel,
            random_state=seed,
            normalize_y=True,
            n_restarts_optimizer=0,
        )
        gp.fit(X, y)

    def _evaluate_config(config: PipelineConfig, fidelity: int) -> Optional[EcoTuneRecord]:
        nonlocal cumulative_tokens
        nonlocal cumulative_runtime_s
        nonlocal global_cost_per_problem

        if (config.config_id, fidelity) in records:
            return records[(config.config_id, fidelity)]
        if max_tokens > 0 and cumulative_tokens >= max_tokens:
            return None

        ordered = _stable_problem_order(problems, config.config_id, seed)
        eval_problems = ordered[:fidelity]

        total_pass = 0.0
        total_cost = 0.0
        n_done = 0
        for problem in eval_problems:
            if max_tokens > 0 and cumulative_tokens >= max_tokens:
                break

            cached = None
            if dataset is not None and experiment_name is not None:
                cached = dataset.get_evaluation(
                    problem_id=problem.problem_id,
                    config_id=config.config_id,
                    model_id=config.model_id,
                    n_samples=n_samples,
                    experiment_name=experiment_name,
                    dataset=problem.dataset,
                )

            persisted = persisted_evals.get((problem.problem_id, config.config_id))

            if cached is not None:
                projected = cumulative_tokens + int(cached.tokens_total)
                if max_tokens > 0 and count_cached_tokens and projected > max_tokens and n_done > 0:
                    break
                pass_at_1 = float(cached.pass_at_1)
                cost = float(cached.tokens_total)
                cumulative_runtime_s += float(cached.time_generation_s or 0.0)
                if count_cached_tokens:
                    cumulative_tokens += int(cached.tokens_total)
            elif persisted is not None:
                pass_at_1 = float(persisted["pass_at_1"])
                cost = float(persisted["tokens"])
                # Do NOT add to cumulative_tokens or cumulative_runtime_s here --
                # this pair's cost and runtime are already included in
                # persisted_tokens_sum/persisted_runtime_sum (summed up front
                # from the whole progress file), so adding them again on revisit
                # would double-count them.
            else:
                eval_fn = eval_map.get(config.model_id, evaluate_func)
                result = eval_fn(problem, config, n_samples)
                pass_at_1 = float(result[0])
                cost = float(result[1])
                cumulative_tokens += int(cost)
                cumulative_runtime_s += float(result[3]) if len(result) > 3 else 0.0
                _append_eval_progress({
                    "problem_id": problem.problem_id,
                    "config_id": config.config_id,
                    "pass_at_1": pass_at_1,
                    "tokens": cost,
                    "runtime_s": float(result[3]) if len(result) > 3 else 0.0,
                })

            total_pass += pass_at_1
            total_cost += cost
            n_done += 1

        if n_done <= 0:
            return None

        avg_pass = float(total_pass / n_done)
        avg_cost = float(total_cost / n_done)
        rec = EcoTuneRecord(
            config=config,
            fidelity=int(fidelity),
            pass_at_1=avg_pass,
            avg_cost=avg_cost,
            n_done=n_done,
            total_cost=float(total_cost),
        )
        records[(config.config_id, int(fidelity))] = rec
        by_config.setdefault(config.config_id, []).append(rec)
        max_fidelity_done[config.config_id] = max(max_fidelity_done.get(config.config_id, 0), int(fidelity))
        global_cost_per_problem = float(
            np.mean([r.avg_cost for r in records.values()]) if records else global_cost_per_problem
        )
        gp_x.append(
            _encode_config(
                config=config,
                model_ids=model_ids,
                fidelity=int(fidelity),
                fidelity_max=full_fidelity,
                template_ids=template_ids_local,
                strategy_ids=strategy_ids_local,
            )
        )
        gp_y.append(avg_pass)
        return rec

    def _best_empirical_record(config_id: str) -> Optional[EcoTuneRecord]:
        hist = by_config.get(config_id, [])
        if not hist:
            return None
        # Prefer higher-fidelity evidence; within that choose stronger/cheaper config behavior.
        return max(hist, key=lambda r: (r.fidelity, r.pass_at_1, -r.avg_cost))

    def _pick_promotion_choice() -> Optional[tuple[PipelineConfig, int]]:
        """Promote promising configs to higher fidelity to reduce low-fidelity bias."""
        candidates: list[tuple[float, int, float, str, int]] = []
        for cfg_id in by_config:
            nxt = _next_strict_level(cfg_id)
            if nxt is None:
                continue
            rec = _best_empirical_record(cfg_id)
            if rec is None:
                continue
            # Prioritize configs with empirical wins; otherwise pick cheapest likely-safe configs.
            score = rec.pass_at_1 - 0.00001 * rec.avg_cost
            candidates.append((score, rec.fidelity, -rec.avg_cost, cfg_id, nxt))

        if not candidates:
            return None
        candidates.sort(reverse=True)
        _, _, _, cfg_id, nxt = candidates[0]
        return config_by_id[cfg_id], int(nxt)

    print(
        "[EcoTune] start "
        f"configs={len(config_library)} levels={levels} freq_penalties={freq_values} "
        f"budget={max_tokens:,}" if max_tokens > 0 else
        f"[EcoTune] start configs={len(config_library)} levels={levels} "
        f"freq_penalties={freq_values} budget=unlimited",
        flush=True,
    )
    if 0.0 not in freq_values:
        print(
            "[EcoTune][WARN] frequency_penalty=0.0 is not in search space. "
            "This often causes severe compile-failure regressions for qwen2.5-coder-7b.",
            flush=True,
        )

    max_iterations = max(500, len(config_library))
    n_iters = 0
    n_new_evals = 0

    while n_iters < max_iterations:
        if max_tokens > 0 and cumulative_tokens >= max_tokens:
            break

        n_iters += 1
        _rebuild_gp()
        best_observed = max((r.pass_at_1 for r in records.values()), default=0.0)

        # Periodically force promotion to higher fidelities so final choice is not
        # dominated by noisy low-fidelity estimates.
        best_choice = None
        choice_mode = "bo"
        if n_new_evals > 0 and (n_new_evals % 8 == 0):
            best_choice = _pick_promotion_choice()
            if best_choice is not None:
                choice_mode = "promote"

        k = min(max(1, int(candidates_per_iter)), len(config_library))
        cand_idx = rng.choice(len(config_library), size=k, replace=False)
        candidate_configs = [config_library[int(i)] for i in cand_idx]

        if best_choice is None:
            best_score = -1.0
            for cfg in candidate_configs:
                nxt = _next_level(cfg.config_id)
                if nxt is None:
                    continue

                mu_nxt, sigma_nxt = _predict(cfg, nxt)
                mu_full, _ = _predict(cfg, full_fidelity)
                r_eval = full_fidelity if (best_observed > 0 and mu_full >= threshold * best_observed) else nxt
                if (cfg.config_id, r_eval) in records:
                    continue

                exp_tokens = _estimate_tokens(cfg.config_id, r_eval)
                ei = _expected_improvement(mu_nxt, sigma_nxt, best_observed)
                score = ei / max(1.0, exp_tokens)
                if score > best_score:
                    best_score = score
                    best_choice = (cfg, int(r_eval))

        if best_choice is None:
            break

        cfg, fidelity = best_choice
        rec = _evaluate_config(cfg, fidelity)
        if rec is None:
            if max_tokens > 0 and cumulative_tokens >= max_tokens:
                break
            continue

        if choice_mode == "promote":
            n_promotions += 1
        n_new_evals += 1
        if n_new_evals == 1 or n_new_evals % 10 == 0:
            print(
                f"  [EcoTune] eval#{n_new_evals} cfg={cfg.config_id} "
                f"r={fidelity} pass={rec.pass_at_1:.3f} avg_cost={rec.avg_cost:.0f} "
                f"tokens={cumulative_tokens:,}/{max_tokens:,}" if max_tokens > 0 else
                f"  [EcoTune] eval#{n_new_evals} cfg={cfg.config_id} r={fidelity} "
                f"pass={rec.pass_at_1:.3f} avg_cost={rec.avg_cost:.0f} tokens={cumulative_tokens:,}",
                flush=True,
            )

    # Select final global config
    full_records = [r for r in records.values() if r.fidelity >= full_fidelity and r.n_done >= full_fidelity]
    if full_records:
        selection_mode = "full_fidelity_empirical"
        full_records.sort(key=lambda r: (-r.pass_at_1, r.avg_cost, r.config.config_id))
        best_config = full_records[0].config
    else:
        # Fallback: pick best empirically observed high-fidelity record.
        observed: list[EcoTuneRecord] = []
        for cfg_id in by_config:
            rec = _best_empirical_record(cfg_id)
            if rec is not None:
                observed.append(rec)
        if observed:
            selection_mode = "highest_observed_fidelity_empirical"
            observed.sort(key=lambda r: (-r.pass_at_1, -r.fidelity, r.avg_cost, r.config.config_id))
            best_config = observed[0].config
        else:
            selection_mode = "first_config_fallback"
            best_config = config_library[0]

    metadata = {
        "method": "EcoTune",
        "n_evaluations": int(n_new_evals),
        "n_unique_configs": int(len(by_config)),
        "offline_tokens": int(cumulative_tokens),
        "offline_simulated_time_s": float(cumulative_runtime_s),
        "levels": [int(x) for x in levels],
        "min_problems": int(min(levels)),
        "max_problems": int(max(levels)),
        "eta": int(max(2, int(eta))),
        "threshold": float(threshold),
        "candidates_per_iter": int(candidates_per_iter),
        "selected_config_id": best_config.config_id,
        "selection_mode": selection_mode,
        "n_promotions": int(n_promotions),
        "n_positive_records": int(sum(1 for r in records.values() if r.pass_at_1 > 0.0)),
        "frequency_penalty_values": [float(v) for v in freq_values],
        "tune_model_size": bool(use_two_model),
        "model_ids": model_ids,
    }
    print(
        f"[EcoTune] done evals={n_new_evals} unique_cfg={len(by_config)} "
        f"tokens={cumulative_tokens:,} selected={best_config.config_id}",
        flush=True,
    )
    return best_config, metadata
