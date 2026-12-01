"""Shared candidate ordering, fidelity levels, and Pareto-front selection for global tuners."""

from dataclasses import dataclass

from typing import Callable, Optional

import hashlib

import numpy as np

import sys

from src.config import (
    PipelineConfig,
    SamplingParams,
    PROMPT_IDS,
    GENERATION_STRATEGY_IDS,
    TEMPERATURE_VALUES,
    TOP_P_VALUES,
    FREQUENCY_PENALTY_VALUES,
)

from src.data import CodeProblem

@dataclass
class ParetoFront:
    """Pareto front result from multi-objective optimization."""

    configs: list[PipelineConfig]
    objectives: np.ndarray  # Shape (n_configs, 2): [pass@1, cost]

def _difficulty_key(problem: CodeProblem) -> str:
    d = (problem.difficulty or "Medium").strip().capitalize()
    if d not in {"Easy", "Medium", "Hard"}:
        return "Other"
    return d

def _stable_problem_order(
    problems: list[CodeProblem],
    config_id: str,
    seed: int,
) -> list[CodeProblem]:
    """Deterministic, difficulty-aware problem order for one config."""
    by_diff: dict[str, list[CodeProblem]] = {"Easy": [], "Medium": [], "Hard": [], "Other": []}
    for p in problems:
        by_diff[_difficulty_key(p)].append(p)

    key = f"{seed}|{config_id}".encode("utf-8")
    h = hashlib.sha256(key).digest()
    rng_seed = int.from_bytes(h[:8], "little", signed=False) % (2**32)
    rng = np.random.default_rng(rng_seed)
    for k in by_diff:
        if len(by_diff[k]) > 1:
            idx = rng.permutation(len(by_diff[k]))
            by_diff[k] = [by_diff[k][i] for i in idx]

    order: list[CodeProblem] = []
    curs = {k: 0 for k in by_diff}
    phase = ["Easy", "Medium", "Hard", "Other"]
    while True:
        appended = False
        for k in phase:
            i = curs[k]
            if i < len(by_diff[k]):
                order.append(by_diff[k][i])
                curs[k] += 1
                appended = True
        if not appended:
            break
    return order

def _is_dominated(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Return True if point a=(pass,cost) is dominated by b."""
    a_pass, a_cost = a
    b_pass, b_cost = b
    return (b_pass >= a_pass and b_cost <= a_cost) and (b_pass > a_pass or b_cost < a_cost)

def _build_pareto_from_records(records: list[dict]) -> ParetoFront:
    if not records:
        return ParetoFront(configs=[], objectives=np.empty((0, 2)))

    pareto_records: list[dict] = []
    for i, ri in enumerate(records):
        ai = (ri["pass_at_1"], ri["cost"])
        dominated = False
        for j, rj in enumerate(records):
            if i == j:
                continue
            bj = (rj["pass_at_1"], rj["cost"])
            if _is_dominated(ai, bj):
                dominated = True
                break
        if not dominated:
            pareto_records.append(ri)

    configs = [r["pipeline_config"] for r in pareto_records]
    objectives = np.array([[r["pass_at_1"], r["cost"]] for r in pareto_records], dtype=float)
    return ParetoFront(configs=configs, objectives=objectives)

def _resolve_pipeline_config(
    config,
    model_id: str,
    tune_model_size: bool,
    instruction_lookup: dict | None = None,
) -> tuple[str, PipelineConfig]:
    resolved_model_id = config["model_id"] if tune_model_size else model_id
    sampling_params = SamplingParams(
        temperature=config["temperature"],
        top_p=config["top_p"],
        frequency_penalty=config["frequency_penalty"],
    )
    pipeline_config = PipelineConfig(
        model_id=resolved_model_id,
        template_id=config["template"],
        strategy_id=config["strategy"],
        sampling_id=sampling_params.sampling_id,
        instruction_prefix=(
            instruction_lookup.get(config["template"]) if instruction_lookup else None
        ),
    )
    return resolved_model_id, pipeline_config

def _build_problem_budget_levels(max_problems: int, min_problems: int, eta: int) -> list[int]:
    max_p = max(1, int(max_problems))
    min_p = max(1, min(int(min_problems), max_p))
    eta = max(2, int(eta))
    levels = [max_p]
    cur = max_p
    while cur > min_p:
        nxt = max(min_p, int(np.ceil(cur / eta)))
        if nxt == levels[-1]:
            break
        levels.append(nxt)
        cur = nxt
    levels = sorted(set(levels))
    if levels[0] != min_p:
        levels = [min_p] + levels
    if levels[-1] != max_p:
        levels = levels + [max_p]
    return levels

def select_by_utility(
    pareto_front: ParetoFront,
    alpha: float = 0.5,
) -> PipelineConfig:
    """Select one config from the Pareto front (global config for all test problems)."""
    if not pareto_front.configs:
        raise ValueError("Empty Pareto front")

    objectives = pareto_front.objectives  # (n_configs, 2): [pass@1, cost]
    pass_rates = objectives[:, 0]
    costs = objectives[:, 1]

    max_pass = pass_rates.max()
    min_pass = pass_rates.min()
    norm_pass = (pass_rates - min_pass) / (max_pass - min_pass + 1e-6)

    max_cost = costs.max()
    min_cost = costs.min()
    norm_inv_cost = (max_cost - costs) / (max_cost - min_cost + 1e-6)

    utilities = alpha * norm_pass + (1 - alpha) * norm_inv_cost
    best_idx = int(np.argmax(utilities))
    return pareto_front.configs[best_idx]
