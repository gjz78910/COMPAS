"""NSGA-II implementation for multi-objective config search using pymoo.

Operators:
  - Crossover: Uniform for categorical, SBX for continuous
  - Mutation:  Random reset for categorical, polynomial for continuous
  - Selection: Non-dominated sorting + crowding distance
"""

import numpy as np
from pymoo.core.problem import Problem
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.optimize import minimize
from typing import Callable, Optional
import random
import hashlib

from src.config import (
    ALL_PROMPT_IDS,
    PipelineConfig,
    SamplingParams,
    PROMPT_IDS,
    GENERATION_STRATEGY_IDS,
    TEMPERATURE_VALUES,
    TOP_P_VALUES,
    FREQUENCY_PENALTY_VALUES,
    default_pipeline_config,
)
from src.evaluation_dataset import EvaluationDataset

# Genome layout (all categorical):
#   x[0]: template_idx      (categorical, 0..len(template_ids)-1)
#   x[1]: strategy_idx      (categorical, 0..2 -> single_pass-test_driven)
#   x[2]: temperature_idx   (categorical, 0..7 -> TEMPERATURE_VALUES)
#   x[3]: top_p_idx         (categorical, 0..4 -> TOP_P_VALUES)
#   x[4]: freq_penalty_idx  (categorical, 0..2 -> FREQUENCY_PENALTY_VALUES)

N_CATEGORICAL = 5
N_CONTINUOUS = 0
NSGA2_MAX_POP = 20
NSGA2_MAX_GEN = 10


def _resolve_template_ids(template_ids: Optional[list[str]]) -> list[str]:
    """Return active template IDs for this NSGA-II run."""
    if template_ids is None:
        return list(PROMPT_IDS)
    seen: list[str] = []
    for tid in template_ids:
        if tid in ALL_PROMPT_IDS and tid not in seen:
            seen.append(tid)
    if not seen:
        raise ValueError(
            "NSGA-II template search space is empty after filtering. "
            f"Requested={template_ids}, allowed={ALL_PROMPT_IDS}"
        )
    return seen


def _resolve_strategy_ids(strategy_ids: Optional[list[str]]) -> list[str]:
    """Return active strategy IDs for this NSGA-II run."""
    if strategy_ids is None:
        return list(GENERATION_STRATEGY_IDS)

    seen: list[str] = []
    for sid in strategy_ids:
        if sid in GENERATION_STRATEGY_IDS and sid not in seen:
            seen.append(sid)

    if not seen:
        raise ValueError(
            "NSGA-II strategy search space is empty after filtering. "
            f"Requested={strategy_ids}, allowed={GENERATION_STRATEGY_IDS}"
        )

    return seen


def _resolve_float_domain(
    values: Optional[list[float]],
    default_values: list[float],
    *,
    name: str,
) -> list[float]:
    """Resolve float-valued discrete domains while preserving order."""
    if values is None:
        return list(default_values)

    seen: list[float] = []
    allowed = set(default_values)
    for value in values:
        try:
            parsed = float(value)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Invalid {name} value: {value!r}") from e
        if parsed in allowed and parsed not in seen:
            seen.append(parsed)

    if not seen:
        raise ValueError(
            f"NSGA-II {name} search space is empty after filtering. "
            f"Requested={values}, allowed={default_values}"
        )

    return seen


# ---------------------------------------------------------------------------
# Mixed-variable crossover: uniform for categorical, SBX for continuous
# ---------------------------------------------------------------------------

class MixedCrossover(Crossover):
    """Uniform crossover for all categorical genes."""

    def __init__(self, prob_cat=0.5, eta_sbx=15, prob_sbx=0.9):
        super().__init__(n_parents=2, n_offsprings=2)
        self.prob_cat = prob_cat
        self.eta_sbx = eta_sbx
        self.prob_sbx = prob_sbx
        self._sbx = SBX(prob=prob_sbx, eta=eta_sbx)

    def _do(self, problem, X, **kwargs):
        # pymoo passes X with shape (n_parents, n_matings, n_var)
        n_parents, n_matings, n_var = X.shape
        n_offsprings = self.n_offsprings
        # pymoo expects output shape (n_offsprings, n_matings, n_var)
        Y = np.zeros((n_offsprings, n_matings, n_var))

        for k in range(n_matings):
            # Access parents: X[parent_idx, mating_idx, :]
            if n_parents < 2:
                Y[0, k] = X[0, k]
                if n_offsprings > 1:
                    Y[1, k] = X[0, k]
                continue
            p1, p2 = X[0, k], X[1, k]
            o1, o2 = np.copy(p1), np.copy(p2)

            # Categorical genes: uniform crossover
            for j in range(N_CATEGORICAL):
                if np.random.random() < self.prob_cat:
                    o1[j], o2[j] = o2[j], o1[j]

            # Continuous genes: SBX crossover
            if np.random.random() < self.prob_sbx:
                cont_p = np.stack([p1[N_CATEGORICAL:], p2[N_CATEGORICAL:]])
                xl = problem.xl[N_CATEGORICAL:]
                xu = problem.xu[N_CATEGORICAL:]

                for j in range(N_CONTINUOUS):
                    if np.random.random() < 0.5:
                        continue
                    y1, y2 = sorted([cont_p[0, j], cont_p[1, j]])
                    if abs(y2 - y1) < 1e-14:
                        continue
                    beta = 1.0 + (2.0 * (y1 - xl[j]) / (y2 - y1 + 1e-14))
                    alpha = 2.0 - beta ** (-(self.eta_sbx + 1.0))
                    u = np.random.random()
                    if u <= 1.0 / alpha:
                        betaq = (u * alpha) ** (1.0 / (self.eta_sbx + 1.0))
                    else:
                        betaq = (1.0 / (2.0 - u * alpha)) ** (1.0 / (self.eta_sbx + 1.0))
                    c1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
                    c2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1))
                    o1[N_CATEGORICAL + j] = np.clip(c1, xl[j], xu[j])
                    o2[N_CATEGORICAL + j] = np.clip(c2, xl[j], xu[j])

            Y[0, k] = o1
            Y[1, k] = o2

        return Y


# ---------------------------------------------------------------------------
# Mixed-variable mutation: random reset for categorical, PM for continuous
# ---------------------------------------------------------------------------

class MixedMutation(Mutation):
    """Random reset for all categorical genes."""

    def __init__(self, prob_cat=0.2, eta_pm=20, prob_pm=None):
        super().__init__()
        self.prob_cat = prob_cat
        self.eta_pm = eta_pm
        self.prob_pm = prob_pm  # per-variable; if None, defaults to 1/n_var

    def _do(self, problem, X, **kwargs):
        Y = np.copy(X)
        n_ind, n_var = X.shape

        # All genes are categorical
        cat_bounds = [
            (int(problem.xl[0]), int(problem.xu[0])),  # template_idx
            (int(problem.xl[1]), int(problem.xu[1])),  # strategy_idx
            (int(problem.xl[2]), int(problem.xu[2])),  # temperature_idx
            (int(problem.xl[3]), int(problem.xu[3])),  # top_p_idx
            (int(problem.xl[4]), int(problem.xu[4])),  # freq_penalty_idx
        ]

        for i in range(n_ind):
            # All genes are categorical: random reset
            for j in range(N_CATEGORICAL):
                if np.random.random() < self.prob_cat:
                    lo, hi = cat_bounds[j]
                    Y[i, j] = float(np.random.randint(lo, hi + 1))

        return Y


# ---------------------------------------------------------------------------
# Genome ↔ Config conversion
# ---------------------------------------------------------------------------

def genome_to_config(
    genome: np.ndarray,
    model_id: str,
    template_ids: Optional[list[str]] = None,
    strategy_ids: Optional[list[str]] = None,
    temperature_values: Optional[list[float]] = None,
    top_p_values: Optional[list[float]] = None,
    frequency_penalty_values: Optional[list[float]] = None,
) -> PipelineConfig:
    """Convert NSGA-II genome to PipelineConfig.

    Genome encoding (all categorical):
    - x[0]: template_idx (0..len(template_ids)-1)
    - x[1]: strategy_idx (0..len(strategy_ids)-1)
    - x[2]: temperature_idx (0..len(temperature_values)-1)
    - x[3]: top_p_idx (0..len(top_p_values)-1)
    - x[4]: freq_penalty_idx (0..len(frequency_penalty_values)-1)
    """
    active_template_ids = _resolve_template_ids(template_ids)
    active_strategy_ids = _resolve_strategy_ids(strategy_ids)
    active_temperature_values = _resolve_float_domain(
        temperature_values,
        TEMPERATURE_VALUES,
        name="temperature",
    )
    active_top_p_values = _resolve_float_domain(
        top_p_values,
        TOP_P_VALUES,
        name="top_p",
    )
    active_frequency_penalty_values = _resolve_float_domain(
        frequency_penalty_values,
        FREQUENCY_PENALTY_VALUES,
        name="frequency_penalty",
    )

    template_idx = int(round(np.clip(genome[0], 0, len(active_template_ids) - 1)))
    strategy_idx = int(round(np.clip(genome[1], 0, len(active_strategy_ids) - 1)))
    temperature_idx = int(round(np.clip(genome[2], 0, len(active_temperature_values) - 1)))
    top_p_idx = int(round(np.clip(genome[3], 0, len(active_top_p_values) - 1)))
    freq_penalty_idx = int(
        round(np.clip(genome[4], 0, len(active_frequency_penalty_values) - 1))
    )

    template_id = active_template_ids[template_idx]
    strategy_id = active_strategy_ids[strategy_idx]
    temperature = active_temperature_values[temperature_idx]
    top_p = active_top_p_values[top_p_idx]
    freq_penalty = active_frequency_penalty_values[freq_penalty_idx]

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        frequency_penalty=freq_penalty,
    )

    return PipelineConfig(
        model_id=model_id,
        template_id=template_id,
        strategy_id=strategy_id,
        sampling_id=sampling_params.sampling_id,
    )


def config_to_genome(
    config: PipelineConfig,
    template_ids: Optional[list[str]] = None,
    strategy_ids: Optional[list[str]] = None,
    temperature_values: Optional[list[float]] = None,
    top_p_values: Optional[list[float]] = None,
    frequency_penalty_values: Optional[list[float]] = None,
) -> np.ndarray:
    """Convert PipelineConfig to NSGA-II genome.

    Returns:
        Array of shape (5,) with [template_idx, strategy_idx, temp_idx, top_p_idx, freq_penalty_idx]
    
    Raises:
        ValueError: If config values are not in the discrete search space (should not happen
                    if configs are created from the discrete grid).
    """
    active_template_ids = _resolve_template_ids(template_ids)
    active_strategy_ids = _resolve_strategy_ids(strategy_ids)
    active_temperature_values = _resolve_float_domain(
        temperature_values,
        TEMPERATURE_VALUES,
        name="temperature",
    )
    active_top_p_values = _resolve_float_domain(
        top_p_values,
        TOP_P_VALUES,
        name="top_p",
    )
    active_frequency_penalty_values = _resolve_float_domain(
        frequency_penalty_values,
        FREQUENCY_PENALTY_VALUES,
        name="frequency_penalty",
    )

    try:
        template_idx = active_template_ids.index(config.template_id)
    except ValueError as e:
        raise ValueError(
            f"Template {config.template_id} not in active NSGA-II template space: {active_template_ids}"
        ) from e
    try:
        strategy_idx = active_strategy_ids.index(config.strategy_id)
    except ValueError as e:
        raise ValueError(
            f"Strategy {config.strategy_id} not in active NSGA-II strategy space: {active_strategy_ids}"
        ) from e
    params = config.sampling_params

    # Map actual values to indices in the discrete search space
    try:
        temperature_idx = active_temperature_values.index(params.temperature)
        top_p_idx = active_top_p_values.index(params.top_p)
        freq_penalty_idx = active_frequency_penalty_values.index(params.frequency_penalty)
    except ValueError as e:
        raise ValueError(
            f"Config value not in discrete search space: {e}. "
            f"Temperature must be in {active_temperature_values}, "
            f"top_p in {active_top_p_values}, "
            f"frequency_penalty in {active_frequency_penalty_values}"
        ) from e

    return np.array([
        float(template_idx),
        float(strategy_idx),
        float(temperature_idx),
        float(top_p_idx),
        float(freq_penalty_idx),
    ])


# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------

class ConfigSearchProblem(Problem):
    """Pymoo Problem for multi-objective config search.

    Objectives:
    - Maximize pass@1
    - Minimize cost (tokens_total)
    """

    def __init__(
        self,
        model_id: str,
        problems: list,
        evaluate_func: Callable,
        n_samples: int = 1,
        early_stopping: bool = True,
        dataset: Optional[EvaluationDataset] = None,
        experiment_name: Optional[str] = None,
        max_tokens: int = 0,
        cumulative_tokens_ref: Optional[list] = None,
        cumulative_time_ref: Optional[list] = None,
        blocked_config_ids: Optional[set[str]] = None,
        count_cached_tokens: bool = True,
        per_config_token_budget: int = 0,
        require_cache_hits: bool = False,
        template_ids: Optional[list[str]] = None,
        strategy_ids: Optional[list[str]] = None,
        temperature_values: Optional[list[float]] = None,
        top_p_values: Optional[list[float]] = None,
        frequency_penalty_values: Optional[list[float]] = None,
        config_transform: Optional[Callable[[PipelineConfig, object, int], PipelineConfig]] = None,
    ):
        # Genome bounds: [template_idx, strategy_idx, temp_idx, top_p_idx, freq_penalty_idx]
        # All are categorical indices
        self.template_ids = _resolve_template_ids(template_ids)
        self.strategy_ids = _resolve_strategy_ids(strategy_ids)
        self.temperature_values = _resolve_float_domain(
            temperature_values,
            TEMPERATURE_VALUES,
            name="temperature",
        )
        self.top_p_values = _resolve_float_domain(
            top_p_values,
            TOP_P_VALUES,
            name="top_p",
        )
        self.frequency_penalty_values = _resolve_float_domain(
            frequency_penalty_values,
            FREQUENCY_PENALTY_VALUES,
            name="frequency_penalty",
        )
        xl = np.array([
            0.0,  # template_idx
            0.0,  # strategy_idx
            0.0,  # temperature_idx
            0.0,  # top_p_idx
            0.0,  # freq_penalty_idx
        ])
        xu = np.array([
            float(len(self.template_ids) - 1),
            float(len(self.strategy_ids) - 1),
            float(len(self.temperature_values) - 1),
            float(len(self.top_p_values) - 1),
            float(len(self.frequency_penalty_values) - 1),
        ])

        super().__init__(
            n_var=5,
            n_obj=2,
            n_constr=0,
            xl=xl,
            xu=xu,
        )

        self.model_id = model_id
        self.problems = problems
        self.evaluate_func = evaluate_func
        self.n_samples = n_samples
        self.early_stopping = early_stopping
        self.dataset = dataset
        self.experiment_name = experiment_name
        self.max_tokens = max_tokens
        self.cumulative_tokens_ref = cumulative_tokens_ref if cumulative_tokens_ref is not None else [0]
        self.cumulative_time_ref = cumulative_time_ref if cumulative_time_ref is not None else [0.0]
        self.blocked_config_ids = blocked_config_ids or set()
        self.count_cached_tokens = count_cached_tokens
        self.per_config_token_budget = max(0, int(per_config_token_budget))
        self.require_cache_hits = bool(require_cache_hits)
        self.config_transform = config_transform
        self._problem_cursor = 0

        # Cache for evaluated configs (in-memory, per-run)
        self._cache = {}
        self._evaluated_config_count = 0

    @staticmethod
    def _stable_jitter(config_key: str) -> float:
        """Deterministic tiny jitter for stable objective tie-breaking."""
        digest = hashlib.blake2b(config_key.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, byteorder="big", signed=False)
        return (value % 1_000_000) * 1e-12

    def _next_problem_order(self):
        """Return problems in cyclic round-robin order for fair budget-limited coverage."""
        if not self.problems:
            return []
        start = self._problem_cursor % len(self.problems)
        ordered = self.problems[start:] + self.problems[:start]
        self._problem_cursor = (self._problem_cursor + 1) % len(self.problems)
        return ordered

    def _evaluate(self, X, out, *args, **kwargs):
        n_pop = X.shape[0]
        F = np.zeros((n_pop, 2))

        for i in range(n_pop):
            genome = X[i]

            config = genome_to_config(
                genome,
                self.model_id,
                template_ids=self.template_ids,
                strategy_ids=self.strategy_ids,
                temperature_values=self.temperature_values,
                top_p_values=self.top_p_values,
                frequency_penalty_values=self.frequency_penalty_values,
            )
            config_key = config.config_id

            if config_key in self.blocked_config_ids:
                F[i, 0] = -0.0
                F[i, 1] = 1e6
                continue

            # Check in-memory cache first
            if config_key in self._cache:
                pass_at_1, cost = self._cache[config_key]
            else:
                self._evaluated_config_count += 1
                short_cfg = "__".join(config.config_id.split("__")[1:])
                total_pass = 0.0
                total_cost = 0
                total_eval = 0
                total_compile_errors = 0
                cache_hits = 0
                new_evals = 0
                config_start_tokens = self.cumulative_tokens_ref[0]
                config_token_limit = 0
                if self.max_tokens > 0:
                    if self.per_config_token_budget > 0:
                        config_token_limit = min(
                            self.max_tokens,
                            config_start_tokens + self.per_config_token_budget,
                        )
                    else:
                        config_token_limit = self.max_tokens

                # Check dataset for each problem
                for problem in self._next_problem_order():
                    if self.max_tokens > 0 and self.cumulative_tokens_ref[0] >= self.max_tokens:
                        break
                    if (
                        config_token_limit > 0
                        and total_eval > 0
                        and self.cumulative_tokens_ref[0] >= config_token_limit
                    ):
                        break

                    eval_config = config
                    if self.config_transform is not None:
                        eval_config = self.config_transform(config, problem, total_eval)

                    # Try to get from dataset first
                    if self.dataset is not None:
                        record = self.dataset.get_evaluation(
                            problem_id=problem.problem_id,
                            config_id=eval_config.config_id,
                            model_id=self.model_id,
                            n_samples=self.n_samples,
                            experiment_name=self.experiment_name,
                            dataset=problem.dataset,
                        )
                        if record:
                            projected_tokens = self.cumulative_tokens_ref[0] + record.tokens_total
                            if (
                                self.max_tokens > 0
                                and self.count_cached_tokens
                                and projected_tokens > self.max_tokens
                            ):
                                break
                            if (
                                self.count_cached_tokens
                                and config_token_limit > 0
                                and projected_tokens > config_token_limit
                                and total_eval > 0
                            ):
                                break
                            total_pass += record.pass_at_1
                            total_cost += record.tokens_total
                            total_eval += 1
                            cache_hits += 1
                            self.cumulative_time_ref[0] += float(
                                getattr(record, "time_generation_s", 0.0) or 0.0
                            )
                            if self.count_cached_tokens:
                                self.cumulative_tokens_ref[0] += record.tokens_total
                            print(
                                f"  [reuse] {problem.problem_id} {short_cfg} cost={record.tokens_total:,}",
                                flush=True,
                            )
                            continue
                    
                    # Not in dataset, need to evaluate
                    try:
                        if self.require_cache_hits:
                            raise RuntimeError(
                                f"[NSGA2 strict replay] cache miss: problem={problem.problem_id} "
                                f"config={eval_config.config_id} exp={self.experiment_name}"
                            )
                        if self.max_tokens > 0 and self.cumulative_tokens_ref[0] >= self.max_tokens:
                            pass_at_1 = 0.0
                            cost = 1e6
                            break
                        if (
                            config_token_limit > 0
                            and total_eval > 0
                            and self.cumulative_tokens_ref[0] >= config_token_limit
                        ):
                            break
                        
                        new_evals += 1
                        result = self.evaluate_func(problem, eval_config, self.n_samples)
                        if len(result) >= 5:
                            pass_at_1, tokens_total, llm_calls, generation_time, compile_errors = result
                        else:
                            pass_at_1, tokens_total, compile_errors = result[:3]
                            generation_time = float(result[3]) if len(result) > 3 else 0.0

                        # Update cumulative tokens toward budget
                        self.cumulative_tokens_ref[0] += tokens_total
                        self.cumulative_time_ref[0] += float(generation_time)

                        if self.early_stopping and bool(compile_errors):
                            pass_at_1 = 0.0

                        total_compile_errors += int(compile_errors)
                        total_pass += pass_at_1
                        total_cost += tokens_total
                        total_eval += 1
                    except Exception:
                        continue

                if total_eval > 0:
                    pass_at_1 = total_pass / total_eval
                    cost = total_cost / total_eval
                else:
                    pass_at_1 = 0.0
                    cost = 1e6

                # Cache result (even if from dataset, for faster lookup in same run)
                self._cache[config_key] = (pass_at_1, cost)
                tokens_this = self.cumulative_tokens_ref[0] - config_start_tokens
                if self.max_tokens > 0:
                    budget_pct = int(100 * self.cumulative_tokens_ref[0] / self.max_tokens)
                    budget_str = f"{self.cumulative_tokens_ref[0]:,}/{self.max_tokens:,} ({budget_pct}%)"
                else:
                    budget_str = f"{self.cumulative_tokens_ref[0]:,}"
                print(
                    f"  [NSGA2] #{self._evaluated_config_count} {short_cfg} "
                    f"probs={total_eval}/{len(self.problems)} [cached={cache_hits} new={new_evals}] "
                    f"pass={pass_at_1:.3f} used={tokens_this:,} total={budget_str}",
                    flush=True,
                )

            # pymoo minimizes, so negate pass@1
            # Add deterministic tiny jitter so tie cases always sort the same way.
            jitter = self._stable_jitter(config_key)
            F[i, 0] = -pass_at_1 + jitter
            F[i, 1] = cost + jitter

        out["F"] = F


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_nsga2_search(
    model_id: str,
    problems: list,
    evaluate_func: Callable,
    n_pop: int = 50,
    n_gen: int = 20,
    n_samples: int = 1,
    early_stopping: bool = True,
    warm_start_configs: Optional[list[PipelineConfig]] = None,
    seed: int = 42,
    dataset: Optional[EvaluationDataset] = None,
    experiment_name: Optional[str] = None,
    max_tokens: int = 0,
    cumulative_tokens_ref: Optional[list] = None,
    cumulative_time_ref: Optional[list] = None,
    blocked_config_ids: Optional[set[str]] = None,
    count_cached_tokens: bool = True,
    per_config_token_budget: int = 0,
    require_cache_hits: bool = False,
    template_ids: Optional[list[str]] = None,
    strategy_ids: Optional[list[str]] = None,
    temperature_values: Optional[list[float]] = None,
    top_p_values: Optional[list[float]] = None,
    frequency_penalty_values: Optional[list[float]] = None,
    force_include_default_config: bool = True,
    config_transform: Optional[Callable[[PipelineConfig, object, int], PipelineConfig]] = None,
) -> tuple[list[PipelineConfig], np.ndarray]:
    """Run NSGA-II search for config optimization.

    Uses mixed-variable operators:
    - Crossover: uniform for categorical (template, strategy), SBX for continuous
    - Mutation: random reset for categorical, polynomial for continuous
    """
    requested_pop = n_pop
    requested_gen = n_gen
    n_pop = max(2, min(int(n_pop), NSGA2_MAX_POP))
    n_gen = max(1, min(int(n_gen), NSGA2_MAX_GEN))
    if requested_pop != n_pop or requested_gen != n_gen:
        print(
            f"  [NSGA2] capped: pop={requested_pop}->{n_pop}, gen={requested_gen}->{n_gen}",
            flush=True,
        )

    random.seed(seed)
    np.random.seed(seed)

    # Create shared token counter if not provided
    if cumulative_tokens_ref is None:
        cumulative_tokens_ref = [0]
    if cumulative_time_ref is None:
        cumulative_time_ref = [0.0]

    active_template_ids = _resolve_template_ids(template_ids)
    active_strategy_ids = _resolve_strategy_ids(strategy_ids)
    active_temperature_values = _resolve_float_domain(
        temperature_values,
        TEMPERATURE_VALUES,
        name="temperature",
    )
    active_top_p_values = _resolve_float_domain(
        top_p_values,
        TOP_P_VALUES,
        name="top_p",
    )
    active_frequency_penalty_values = _resolve_float_domain(
        frequency_penalty_values,
        FREQUENCY_PENALTY_VALUES,
        name="frequency_penalty",
    )

    # Ensure the default config is evaluated at least once per run/group.
    if force_include_default_config:
        default_cfg = default_pipeline_config(model_id)
        default_params = default_cfg.sampling_params
        default_is_in_space = (
            default_cfg.template_id in active_template_ids
            and default_cfg.strategy_id in active_strategy_ids
            and default_params.temperature in active_temperature_values
            and default_params.top_p in active_top_p_values
            and default_params.frequency_penalty in active_frequency_penalty_values
        )
        if default_is_in_space:
            if blocked_config_ids and default_cfg.config_id in blocked_config_ids:
                blocked_config_ids = set(blocked_config_ids)
                blocked_config_ids.discard(default_cfg.config_id)
        else:
            default_cfg = None
    else:
        default_cfg = None

    problem = ConfigSearchProblem(
        model_id=model_id,
        problems=problems,
        evaluate_func=evaluate_func,
        n_samples=n_samples,
        early_stopping=early_stopping,
        dataset=dataset,
        experiment_name=experiment_name,
        max_tokens=max_tokens,
        cumulative_tokens_ref=cumulative_tokens_ref,
        cumulative_time_ref=cumulative_time_ref,
        blocked_config_ids=blocked_config_ids,
        count_cached_tokens=count_cached_tokens,
        per_config_token_budget=per_config_token_budget,
        require_cache_hits=require_cache_hits,
        template_ids=active_template_ids,
        strategy_ids=active_strategy_ids,
        temperature_values=active_temperature_values,
        top_p_values=active_top_p_values,
        frequency_penalty_values=active_frequency_penalty_values,
        config_transform=config_transform,
    )

    # Initialize population using a deterministic local RNG.
    rng = np.random.default_rng(seed)

    def _sample_random_genomes(n: int) -> np.ndarray:
        X = np.zeros((n, 5), dtype=float)
        X[:, 0] = rng.integers(0, len(active_template_ids), size=n)
        X[:, 1] = rng.integers(0, len(active_strategy_ids), size=n)
        X[:, 2] = rng.integers(0, len(active_temperature_values), size=n)
        X[:, 3] = rng.integers(0, len(active_top_p_values), size=n)
        X[:, 4] = rng.integers(0, len(active_frequency_penalty_values), size=n)
        return X

    seed_genomes: list[np.ndarray] = []
    seed_ids: set[str] = set()

    def _append_seed(cfg: PipelineConfig) -> None:
        if cfg.config_id in seed_ids or len(seed_genomes) >= n_pop:
            return
        try:
            genome = config_to_genome(
                cfg,
                template_ids=active_template_ids,
                strategy_ids=active_strategy_ids,
                temperature_values=active_temperature_values,
                top_p_values=active_top_p_values,
                frequency_penalty_values=active_frequency_penalty_values,
            )
        except ValueError:
            return
        seed_genomes.append(genome)
        seed_ids.add(cfg.config_id)

    if default_cfg is not None:
        _append_seed(default_cfg)

    if warm_start_configs:
        for cfg in warm_start_configs:
            _append_seed(cfg)

    if seed_genomes:
        X_init = np.array(seed_genomes, dtype=float)
        if X_init.shape[0] < n_pop:
            X_random = _sample_random_genomes(n_pop - X_init.shape[0])
            X_init = np.vstack([X_init, X_random])
    else:
        X_init = _sample_random_genomes(n_pop)

    # Round all categorical genes in the initial population (all are categorical)
    X_init[:, 0] = np.round(X_init[:, 0]).clip(0, len(active_template_ids) - 1)
    X_init[:, 1] = np.round(X_init[:, 1]).clip(0, len(active_strategy_ids) - 1)
    X_init[:, 2] = np.round(X_init[:, 2]).clip(0, len(active_temperature_values) - 1)
    X_init[:, 3] = np.round(X_init[:, 3]).clip(0, len(active_top_p_values) - 1)
    X_init[:, 4] = np.round(X_init[:, 4]).clip(0, len(active_frequency_penalty_values) - 1)

    # Re-seed global RNG right before pymoo evolution.
    np.random.seed(seed)
    random.seed(seed)

    # Create algorithm with mixed-variable operators
    algorithm = NSGA2(
        pop_size=n_pop,
        sampling=X_init,
        crossover=MixedCrossover(prob_cat=0.5, eta_sbx=15, prob_sbx=0.9),
        mutation=MixedMutation(prob_cat=0.2, eta_pm=20),
        eliminate_duplicates=True,
    )

    budget_info = f" budget={max_tokens:,} per_cfg={per_config_token_budget:,}" if max_tokens > 0 else ""
    print(f"  [NSGA2] Start pop={n_pop} gen={n_gen} probs={len(problems)}{budget_info}", flush=True)

    res = minimize(
        problem,
        algorithm,
        ("n_gen", n_gen),
        seed=seed,
        verbose=False,
    )

    budget_str = f"{cumulative_tokens_ref[0]:,}/{max_tokens:,}" if max_tokens > 0 else f"{cumulative_tokens_ref[0]:,}"
    stop_reason = "budget" if (max_tokens > 0 and cumulative_tokens_ref[0] >= max_tokens) else "gens"
    print(f"  [NSGA2] Done stop={stop_reason} tokens={budget_str} sim_time={cumulative_time_ref[0]:.1f}s", flush=True)

    pareto_genomes = res.X
    pareto_objectives = res.F

    # Handle case where NSGA-II finds no feasible solutions (e.g., token budget exhausted immediately)
    if pareto_genomes is None or pareto_objectives is None:
        print("  [NSGA2] WARNING: no feasible solutions found", flush=True)
        return [], np.empty((0, 2))

    pareto_genomes = np.atleast_2d(pareto_genomes)
    pareto_objectives = np.atleast_2d(pareto_objectives)

    pareto_configs = [
        genome_to_config(
            genome,
            model_id,
            template_ids=active_template_ids,
            strategy_ids=active_strategy_ids,
            temperature_values=active_temperature_values,
            top_p_values=active_top_p_values,
            frequency_penalty_values=active_frequency_penalty_values,
        )
        for genome in pareto_genomes
    ]

    # Convert objectives back (negate pass@1)
    pareto_objectives[:, 0] = -pareto_objectives[:, 0]

    # Deterministic output order for stable warm-start across reruns.
    rows = []
    for i, cfg in enumerate(pareto_configs):
        rows.append((cfg, float(pareto_objectives[i, 0]), float(pareto_objectives[i, 1])))
    rows.sort(key=lambda x: (-x[1], x[2], x[0].config_id))
    pareto_configs = [r[0] for r in rows]
    pareto_objectives = np.array([[r[1], r[2]] for r in rows], dtype=float)

    return pareto_configs, pareto_objectives
