from types import SimpleNamespace

import numpy as np

from src.nsga2 import ConfigSearchProblem, genome_to_config


def test_compile_failures_count_as_zero_pass_in_objective_aggregation():
    problems = [
        SimpleNamespace(problem_id="p_compile_fail", dataset="livecodebench"),
        SimpleNamespace(problem_id="p_ok", dataset="livecodebench"),
    ]

    def evaluate_func(problem, config, n_samples):
        if problem.problem_id == "p_compile_fail":
            # Compile failure must count as pass=0, but still count cost.
            return 0.8, 100, 1, 0.0, 1
        return 1.0, 200, 1, 0.0, 0

    search_problem = ConfigSearchProblem(
        model_id="qwen2.5-coder-7b",
        problems=problems,
        evaluate_func=evaluate_func,
        n_samples=1,
        early_stopping=True,
        dataset=None,
        experiment_name=None,
        max_tokens=0,
        cumulative_tokens_ref=[0],
    )

    out = {}
    x = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)
    search_problem._evaluate(x, out)
    f = out["F"]

    # Expected pass average: (0.0 + 1.0) / 2 = 0.5  -> objective uses negative value.
    assert np.isclose(f[0, 0], -0.5)
    # Expected cost average: (100 + 200) / 2 = 150.0
    assert np.isclose(f[0, 1], 150.0)


def test_blocked_config_ids_are_penalized_without_evaluation():
    problems = [SimpleNamespace(problem_id="p1", dataset="livecodebench")]
    calls = {"count": 0}

    def evaluate_func(problem, config, n_samples):
        calls["count"] += 1
        return 1.0, 10, 1, 0.0, 0

    # Resolve genome [0,0,0,0,0]'s real config_id dynamically rather than a
    # hardcoded literal — the template/strategy/sampling grid ordering is an
    # implementation detail of genome_to_config's defaults and has changed
    # before; a stale hardcoded id here would silently make the "blocked"
    # test not actually match anything (the previous literal
    # "qwen2.5-coder-7b__zero_shot__single_pass__t0.0_p0.0_f-0.5" no longer corresponds to
    # this genome, so blocked_config_ids never matched and the config was
    # evaluated for real instead of penalized).
    probe_problem = ConfigSearchProblem(
        model_id="qwen2.5-coder-7b",
        problems=problems,
        evaluate_func=evaluate_func,
        n_samples=1,
        early_stopping=True,
        dataset=None,
        experiment_name=None,
        max_tokens=0,
        cumulative_tokens_ref=[0],
    )
    blocked_id = genome_to_config(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        "qwen2.5-coder-7b",
        template_ids=probe_problem.template_ids,
        strategy_ids=probe_problem.strategy_ids,
        temperature_values=probe_problem.temperature_values,
        top_p_values=probe_problem.top_p_values,
        frequency_penalty_values=probe_problem.frequency_penalty_values,
    ).config_id

    search_problem = ConfigSearchProblem(
        model_id="qwen2.5-coder-7b",
        problems=problems,
        evaluate_func=evaluate_func,
        n_samples=1,
        early_stopping=True,
        dataset=None,
        experiment_name=None,
        max_tokens=0,
        cumulative_tokens_ref=[0],
        blocked_config_ids={blocked_id},
    )

    out = {}
    x = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)
    search_problem._evaluate(x, out)
    f = out["F"]

    assert np.isclose(f[0, 0], -0.0)
    assert np.isclose(f[0, 1], 1e6)
    assert calls["count"] == 0


def test_round_robin_problem_order_rotates_across_configs():
    problems = [
        SimpleNamespace(problem_id="p1", dataset="livecodebench"),
        SimpleNamespace(problem_id="p2", dataset="livecodebench"),
        SimpleNamespace(problem_id="p3", dataset="livecodebench"),
    ]
    calls = []

    def evaluate_func(problem, config, n_samples):
        calls.append((config.config_id, problem.problem_id))
        return 1.0, 1, 1, 0.0, 0

    search_problem = ConfigSearchProblem(
        model_id="qwen2.5-coder-7b",
        problems=problems,
        evaluate_func=evaluate_func,
        n_samples=1,
        early_stopping=True,
        dataset=None,
        experiment_name=None,
        max_tokens=0,
        cumulative_tokens_ref=[0],
    )

    out = {}
    x = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],  # config A
            [0.0, 1.0, 0.0, 0.0, 0.0],  # config B
        ],
        dtype=float,
    )
    search_problem._evaluate(x, out)

    # Config A should see p1,p2,p3. Config B should start from p2 then wrap.
    assert [pid for _, pid in calls[:3]] == ["p1", "p2", "p3"]
    assert [pid for _, pid in calls[3:6]] == ["p2", "p3", "p1"]


def test_cached_records_respect_token_budget():
    problems = [
        SimpleNamespace(problem_id="p1", dataset="livecodebench"),
        SimpleNamespace(problem_id="p2", dataset="livecodebench"),
    ]

    class DummyDataset:
        def get_evaluation(self, **kwargs):
            return SimpleNamespace(pass_at_1=1.0, tokens_total=100, n_total=1)

    def evaluate_func(problem, config, n_samples):
        raise AssertionError("Should not call live evaluator when cache record exists")

    tokens = [0]
    search_problem = ConfigSearchProblem(
        model_id="qwen2.5-coder-7b",
        problems=problems,
        evaluate_func=evaluate_func,
        n_samples=1,
        early_stopping=True,
        dataset=DummyDataset(),
        experiment_name="exp",
        max_tokens=150,
        cumulative_tokens_ref=tokens,
    )

    out = {}
    x = np.array([[0.0, 0.0, 0.0, 0.0, 0.0]], dtype=float)
    search_problem._evaluate(x, out)
    f = out["F"]

    # Only one cached record can fit in budget (100); second one is skipped.
    assert np.isclose(f[0, 0], -1.0)
    assert np.isclose(f[0, 1], 100.0)
    assert tokens[0] == 100
