"""Regression test for RouteLLM's offline budget cap.

Root cause #1: `routellm_offline` evaluated both SMALL and LARGE models
on every training problem unconditionally -- no `max_tokens` parameter
existed at all. A real run's own metadata showed this spent 12.68M
offline tokens against a nominal 1M budget (12.7x over), while
EcoTune/PromiseTune/COMPAS all genuinely stop at the cap.

Root cause #2, found immediately after deploying the first fix: a
single shared cumulative counter checked in both phases lets phase 1
(SMALL) alone exhaust the entire budget before phase 2 (LARGE) ever
starts -- confirmed for real via a run's own log, whose SMALL phase
alone used 3.62M tokens, 3.6x a 1M cap, by itself. That would leave
RouteLLM with zero real LARGE-model evidence and silently make every
routing decision default to SMALL, defeating the whole point of the
router. Fixed by giving each phase its own independent half of
`max_tokens` rather than one pool either phase can exhaust.
"""

from __future__ import annotations

from scripts.baselines_routellm import routellm_offline


class _FakeProblem:
    def __init__(self, problem_id: str):
        self.problem_id = problem_id
        self.prompt = f"prompt for {problem_id}"
        self.signature = ""
        self.dataset = "livecodebench"


def _fixed_cost_evaluate_func(cost_per_call: int):
    def _fn(problem, config, n_eval):
        # (pass_at_1, tokens, calls, runtime_s)
        return (0.0, cost_per_call, 1, 0.1)
    return _fn


def _embed(problem):
    return [0.0, 0.0]


def test_routellm_offline_respects_max_tokens_cap():
    problems = [_FakeProblem(f"p{i}") for i in range(20)]
    cost_per_call = 1000

    _, uncapped_meta = routellm_offline(
        problems=problems,
        small_model_id="small",
        large_model_id="large",
        embedding_func=_embed,
        evaluate_func=_fixed_cost_evaluate_func(cost_per_call),
        large_evaluate_func=_fixed_cost_evaluate_func(cost_per_call),
        n_samples=1,
        max_tokens=0,
    )
    # Unlimited: exactly 2 * len(problems) calls, no cap applied.
    assert uncapped_meta["n_eval_calls"] == 2 * len(problems)
    assert uncapped_meta["offline_tokens"] == 2 * len(problems) * cost_per_call

    max_tokens = 5000  # enough for ~5 calls total, nowhere near 2*20*1000=40000
    _, capped_meta = routellm_offline(
        problems=problems,
        small_model_id="small",
        large_model_id="large",
        embedding_func=_embed,
        evaluate_func=_fixed_cost_evaluate_func(cost_per_call),
        large_evaluate_func=_fixed_cost_evaluate_func(cost_per_call),
        n_samples=1,
        max_tokens=max_tokens,
    )
    assert capped_meta["offline_tokens"] <= max_tokens + 2 * cost_per_call, (
        "offline_tokens should stop within ~one call's cost of the cap per "
        "phase, not blow past it by 8x like the uncapped run "
        f"({capped_meta['offline_tokens']})"
    )
    assert capped_meta["n_eval_calls"] < uncapped_meta["n_eval_calls"], (
        "a real budget cap must actually reduce the number of eval calls made"
    )
    assert capped_meta["max_tokens"] == max_tokens


def test_routellm_offline_splits_budget_across_both_phases():
    """Test routellm offline splits budget across both phases."""
    problems = [_FakeProblem(f"p{i}") for i in range(20)]
    # SMALL costs far more per call than LARGE -- with a single shared
    # counter, SMALL alone would burn through the entire budget before
    # LARGE ever got a single real call.
    max_tokens = 2000

    _, meta = routellm_offline(
        problems=problems,
        small_model_id="small",
        large_model_id="large",
        embedding_func=_embed,
        evaluate_func=_fixed_cost_evaluate_func(500),
        large_evaluate_func=_fixed_cost_evaluate_func(50),
        n_samples=1,
        max_tokens=max_tokens,
    )

    assert meta["small_budget"] == max_tokens // 2
    assert meta["large_budget"] == max_tokens - max_tokens // 2
    assert meta["small_tokens_used"] <= meta["small_budget"] + 500, (
        "SMALL phase must stop within one call's cost of its own half, "
        "not the full budget"
    )
    assert meta["large_tokens_used"] > 0, (
        "LARGE phase must get real budget and make real calls -- it must "
        "never be starved down to zero just because SMALL used more"
    )
