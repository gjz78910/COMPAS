"""Smoke test: COMPAS's full pipeline (model probe model selection -> phase-2 search
dispatch -> the real vendored GEPA engine -> metadata persistence) runs
end-to-end on a tiny synthetic problem set, with no API keys or network
access. `gepa.core.adapter` (lightweight, no LLM calls) runs for real via
the vendored copy under src/third_party/gepa/; only the expensive
`gepa.api.optimize()` reflective-search loop (which needs a real
reflection-LLM backend) is monkeypatched with a deterministic stand-in.
Everything else in the chain — COMPAS's own Stage 1 probe, grouping, and
run_compas_phase2_search dispatch logic — runs for real.
"""
import json
import tempfile
from types import SimpleNamespace

import pytest

import src.compas_offline_runner as runner
import src.compas_phase2 as compas_phase2  # noqa: F401 — import puts vendored gepa/ on sys.path
from src.data import CodeProblem

pytestmark = pytest.mark.smoke


def _make_problem(problem_id: str, difficulty: str) -> CodeProblem:
    return CodeProblem(
        problem_id=problem_id,
        dataset="livecodebench",
        split="smoke",
        prompt="q",
        signature="sig",
        entry_point="f",
        test_code="t",
        difficulty=difficulty,
        test_type="functional",
        starter_code="def solve():\n    pass",
    )


def _install_fake_gepa_optimize(monkeypatch):
    """Monkeypatch the real gepa.api.optimize (deterministic stand-in for
    the reflective-search loop, which otherwise needs a real reflection-LLM
    backend) while leaving the rest of the vendored gepa package real."""
    import gepa.api as real_gepa_api

    def fake_optimize(**kwargs):
        seed = kwargs["seed_candidate"]
        return SimpleNamespace(
            candidates=[seed],
            val_aggregate_scores=[1.0],
            num_candidates=1,
        )

    monkeypatch.setattr(real_gepa_api, "optimize", fake_optimize)


def test_compas_pipeline_runs_end_to_end_and_persists_metadata(monkeypatch):
    _install_fake_gepa_optimize(monkeypatch)

    train_problems = [
        _make_problem("easy_0", "Easy"),
        _make_problem("easy_1", "Easy"),
        _make_problem("medium_0", "Medium"),
    ]

    def fake_evaluate_func(problem, config, n_samples):
        # (pass_at_1, n_passed, n_total, time_s, error) — matches the shape
        # src/evaluator.py's create_evaluator normally returns.
        return 1.0, n_samples, n_samples, 0.01, ""

    monkeypatch.setattr(runner, "load_mbpp_few_shot_examples", lambda n=3: [])
    monkeypatch.setattr(runner, "get_dataset", lambda: SimpleNamespace())
    monkeypatch.setattr(runner, "create_evaluator", lambda **kwargs: fake_evaluate_func)
    monkeypatch.setattr("src.config.assert_v3_model_valid", lambda model_id: None)

    with tempfile.TemporaryDirectory() as tmpdir:
        pareto, metadata = runner.run_compas_search(
            train_problems=train_problems,
            model_pool=["model-a"],
            n_samples=1,
            output_dir=tmpdir,
            seed=1,
            max_tokens=1000,
            stage1_budget_share=0.1,
            experiment_name="smoke",
            problem_type="functional",
            backend=None,
        )

        with open(f"{tmpdir}/metadata.json", encoding="utf-8") as fh:
            saved_metadata = json.load(fh)

        assert isinstance(pareto, dict)
        assert "problem_assignments" in saved_metadata
        for problem in train_problems:
            assert problem.problem_id in saved_metadata["problem_assignments"]
        assert metadata == saved_metadata


def test_joint_model_control_retains_an_evaluated_model_per_group(monkeypatch, tmp_path):
    from dataclasses import replace
    from collections import Counter

    _install_fake_gepa_optimize(monkeypatch)
    monkeypatch.setattr(runner, "load_mbpp_few_shot_examples", lambda n=3: [])
    monkeypatch.setattr(runner, "get_dataset", lambda: SimpleNamespace())
    groups = [
        replace(_make_problem(f"{difficulty}_{interface}", difficulty),
                test_type=interface, starter_code="def solve():" if interface == "functional" else None)
        for difficulty in ("Easy", "Medium", "Hard")
        for interface in ("functional", "stdin")
    ]
    pool = ["deepseek-v4-flash", "deepseek-v4-pro"]
    calls = Counter()

    def evaluate_with(model):
        def evaluate(problem, config, n):
            assert model == config.model_id
            calls[model] += 1
            return 1.0, 100, n, 0.01, ""
        return evaluate

    _, metadata = runner.run_compas_search(
        train_problems=groups, model_pool=pool, max_tokens=600,
        output_dir=str(tmp_path), joint_model_search=True,
        evaluate_func_map={model: evaluate_with(model) for model in pool},
    )
    initial = json.loads((tmp_path / "joint_initialization.json").read_text())
    fronts = json.loads((tmp_path / "pareto_fronts.json").read_text())
    assert calls == {model: 3 for model in pool}
    assert metadata["phase1"]["stage1_tokens_used"] == 0
    assert len(fronts) == len(initial["groups"]) == 6
    for group, rows in fronts.items():
        assert rows[0]["config_id"] == initial["groups"][group]["config_id"]

    candidate = compas_phase2.CompasPhase2Candidate(
        prompt=compas_phase2.CompasPhase2Prompt(instruction="Return Python code."),
        temperature=0.0, top_p=0.75, model_id=pool[1],
    )
    assert candidate.to_pipeline_config(pool[0]).model_id == pool[1]
