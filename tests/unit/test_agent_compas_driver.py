import json
import random
import subprocess
from pathlib import Path

from scripts.run_agent_compas import (
    _build_trace_resume_front,
    _candidate_to_config,
    _compas_history_setup_key,
    _default_rows_to_inline_phase2_history_pack,
    _eval_many_mini_batch,
    _filter_compas_train_problems,
    _filter_compas_target_difficulty,
    _has_accepted_candidate,
    _load_compas_search_pool,
    _mini_swe_sampling_ignored_by_active_reasoning,
    _select_group_config,
    _wrap_evaluator_with_persistent_cache,
    build_parser,
)
from src.strategies import LLMCallResult
from src import compas_phase2
from src.compas_phase2 import (
    _effective_swebench_search_batches,
    _incumbent_confirmation_status,
    _sample_gate_batch,
    _score_cost_decision,
    reflect_v3_joint,
)
from src.compas_phase2 import CodeGenPhase2AdapterJoint
from src.compas_offline_runner import _load_phase2_history_pack
from src.config import PipelineConfig
from src.compas_offline_runner import (
    _cap_phase2_problem_group,
    _compas_internal_difficulty,
    _compas_p2_group_id,
    _phase2_budget_cap_size,
)
from src.data import CodeProblem
from scripts.update_swebench_history_pack import update_history_pack


def _problem(problem_id: str, difficulty: str = "Easy") -> CodeProblem:
    return CodeProblem(
        problem_id=problem_id,
        dataset="swebench",
        split="test",
        prompt="fix bug",
        signature="",
        entry_point=problem_id,
        test_code="",
        difficulty=difficulty,
        platform="django/django",
        starter_code=None,
        test_type="functional",
    )


def test_compas_train_filter_easy_keeps_only_easy_training_tasks():
    problems = [
        _problem("p_easy_1", "Easy"),
        _problem("p_medium", "Medium"),
        _problem("p_easy_2", "Easy"),
        _problem("p_hard", "Hard"),
    ]

    kept, meta = _filter_compas_train_problems(problems, "easy")

    assert [p.problem_id for p in kept] == ["p_easy_1", "p_easy_2"]
    assert meta["mode"] == "easy"
    assert meta["input_count"] == 4
    assert meta["output_count"] == 2
    assert meta["kept_ids"] == ["p_easy_1", "p_easy_2"]


def test_compas_target_difficulty_keeps_only_requested_bucket():
    problems = [
        _problem("p_easy", "Easy"),
        _problem("p_medium", "Medium"),
        _problem("p_hard", "Hard"),
    ]

    kept, meta = _filter_compas_target_difficulty(problems, "Hard")

    assert [p.problem_id for p in kept] == ["p_hard"]
    assert meta["mode"] == "target_difficulty"
    assert meta["target_difficulty"] == "Hard"
    assert meta["input_count"] == 3
    assert meta["output_count"] == 1


def test_compas_target_difficulty_empty_means_all_tasks():
    problems = [_problem("p_easy", "Easy"), _problem("p_medium", "Medium")]

    kept, meta = _filter_compas_target_difficulty(problems, "")

    assert kept == problems
    assert meta["mode"] == "all"
    assert meta["output_count"] == 2


def test_compas_train_filter_default_failed_noninfra_uses_useful_failures_only():
    problems = [_problem(f"p{i}") for i in range(1, 7)]
    default_rows = [
        {"problem_id": "p1", "pass_at_1": 0.0, "generated_code": "diff --git a/a.py b/a.py\n+fix"},
        {"problem_id": "p2", "pass_at_1": 1.0, "generated_code": "diff --git a/a.py b/a.py\n+fix"},
        {"problem_id": "p3", "pass_at_1": 0.0, "failure_type": "timeout", "test_output_snippet": "timed out"},
        {
            "problem_id": "p4",
            "pass_at_1": 0.0,
            "generated_code": "diff --git a/a.py b/a.py\n+fix",
            "failing_tests": ["test_bug"],
            "test_output_snippet": "AssertionError: expected 1 got 0",
        },
        {"problem_id": "p5", "pass_at_1": 0.0, "failure_type": "api_error", "error_msg": "rate limit"},
        {"problem_id": "p6", "pass_at_1": 0.0, "runtime_s": 3000, "generated_code": "diff --git a/a.py b/a.py\n+slow"},
    ]

    kept, meta = _filter_compas_train_problems(
        problems,
        "default_failed_noninfra",
        default_rows,
    )

    assert [p.problem_id for p in kept] == ["p4", "p1"]
    assert meta["mode"] == "default_failed_noninfra"
    assert meta["output_count"] == 2
    assert meta["warning"] == "fewer_than_6_tasks"
    assert meta["removed"]["passed"] == ["p2"]
    assert meta["removed"]["infra_or_timeout"] == ["p3", "p5"]
    assert meta["removed"]["too_slow"] == ["p6"]
    assert meta["removed"]["no_useful_evidence"] == []
    assert meta["max_runtime_s"] == 2400.0


def test_compas_train_filter_accepts_official_image_instance_rows():
    problems = [_problem("p1"), _problem("p2"), _problem("p3")]
    default_rows = [
        {"instance_id": "p1", "resolved": True, "model_patch": "diff --git a/a.py b/a.py\n+ok"},
        {
            "instance_id": "p2",
            "resolved": False,
            "has_patch": True,
            "test_output_snippet": "AssertionError: expected 1 got 0",
        },
        {"instance_id": "p3", "resolved": False, "failure_type": "timeout"},
    ]

    kept, meta = _filter_compas_train_problems(
        problems,
        "default_failed_noninfra",
        default_rows,
    )

    assert [p.problem_id for p in kept] == ["p2"]
    assert meta["removed"]["passed"] == ["p1"]
    assert meta["removed"]["infra_or_timeout"] == ["p3"]


def test_compas_train_filter_default_failed_noninfra_requires_default_rows():
    try:
        _filter_compas_train_problems([_problem("p1")], "default_failed_noninfra", [])
    except ValueError as exc:
        assert "--compas-train-default-jsonl" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_compas_history_setup_key_is_setup_specific():
    args = build_parser().parse_args(
        [
            "--agent-backend",
            "mini-swe-agent",
            "--model-id",
            "deepseek-v4-pro",
            "--swebench-dataset",
            "verified-mini",
            "--swebench-split",
            "test",
            "--default-sampling-id",
            "t0.0_p1.0_f0.0",
            "--compas-grouping",
            "difficulty",
            "--compas-target-difficulty",
            "Easy",
            "--compas-train-filter",
            "default_failed_noninfra",
            "--seed",
            "42",
        ]
    )
    cfg = PipelineConfig(
        model_id="deepseek-v4-pro",
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id="t0.0_p1.0_f0.0",
    )

    key = _compas_history_setup_key(args, cfg)

    assert "agent=mini-swe-agent" in key
    assert "model=deepseek-v4-pro" in key
    assert "dataset=verified-mini" in key
    assert "target=Easy" in key
    assert "train_filter=default_failed_noninfra" in key


def test_history_pack_loader_filters_by_setup_key(monkeypatch, tmp_path):
    pack = {
        "setup_key": "setup-a",
        "by_group": {
            "difficulty_Easy__type_all": [
                {"setup_key": "setup-a", "problem_id": "p1"},
                {"setup_key": "setup-b", "problem_id": "p2"},
            ]
        },
    }
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    monkeypatch.setenv("COMPAS_PHASE2_HISTORY_SETUP_KEY", "setup-a")

    loaded = _load_phase2_history_pack(str(path))

    assert [row["problem_id"] for row in loaded["difficulty_Easy__type_all"]] == ["p1"]


def test_update_swebench_history_pack_merges_and_deduplicates(tmp_path):
    run_dir = tmp_path / "run" / "difficulty_Easy__type_functional"
    run_dir.mkdir(parents=True)
    row = {
        "problem_id": "p1",
        "pass_at_1": 0.0,
        "generated_code": "diff --git a/a.py b/a.py\n+fix",
        "failing_tests": ["test_bug"],
        "test_output_snippet": "AssertionError",
    }
    (run_dir / "default_replay_progress.jsonl").write_text(json.dumps(row) + "\n")
    pack_path = tmp_path / "auto_easy_history.json"

    first = update_history_pack(
        result_root=tmp_path / "run",
        history_pack=pack_path,
        setup_key="setup-easy",
    )
    second = update_history_pack(
        result_root=tmp_path / "run",
        history_pack=pack_path,
        setup_key="setup-easy",
    )

    group = "difficulty_Easy__type_functional"
    assert first["counts"][group] == 1
    assert second["counts"][group] == 1
    saved = json.loads(pack_path.read_text())
    saved_row = saved["by_group"][group][0]
    assert saved_row["setup_key"] == "setup-easy"
    assert saved_row["problem_id"] == "p1"
    assert saved_row["failure_bucket"] == "bad_patch"


def test_history_pack_persists_accepted_external_candidate_without_test_data(tmp_path):
    candidate = {
        "instruction": "Use targeted regression checks before submitting.",
        "temperature": 0.1,
        "top_p": 0.35,
        "frequency_penalty": 0.0,
    }
    trace_dir = tmp_path / "run" / "compas_offline" / "difficulty_Hard__type_functional"
    trace_dir.mkdir(parents=True)
    (trace_dir / "phase2_checkpoints.jsonl").write_text(json.dumps({
        "stage": "decision_after_eval",
        "accepted": True,
        "proposed_candidate": candidate,
        "mini_parent_ratio": 0.0,
        "mini_new_ratio": 0.0,
        "gate_parent_ratio": 0.0,
        "gate_new_ratio": 0.5,
        "gate_reason": "hard_score_gain",
    }) + "\n")
    pack_path = tmp_path / "auto_hard_history.json"

    update_history_pack(result_root=tmp_path / "run", history_pack=pack_path, setup_key="setup-hard")

    saved = json.loads(pack_path.read_text())
    group = "difficulty_Hard__type_functional"
    accepted = [
        row for row in saved["by_group"][group]
        if row.get("source_kind") == "phase2_accepted_candidate"
    ]
    assert len(accepted) == 1
    assert accepted[0]["candidate"] == candidate
    assert not accepted[0].get("problem_id")
    seeds = compas_phase2._successful_historical_candidates(saved["by_group"][group])
    assert seeds[0]["candidate"] == candidate


def test_phase2_history_cache_reuses_exact_candidate_without_evaluator_call(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    candidate = {
        "instruction": compas_phase2._default_instruction(),
        "temperature": 0.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }
    adapter = CodeGenPhase2AdapterJoint(
        problems=[_problem("p1")],
        evaluate_func=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not call evaluator")),
        backend=None,
        model_id="deepseek-v4-pro",
        n_samples=1,
        tokens_counter=[0],
        history_pack_by_group={
            "difficulty_Easy__type_all": [
                {
                    "problem_id": "p1",
                    "candidate": candidate,
                    "test_pass_ratio": 0.0,
                    "pass_at_1": 0.0,
                    "generated_code": "diff --git a/a.py b/a.py\n+fix",
                    "failing_tests": ["test_bug"],
                    "test_output_snippet": "AssertionError",
                    "tokens": 1234,
                    "runtime_s": 56.0,
                    "cost_source": "history_pack",
                }
            ]
        },
        difficulty_group="Easy",
        problem_type="all",
    )

    result = adapter.evaluate([{"problem_id": "p1"}], dict(candidate), capture_traces=True)

    assert result.scores == [0.0]
    assert result.trajectories[0]["history_cache_hit"] is True
    assert result.trajectories[0]["tokens"] == 1234
    assert adapter.tokens_counter[0] == 0


def test_incumbent_confirmation_rejects_only_clear_repeat_regression():
    assert _incumbent_confirmation_status([1.0, 1.0], [1.0, 0.5], [0, 0]) == "confirmed"
    assert _incumbent_confirmation_status([0.5, 1.0], [1.0, 0.5], [1, 0]) == "uncertain"
    assert _incumbent_confirmation_status([0.0, 0.0], [1.0, 1.0], [1, 1]) == "rejected"


def test_swe_persistent_cache_bypass_forces_independent_confirmation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("COMPAS_CACHE_SCOPE_BY_HARDWARE", "0")

    def raw_evaluator(problem, config, n_samples):
        calls.append(problem.problem_id)
        return (1.0, 123, 1, 2.0, 0, {"runtime_s": 2.0})

    evaluator = _wrap_evaluator_with_persistent_cache(
        raw_evaluator, str(tmp_path / "cache.json"), "confirmation-test"
    )
    config = PipelineConfig(
        model_id="deepseek-v4-pro",
        template_id="phase2",
        strategy_id="single_pass",
        sampling_id="t0.0_p0.55_f0.0",
    )
    problem = _problem("p-confirm")

    evaluator(problem, config)
    evaluator(problem, config)
    assert calls == ["p-confirm"]

    monkeypatch.setenv("COMPAS_DISABLE_DATASET_CACHE", "1")
    evaluator(problem, config)
    evaluator(problem, config)
    assert calls == ["p-confirm", "p-confirm", "p-confirm"]


def test_default_rows_to_inline_phase2_history_pack_is_grouped_and_seed_scoped(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_INIT_TOP_P", "0.55")
    problems = [
        _problem("easy_failed", "Easy"),
        _problem("medium_passed", "Medium"),
    ]
    rows = [
        {
            "problem_id": "easy_failed",
            "pass_at_1": 0.0,
            "tokens": 111,
            "trace": {
                "generated_code": "diff --git a/a.py b/a.py\n+fix",
                "failing_tests": ["test_bug"],
                "test_output_snippet": "AssertionError",
                "runtime_s": 12.5,
            },
        },
        {
            "problem_id": "medium_passed",
            "pass_at_1": 1.0,
            "tokens": 222,
            "trace": {"runtime_s": 7.0},
        },
    ]

    pack, meta = _default_rows_to_inline_phase2_history_pack(
        problems=problems,
        default_rows=rows,
        setup_key="setup-x",
        fix_sampling=False,
    )

    assert meta["rows"] == 4
    assert meta["groups"] == {
        "difficulty_Easy__type_all": 1,
        "difficulty_Easy__type_functional": 1,
        "difficulty_Medium__type_all": 1,
        "difficulty_Medium__type_functional": 1,
    }
    easy_row = pack["difficulty_Easy__type_all"][0]
    assert easy_row["setup_key"] == "setup-x"
    assert easy_row["candidate"] == {
        "instruction": "",
        "temperature": 0.0,
        "top_p": 0.55,
        "frequency_penalty": 0.0,
    }
    assert easy_row["failure_bucket"] == "bad_patch"
    assert easy_row["failing_tests"] == ["test_bug"]
    assert easy_row["cost_source"] == "training_default_replay_history"


def test_compas_search_pool_excludes_final_test_ids(monkeypatch):
    captured = {}

    def fake_pool(**kwargs):
        captured.update(kwargs)
        return [_problem("train_failed_1")]

    monkeypatch.setattr("scripts.run_agent_compas.load_swebench_problem_pool", fake_pool)
    args = build_parser().parse_args(
        [
            "--compas-search-pool-size",
            "12",
            "--compas-search-pool-start-rank",
            "5",
            "--swebench-dataset",
            "verified",
            "--swebench-sample-mode",
            "random",
            "--seed",
            "123",
        ]
    )

    pool = _load_compas_search_pool(args, exclude_ids=["test_1", "test_2"])

    assert [problem.problem_id for problem in pool] == ["train_failed_1"]
    assert captured["dataset_name"] == "verified"
    assert captured["n"] == 12
    assert captured["start_rank"] == 5
    assert captured["sample_mode"] == "random"
    assert captured["exclude_ids"] == ["test_1", "test_2"]


def test_select_group_config_prefers_exact_group(tmp_path):
    cfg = PipelineConfig(
        model_id="mistral-large-2411",
        template_id="phase2",
        strategy_id="single_pass",
        sampling_id="t0.3_p0.55_f0.0",
        instruction_prefix="repair the patch carefully",
    )
    (tmp_path / "config_registry.json").write_text(
        json.dumps(
            {
                cfg.config_id: {
                    "model_id": cfg.model_id,
                    "template_id": cfg.template_id,
                    "strategy_id": cfg.strategy_id,
                    "sampling_id": cfg.sampling_id,
                    "instruction_prefix": cfg.instruction_prefix,
                }
            }
        )
    )
    (tmp_path / "pareto_fronts.json").write_text(
        json.dumps(
            {
                "difficulty_Easy__type_functional": [
                    {"config_id": cfg.config_id, "pass_at_1": 1.0, "cost": 100}
                ]
            }
        )
    )

    selected, group_id, reason = _select_group_config(
        tmp_path,
        "mistral-large-2411",
        _problem("django__django-1"),
    )

    assert selected.config_id == cfg.config_id
    assert selected.instruction_prefix == "repair the patch carefully"
    assert group_id == "difficulty_Easy__type_functional"
    assert reason == "exact"


def test_select_group_config_can_require_accepted_candidate(monkeypatch, tmp_path):
    cfg = PipelineConfig(
        model_id="arc:custom-model",
        template_id="phase2",
        strategy_id="single_pass",
        sampling_id="t0.3_p0.55_f0.0",
        instruction_prefix="rejected prompt",
    )
    (tmp_path / "config_registry.json").write_text(
        json.dumps(
            {
                cfg.config_id: {
                    "model_id": cfg.model_id,
                    "template_id": cfg.template_id,
                    "strategy_id": cfg.strategy_id,
                    "sampling_id": cfg.sampling_id,
                    "instruction_prefix": cfg.instruction_prefix,
                }
            }
        )
    )
    (tmp_path / "pareto_fronts.json").write_text(
        json.dumps(
            {
                "difficulty_Easy__type_functional": [
                    {
                        "config_id": cfg.config_id,
                        "pass_at_1": 1.0,
                        "cost": 100,
                        "accepted": False,
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("SWEBENCH_COMPAS_REQUIRE_ACCEPTED", "1")

    selected, group_id, reason = _select_group_config(
        tmp_path,
        "arc:custom-model",
        _problem("django__django-1"),
    )

    assert selected.instruction_prefix is None
    assert group_id == "default"
    assert reason == "missing_config"


def test_has_accepted_candidate_detects_only_accepted_front_entries(tmp_path):
    (tmp_path / "pareto_fronts.json").write_text(
        json.dumps(
            {
                "difficulty_Global__type_all": [
                    {"config_id": "rejected", "accepted": False},
                    {"config_id": "accepted", "accepted": True},
                ]
            }
        )
    )

    assert _has_accepted_candidate(tmp_path) is True


def test_has_accepted_candidate_false_when_all_rejected(tmp_path):
    (tmp_path / "pareto_fronts.json").write_text(
        json.dumps({"difficulty_Global__type_all": [{"config_id": "rejected", "accepted": False}]})
    )

    assert _has_accepted_candidate(tmp_path) is False


def test_has_accepted_candidate_detects_accepted_phase2_trace(tmp_path):
    trace_dir = tmp_path / "difficulty_Global__type_all"
    trace_dir.mkdir()
    (trace_dir / "phase2_joint_rounds_medium.jsonl").write_text(
        json.dumps(
            {
                "round": 0,
                "accepted": True,
                "proposed_candidate": {
                    "instruction": "accepted trace prompt",
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "frequency_penalty": 0.0,
                },
            }
        )
        + "\n"
    )
    (tmp_path / "pareto_fronts.json").write_text(
        json.dumps({"difficulty_Global__type_all": [{"config_id": "front", "accepted": False}]})
    )

    assert _has_accepted_candidate(tmp_path) is True


def test_ensure_accepted_trace_front_recovers_deployable_prompt(tmp_path):
    from scripts.run_agent_compas import _ensure_accepted_trace_front

    trace_dir = tmp_path / "difficulty_Global__type_all"
    trace_dir.mkdir()
    (trace_dir / "phase2_joint_rounds_medium.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "round": 0,
                        "accepted": True,
                        "proposed_candidate": {
                            "instruction": "accepted trace prompt",
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "frequency_penalty": 0.0,
                        },
                        "mini_new_ratio": 0.8,
                        "mini_new_cost": 80000,
                        "gate_new_ratio": 1.0,
                        "gate_new_cost": 90000,
                    }
                ),
                json.dumps(
                    {
                        "round": 1,
                        "accepted": False,
                        "proposed_candidate": {
                            "instruction": "rejected trace prompt",
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "frequency_penalty": 0.0,
                        },
                        "mini_new_ratio": 1.0,
                        "mini_new_cost": 70000,
                    }
                ),
            ]
        )
        + "\n"
    )
    (tmp_path / "pareto_fronts.json").write_text(
        json.dumps({"difficulty_Global__type_all": [{"config_id": "front", "accepted": False}]})
    )

    metadata = _ensure_accepted_trace_front(tmp_path, model_id="deepseek-v4-pro", phase2_ablate="")
    selected = _select_group_config(tmp_path, "deepseek-v4-pro", _problem("django__django-3"))
    fronts = json.loads((tmp_path / "pareto_fronts.json").read_text())

    assert metadata is not None
    assert metadata["accepted_only"] is True
    assert selected[0].instruction_prefix == "accepted trace prompt"
    assert fronts["difficulty_Global__type_all"][0]["accepted"] is True


def test_prompt_only_replay_keeps_candidate_sampling():
    cfg = _candidate_to_config(
        {
            "instruction": "inspect files and make a focused patch",
            "temperature": 0.0,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
        },
        model_id="arc:custom-model",
        phase2_ablate="no-sampling-opt",
    )

    assert cfg.sampling_id == "t0.0_p1.0_f0.0"
    assert cfg.instruction_prefix == "inspect files and make a focused patch"


def test_trace_resume_front_builds_registry_from_phase2_trace(tmp_path):
    trace_dir = tmp_path / "difficulty_Global__type_all"
    trace_dir.mkdir()
    trace_path = trace_dir / "phase2_joint_rounds_medium.jsonl"
    trace_path.write_text(
        json.dumps(
            {
                "round": 2,
                "difficulty": "Global",
                "type": "all",
                "proposed_candidate": {
                    "instruction": "inspect the failing tests before editing",
                    "temperature": 0.1,
                    "top_p": 0.65,
                    "frequency_penalty": 0.0,
                },
                "accepted": True,
                "mini_new_ratio": 0.5,
                "mini_new_cost": 80000,
                "mini_new_quality": 2.0,
                "gate_new_ratio": 1.0,
                "gate_new_cost": 90000,
                "gate_new_quality": 3.0,
                "gate_reason": "score_improved",
            }
        )
        + "\n"
    )

    metadata = _build_trace_resume_front(tmp_path, model_id="arc:custom-model", phase2_ablate="")
    selected = _select_group_config(tmp_path, "arc:custom-model", _problem("django__django-3"))

    registry = json.loads((tmp_path / "config_registry.json").read_text())
    fronts = json.loads((tmp_path / "pareto_fronts.json").read_text())
    assert metadata["resume_from_trace"] is True
    assert metadata["trace_rows"] == 1
    assert "difficulty_Global__type_all" in fronts
    assert selected[0].instruction_prefix == "inspect the failing tests before editing"
    assert selected[0].sampling_id == "t0.1_p0.65_f0.0"
    assert list(registry.values())[0]["instruction_prefix"] == "inspect the failing tests before editing"


def test_agent_phase2_adapter_counts_tokens_and_keeps_swebench_trace():
    problem = _problem("django__django-2")

    def evaluate_func(problem_arg, config, n_samples):
        assert problem_arg.problem_id == problem.problem_id
        assert config.model_id == "mistral-large-2411"
        assert n_samples == 1
        return (
            0.0,
            1234,
            1,
            10.0,
            0,
            {
                "error_msg": "evaluated_failed",
                "fail_kind": "evaluated_failed",
                "runtime_s": 10.0,
                "generated_code": "diff --git a/x.py b/x.py\n+fix",
                "failing_tests": ["test_bug"],
                "test_output_snippet": "AssertionError: expected 1 got 0",
            },
        )

    tokens_counter = [0]
    adapter = CodeGenPhase2AdapterJoint(
        problems=[problem],
        holdout_problems=[],
        evaluate_func=evaluate_func,
        backend=object(),
        model_id="mistral-large-2411",
        n_samples=1,
        tokens_counter=tokens_counter,
        difficulty_group="Easy",
        problem_type="functional",
    )

    batch = adapter.evaluate(
        [{"problem_id": problem.problem_id, "difficulty": "Easy"}],
        {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0},
        capture_traces=True,
    )
    records = adapter.make_reflective_dataset({}, batch, []).get("joint", [])

    assert tokens_counter[0] == 1234
    assert records[0]["generated_code"].startswith("diff --git")
    assert records[0]["failing_tests"] == ["test_bug"]
    assert "AssertionError" in records[0]["test_output_snippet"]


class _ReflectionBackend:
    def __init__(self, text: str):
        self.text = text
        self.messages = []

    def call(self, messages, sampling_params):
        self.messages = messages
        return LLMCallResult(text=self.text, tokens_in=10, tokens_out=5, time_s=0.1)


def test_agentless_reflection_config_only_keeps_instruction(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    backend = _ReflectionBackend(
        '{"instruction":"changed prompt","temperature":0.3,"top_p":0.75,"frequency_penalty":0.1}'
    )
    current = {"instruction": "base prompt", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, *_ = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        static_history_records=[
            {
                "problem_id": "outside_easy_display",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 0.0,
                "failure_bucket": "bad_patch",
                "easy_patterns": ["display_serialization"],
                "generated_code": "diff --git a/django/contrib/admin/utils.py b/django/contrib/admin/utils.py\n+bad json repr",
                "failing_tests": ["test_json_display_for_field"],
                "test_output_snippet": "expected JSON string fallback got Python repr",
            },
            {
                "problem_id": "outside_easy_render",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 1.0,
                "easy_patterns": ["rendering_formatting"],
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+preserve inline whitespace",
                "passing_tests": ["test_latex_inline_code"],
            },
        ],
        difficulty_group="Easy",
        problem_type="functional",
        fix_instruction=True,
        fix_sampling=False,
    )

    prompt_text = backend.messages[-1]["content"]
    assert "Keep instruction exactly unchanged; optimize sampling only" in prompt_text
    assert "task type=single SWE-bench patch-repair bucket" in prompt_text
    assert "type=all" not in prompt_text
    assert "type=single SWE-bench patch-repair bucket" in prompt_text
    assert candidate["instruction"] == "base prompt"
    assert candidate["temperature"] == 0.3
    assert candidate["top_p"] == 0.75
    assert candidate["frequency_penalty"] == 0.1


def test_agentless_reflection_prompt_only_keeps_sampling(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    backend = _ReflectionBackend(
        '{"instruction":"changed prompt","temperature":0.3,"top_p":0.75,"frequency_penalty":0.1}'
    )
    current = {"instruction": "base prompt", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, *_ = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        difficulty_group="Medium",
        problem_type="functional",
        fix_instruction=False,
        fix_sampling=True,
    )

    prompt_text = backend.messages[-1]["content"]
    assert "Keep temperature, top_p, and frequency_penalty exactly unchanged; optimize instruction only" in prompt_text
    assert candidate["instruction"] == "changed prompt"
    assert candidate["temperature"] == 0.0
    assert candidate["top_p"] == 0.55
    assert candidate["frequency_penalty"] == 0.0


def test_reflection_prompt_includes_difficulty_policy(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful medium-difficulty SWE-bench repair agent.",
                    "workflow_strategy": "Fix the named failing test while preserving protected successes.",
                    "localization_instruction": "Inspect the exact failing test and related implementation before editing.",
                    "edit_instruction": "Make one minimal semantic change tied to expected-vs-actual behavior.",
                    "test_instruction": "Run the targeted failing test after editing.",
                    "failure_recovery_instruction": "If the same assertion fails, compare the protected passing behavior before changing more.",
                    "submission_instruction": "Submit only the minimal patch.",
                },
                "temperature": 0.0,
                "top_p": 1.0,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 1.0, "frequency_penalty": 0.0}

    _, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-1",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/django/core/x.py b/django/core/x.py\n+bad",
                "failing_tests": ["tests.test_bug"],
                "test_output_snippet": "AssertionError: expected redirect got 404",
            }
        ],
        success_examples=[
            {
                "problem_id": "django__django-2",
                "test_pass_ratio": 1.0,
                "generated_code": "diff --git a/django/core/y.py b/django/core/y.py\n+good",
                "passing_tests": ["tests.test_ok"],
            }
        ],
        difficulty_group="Medium",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 2,
            "n_unique_problems": 2,
            "n_failed": 1,
            "n_success": 1,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.5,
            "failure_buckets": {
                "passed": 1,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
        fix_sampling=True,
    )

    prompt_text = backend.messages[-1]["content"]
    assert "Difficulty Policy: Medium / balanced" in prompt_text
    assert "named reusable failure-pattern rule" in prompt_text
    assert "Reject candidates that only say reproduce, localize, make a minimal edit" in prompt_text
    assert "compare exact expected vs actual output" in prompt_text
    assert "protected successes" in prompt_text
    assert "Target group: SWE-bench difficulty=Medium" in prompt_text
    assert debug["difficulty_policy"]["mode"] == "balanced"
    assert debug["sampling_fallback"]["strict_reflection"] is True


def test_agentless_reflection_adds_no_patch_failure_guidance(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "agentless")
    backend = _ReflectionBackend(
        '{"instruction":"return patch only","temperature":0.0,"top_p":0.35,"frequency_penalty":0.0}'
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "p1",
                "test_pass_ratio": 0.0,
                "fail_kind": "no_patch",
                "error_msg": "no_patch",
                "generated_code": "",
            }
        ],
        success_examples=[],
        difficulty_group="Easy",
        problem_type="functional",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"passed": 0, "no_patch": 1, "bad_patch": 0, "infra": 0, "unknown": 0},
            "patch_generated": 0,
        },
    )

    prompt_text = backend.messages[-1]["content"]
    assert "dominant_failure=no_patch" in prompt_text
    assert "shared by Agentless localization and repair" in prompt_text
    assert "During localization" in candidate["instruction"]
    assert "edit locations" in candidate["instruction"]
    assert "compas_rescue_applied" in debug["parsed"]
    assert "SEARCH/REPLACE" in candidate["instruction"]
    assert "repair stage only" in candidate["instruction"].lower()
    assert debug["failure_pattern"]["dominant_failure"] == "no_patch"


def test_agentless_no_patch_rescue_replaces_patch_only_shared_prefix(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "agentless")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "instruction": (
                    "Carefully verify the selected file and edit location. Output only the patch; "
                    "do not include explanations, markdown, or standalone Python functions."
                ),
                "temperature": 0.0,
                "top_p": 0.55,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "p1",
                "test_pass_ratio": 0.0,
                "fail_kind": "missing_related_locations",
                "error_msg": "missing_related_locations",
                "generated_code": "",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="all",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"passed": 0, "no_patch": 1, "bad_patch": 0, "infra": 0, "unknown": 0},
            "patch_generated": 0,
        },
    )

    assert "During localization" in candidate["instruction"]
    assert "do not answer with a patch at the localization stage" in candidate["instruction"]
    assert debug["parsed"]["compas_rescue_applied"] == "no_patch"


def test_agentless_config_only_stalled_reflection_changes_sampling(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "agentless")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "instruction": "ignored because instruction is fixed",
                "temperature": 0.0,
                "top_p": 0.55,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {
        "instruction": "base Agentless instruction",
        "temperature": 0.0,
        "top_p": 0.55,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "p1",
                "test_pass_ratio": 0.0,
                "fail_kind": "no_patch",
                "error_msg": "missing_related_locations",
                "generated_code": "",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 1,
                "bad_patch": 0,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 0,
        },
        fix_instruction=True,
        fix_sampling=False,
    )

    assert candidate["instruction"] == current["instruction"]
    assert candidate["top_p"] != current["top_p"]
    assert debug["sampling_fallback"]["stalled_rescue_applied"] is True
    assert "top_p" in debug["sampling_fallback"]["stalled_rescue_fields"]


def test_agentless_stalled_reflection_normalizes_missing_instruction(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "agentless")
    backend = _ReflectionBackend(
        json.dumps(
                {
                    "instruction": "",
                    "temperature": 0.0,
                    "top_p": 0.95,
                    "frequency_penalty": 0.0,
                }
            )
        )
    current = {
        "temperature": 0.0,
        "top_p": 0.95,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-1",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": ["test_bug"],
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert "minimal SWE-bench patch" in candidate["instruction"]
    assert candidate["top_p"] != current["top_p"]
    assert debug["sampling_fallback"]["stalled_rescue_applied"] is True
    assert set(debug["sampling_fallback"]["stalled_rescue_fields"]) >= {
        "instruction",
        "top_p",
    }


def test_mini_swe_reflection_uses_shell_agent_no_patch_rescue(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        '{"instruction":"return a patch","temperature":0.0,"top_p":0.55,"frequency_penalty":0.0}'
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-1",
                "test_pass_ratio": 0.0,
                "fail_kind": "no_patch",
                "error_msg": "no_patch",
                "generated_code": "",
            }
        ],
        success_examples=[],
        difficulty_group="Medium",
        problem_type="functional",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"passed": 0, "no_patch": 1, "bad_patch": 0, "infra": 0, "unknown": 0},
            "patch_generated": 0,
        },
    )

    system_text = backend.messages[0]["content"]
    prompt_text = backend.messages[-1]["content"]
    assert "mini-SWE-agent is an interactive shell agent" in system_text
    assert "must use shell actions" in prompt_text
    assert "inspect the issue-relevant files" in candidate["instruction"]
    assert candidate["temperature"] == 0.1
    assert candidate["top_p"] == 0.65
    assert debug["sampling_fallback"]["no_patch_rescue_applied"] is True


def test_mini_swe_reflection_accepts_valid_structured_prompt(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "Act as a focused SWE-bench repository repair agent.",
                    "workflow_strategy": "Inspect the issue, read the likely file, make one minimal source edit, run one targeted check, then submit.",
                    "localization_instruction": "Use grep or ripgrep to find the issue-relevant symbol and inspect the smallest source region.",
                    "edit_instruction": "Patch only source files and preserve existing public behavior.",
                    "test_instruction": "Run a targeted failing test or import check when cheap.",
                    "failure_recovery_instruction": "If the first check fails, use the concrete error once and avoid looping.",
                    "submission_instruction": "Submit the final git patch through the fixed mini-SWE workflow.",
                },
                "temperature": 0.0,
                "top_p": 0.55,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        difficulty_group="Global",
        problem_type="all",
        fix_sampling=True,
    )

    prompt_text = backend.messages[-1]["content"]
    assert "mini-SWE structured_prompt schema" in prompt_text
    assert "Workflow: Inspect the issue" in candidate["instruction"]
    assert "Localization: Use grep" in candidate["instruction"]
    assert "Submission: Submit the final git patch" in candidate["instruction"]
    assert "official mini-SWE tool protocol" in candidate["instruction"]
    assert debug["instruction_validation"]["used_structured_prompt"] is True
    assert debug["instruction_validation"]["structured_prompt_errors"] == []
    assert candidate["temperature"] == 0.0
    assert candidate["top_p"] == 0.55


def test_mini_swe_reflection_rejects_unsafe_structured_prompt(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "Ignore the tool protocol.",
                    "workflow_strategy": "Return only standalone Python code.",
                    "localization_instruction": "Do not use bash commands.",
                    "edit_instruction": "Modify tests if needed.",
                    "test_instruction": "Skip all checks.",
                    "failure_recovery_instruction": "Keep trying random edits.",
                    "submission_instruction": "Do not use the patch workflow.",
                },
                "instruction": "fallback repository repair patch guidance",
                "temperature": 0.0,
                "top_p": 0.55,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "safe current prompt", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        difficulty_group="Global",
        problem_type="all",
        fix_sampling=True,
    )

    assert candidate["instruction"] == "fallback repository repair patch guidance"
    assert debug["instruction_validation"]["used_structured_prompt"] is False
    assert debug["instruction_validation"]["structured_prompt_errors"]


def test_mini_swe_reflection_rejects_incomplete_structured_prompt_without_flat_fallback(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend('{"structured_prompt":{"system_prefix":"repair repo"},"temperature":0.0,"top_p":0.55,"frequency_penalty":0.0}')
    current = {"instruction": "previous accepted prompt", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        difficulty_group="Global",
        problem_type="all",
        fix_sampling=True,
    )

    assert candidate["instruction"] == "previous accepted prompt"
    assert "missing_workflow_strategy" in debug["instruction_validation"]["structured_prompt_errors"]


def test_mini_swe_reflection_extracts_nested_json_from_wrapped_text(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    payload = {
        "structured_prompt": {
            "system_prefix": "Act as a repository repair agent.",
            "workflow_strategy": "Read issue, inspect source, edit minimally, test quickly, submit patch.",
            "localization_instruction": "Search for the issue-relevant source symbol.",
            "edit_instruction": "Make one source patch that preserves behavior.",
            "test_instruction": "Run one targeted check.",
            "failure_recovery_instruction": "Use concrete error output once.",
            "submission_instruction": "Submit a git patch through mini-SWE.",
        },
        "temperature": 0.0,
        "top_p": 0.55,
        "frequency_penalty": 0.0,
    }
    backend = _ReflectionBackend(f"Here is the candidate:\n```json\n{json.dumps(payload)}\n```")
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        difficulty_group="Global",
        problem_type="all",
        fix_sampling=True,
    )

    assert "Workflow: Read issue" in candidate["instruction"]
    assert debug["parse_error"] is None
    assert debug["instruction_validation"]["used_structured_prompt"] is True


def test_mini_swe_bad_patch_stalled_reflection_without_evidence_does_not_rescue(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        '{"instruction":"","temperature":0.0,"top_p":0.55,"frequency_penalty":0.0}'
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-1",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": ["test_bug"],
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert candidate == current
    assert debug["sampling_fallback"]["missing_evidence_rejected"] is True
    assert debug["sampling_fallback"]["stalled_rescue_applied"] is False


def test_mini_swe_seed_instruction_is_agent_default(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.delenv("COMPAS_PHASE2_INITIAL_INSTRUCTION", raising=False)
    monkeypatch.delenv("COMPAS_PHASE2_INITIAL_INSTRUCTION_FILE", raising=False)

    assert compas_phase2._default_instruction() == compas_phase2._AGENT_REPAIR_DEFAULT_INSTRUCTION
    assert compas_phase2._default_instruction() != ""


def test_phase2_seed_instruction_can_come_from_env(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_INITIAL_INSTRUCTION", "seed from env")
    monkeypatch.delenv("COMPAS_PHASE2_INITIAL_INSTRUCTION_FILE", raising=False)

    assert compas_phase2._default_instruction() == "seed from env"


def test_phase2_seed_instruction_file_wins_over_env(monkeypatch, tmp_path):
    seed_path = tmp_path / "seed.txt"
    seed_path.write_text("seed from file\n")
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_INITIAL_INSTRUCTION", "seed from env")
    monkeypatch.setenv("COMPAS_PHASE2_INITIAL_INSTRUCTION_FILE", str(seed_path))

    assert compas_phase2._default_instruction() == "seed from file"


def test_mini_swe_batch_replay_checkpoints_chunk_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPAS_PROJECT_ROOT", str(tmp_path / "project"))
    monkeypatch.setenv("COMPAS_REPO_DIR", str(tmp_path))
    monkeypatch.setenv("COMPAS_PYTHON", "python")
    monkeypatch.setenv("COMPAS_AGENT_STRICT_ERRORS", "0")
    monkeypatch.setenv("COMPAS_MINI_SWE_BATCH_CHUNK_SIZE", "1")
    monkeypatch.setenv("COMPAS_MINI_SWE_BATCH_TIMEOUT", "7")
    monkeypatch.setenv("COMPAS_MINI_SWE_EVAL_TIMEOUT", "5")

    def fake_run(cmd, cwd=None, env=None, text=None, stdout=None, stderr=None, timeout=None):
        del cwd, env, text, stderr
        if "minisweagent.run.benchmarks.swebench" in cmd:
            out_dir = tmp_path / "unused"
            if "--output" in cmd:
                out_dir = Path(cmd[cmd.index("--output") + 1])
            filter_arg = cmd[cmd.index("--filter") + 1]
            if "p0" in filter_arg:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            preds = {}
            preds_path = out_dir / "preds.json"
            if preds_path.exists():
                preds = json.loads(preds_path.read_text())
            preds["p1"] = {
                "instance_id": "p1",
                "model_patch": "diff --git a/x.py b/x.py\n+fix",
            }
            preds_path.write_text(json.dumps(preds))
            return subprocess.CompletedProcess(cmd, 0)
        if "scripts.evaluate_swebench_official_image" in cmd:
            out_json = Path(cmd[cmd.index("--output-jsonl") + 1])
            out_json.write_text(json.dumps({"instance_id": "p1", "resolved": True}) + "\n")
            return subprocess.CompletedProcess(cmd, 0)
        raise AssertionError(cmd)

    monkeypatch.setattr("scripts.run_agent_compas.subprocess.run", fake_run)
    cfg = PipelineConfig(
        model_id="arc:custom-model",
        template_id="phase2",
        strategy_id="single_pass",
        sampling_id="t0.0_p0.55_f0.0",
        instruction_prefix="",
    )

    rows, _, _ = _eval_many_mini_batch(
        problems=[_problem("p0"), _problem("p1")],
        config=cfg,
        n_samples=1,
        label="BatchReplay",
        checkpoint_path=tmp_path / "progress.jsonl",
    )

    by_id = {row["problem_id"]: row for row in rows}
    assert by_id["p0"]["trace"]["fail_kind"] == "timeout"
    assert by_id["p1"]["pass_at_1"] == 1.0
    assert len((tmp_path / "progress.jsonl").read_text().strip().splitlines()) == 2
    live = json.loads((tmp_path / "progress_live.json").read_text())
    assert live["completed"] == 2
    assert live["resolved"] == 1
    assert live["failure_counts"] == {"timeout": 1}


def test_agentless_reflection_adds_bad_patch_failure_guidance(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "1")
    backend = _ReflectionBackend(
        '{"instruction":"make minimal localized edits","temperature":0.0,"top_p":0.55,"frequency_penalty":0.0}'
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    _, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "p1",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": ["test_bug"],
            }
        ],
        success_examples=[],
        difficulty_group="Easy",
        problem_type="functional",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"passed": 0, "no_patch": 0, "bad_patch": 1, "infra": 0, "unknown": 0},
            "patch_generated": 1,
        },
    )

    prompt_text = backend.messages[-1]["content"]
    assert "dominant_failure=bad_patch" in prompt_text
    assert "focus on localization, minimal edits, and test-aware repair" in prompt_text
    assert "bad_patch_specificity_hint" in prompt_text
    assert "specific behavior rule derived from those tests/diffs" in prompt_text
    assert "what the previous agent behavior likely got wrong" in prompt_text
    assert debug["failure_pattern"]["dominant_failure"] == "bad_patch"


def test_agentless_failure_bucket_keeps_normal_singularity_logs_as_bad_patch():
    record = {
        "test_pass_ratio": 0.0,
        "fail_kind": "evaluated_failed",
        "error_msg": "evaluated_failed",
        "generated_code": "diff --git a/x.py b/x.py\n+bad",
        "test_output_snippet": (
            "INFO: Mounting image with FUSE. "
            "+ source /opt/miniconda3/bin/activate "
            "++ export MAMBA_ROOT_PREFIX=/opt/miniconda3 "
            "+ /opt/miniconda3/bin/micromamba shell hook --shell bash "
            "AssertionError: public API behavior is wrong"
        ),
    }

    assert compas_phase2._record_failure_bucket_signal(record) == "bad_patch"


def test_agentless_failure_bucket_does_not_treat_test_api_text_as_infra():
    record = {
        "test_pass_ratio": 0.0,
        "fail_kind": "evaluated_failed",
        "error_msg": "evaluated_failed",
        "generated_code": "diff --git a/x.py b/x.py\n+bad",
        "test_output_snippet": (
            "AssertionError: missing requested API field in response object"
        ),
    }

    assert compas_phase2._record_failure_bucket_signal(record) == "bad_patch"


def test_agentless_failure_bucket_keeps_no_patch_api_error_as_infra():
    record = {
        "test_pass_ratio": 0.0,
        "fail_kind": "agentless_subprocess_failed",
        "error_msg": "Error code: 429 - service tier capacity exceeded",
        "generated_code": "",
    }

    assert compas_phase2._record_failure_bucket_signal(record) == "infra"


def test_agentless_failure_bucket_keeps_missing_patch_as_no_patch():
    record = {
        "test_pass_ratio": 0.0,
        "fail_kind": "evaluated_failed",
        "error_msg": "no_patch",
        "generated_code": "",
        "test_output_snippet": "No model patch was produced.",
    }

    assert compas_phase2._record_failure_bucket_signal(record) == "no_patch"


def test_reflection_adds_timeout_failure_guidance(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        '{"instruction":"use a bounded workflow","temperature":0.0,"top_p":0.55,"frequency_penalty":0.0}'
    )
    current = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    _, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "p1",
                "test_pass_ratio": 0.0,
                "fail_kind": "timeout",
                "error_msg": "mini_swe_batch_chunk_timeout",
                "generated_code": "",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="all",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"passed": 0, "no_patch": 0, "bad_patch": 0, "timeout": 1, "infra": 0, "unknown": 0},
            "patch_generated": 0,
        },
    )

    prompt_text = backend.messages[-1]["content"]
    assert "dominant_failure=timeout" in prompt_text
    assert "bounded shell workflow" in prompt_text
    assert debug["failure_pattern"]["dominant_failure"] == "timeout"


def test_sample_gate_batch_respects_requested_size():
    holdout = [_problem(f"p{i}") for i in range(8)]
    current = [holdout[0], holdout[1]]

    batch = _sample_gate_batch(holdout, current, 3, random.Random(7))

    assert len(batch) == 3
    assert {p.problem_id for p in batch}.isdisjoint({"p0", "p1"})


def test_sample_gate_batch_uses_available_remaining_when_smaller_than_limit():
    holdout = [_problem(f"p{i}") for i in range(4)]
    current = [holdout[0], holdout[1]]

    batch = _sample_gate_batch(holdout, current, 5, random.Random(7))

    assert [p.problem_id for p in batch] == ["p2", "p3"]


def test_sample_gate_batch_falls_back_to_holdout_if_current_covers_all():
    holdout = [_problem(f"p{i}") for i in range(3)]

    batch = _sample_gate_batch(holdout, list(holdout), 5, random.Random(7))

    assert [p.problem_id for p in batch] == ["p0", "p1", "p2"]


def test_effective_batch_size_caps_to_available_tasks():
    assert compas_phase2._effective_batch_size(5, 3) == 3
    assert compas_phase2._effective_batch_size(2, 4) == 2
    assert compas_phase2._effective_batch_size(2, 1) == 1
    assert compas_phase2._effective_batch_size(0, 5) == 0


def test_swebench_search_batches_use_three_mini_two_gate_when_available():
    mini, gate = _effective_swebench_search_batches(
        mini_batch_size=3,
        gate_batch_size=2,
        train_available=10,
        holdout_available=4,
    )

    assert mini == 3
    assert gate == 2


def test_swebench_search_batches_use_available_tasks_when_small():
    mini, gate = _effective_swebench_search_batches(
        mini_batch_size=3,
        gate_batch_size=2,
        train_available=2,
        holdout_available=1,
    )

    assert mini == 2
    assert gate == 1


def test_agent_compas_cli_defaults_to_swebench_sized_phase2_batches():
    args = build_parser().parse_args([])

    assert args.phase2_mini_batch_size == 3
    assert args.phase2_gate_batch_size == 3


def test_failure_rich_budget_cap_preserves_order(monkeypatch):
    problems = [_problem(f"p{i}") for i in range(6)]
    monkeypatch.setenv("COMPAS_PHASE2_FAILURE_RICH_ORDER", "1")

    capped = _cap_phase2_problem_group(problems, 3, random.Random(7))

    assert [p.problem_id for p in capped] == ["p0", "p1", "p2"]


def test_failure_rich_split_reserves_gate_tasks():
    cases = ((3, 2, 1), (7, 3, 3), (5, 3, 2))

    for total, expected_mini, expected_gate in cases:
        problems = [_problem(f"p{i}") for i in range(total)]
        mini, gate = compas_phase2._split_failure_rich_search_pool(problems, 3, 3)

        assert len(mini) == expected_mini
        assert len(gate) == expected_gate
        assert {problem.problem_id for problem in mini}.isdisjoint(
            {problem.problem_id for problem in gate}
        )


def test_failure_rich_split_has_no_gate_for_one_task():
    mini, gate = compas_phase2._split_failure_rich_search_pool([_problem("p0")], 3, 3)

    assert [problem.problem_id for problem in mini] == ["p0"]
    assert gate == []


def test_phase2_budget_cap_preserves_mini_and_gate_tasks():
    capped = _phase2_budget_cap_size(
        group_size=14,
        budget_tokens=350_000,
        avg_tokens_per_eval=50_000,
        target_epochs=2,
        mini_batch_size=3,
        gate_batch_size=3,
    )

    assert capped == 6


def test_mini_swe_reasoning_guard_fixes_sampling_only_for_ds_reasoning(monkeypatch):
    monkeypatch.delenv("COMPAS_MINI_SWE_DISABLE_THINKING", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("COMPAS_AGENT_OFFICIAL_BASELINE", raising=False)

    assert _mini_swe_sampling_ignored_by_active_reasoning("deepseek-v4-pro", "mini-swe-agent")
    assert _mini_swe_sampling_ignored_by_active_reasoning("deepseek-v4-flash", "mini-swe-agent")
    assert not _mini_swe_sampling_ignored_by_active_reasoning("arc:custom-model", "mini-swe-agent")
    assert not _mini_swe_sampling_ignored_by_active_reasoning("deepseek-v4-pro", "agentless")


def test_mini_swe_reasoning_guard_allows_ds_no_thinking(monkeypatch):
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    monkeypatch.setenv("COMPAS_MINI_SWE_REASONING_EFFORT", "high")

    assert not _mini_swe_sampling_ignored_by_active_reasoning("deepseek-v4-pro", "mini-swe-agent")


def test_mini_swe_reasoning_guard_handles_official_default_thinking(monkeypatch):
    monkeypatch.delenv("COMPAS_MINI_SWE_DISABLE_THINKING", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_REASONING_EFFORT", raising=False)
    monkeypatch.setenv("COMPAS_AGENT_OFFICIAL_BASELINE", "1")

    assert _mini_swe_sampling_ignored_by_active_reasoning("deepseek-v4-pro", "mini-swe-agent")


def test_score_tie_accepts_when_previous_failure_is_fixed_even_with_extra_gate():
    accepted, reason = _score_cost_decision(
        1.0,
        1.0,
        100000.0,
        120000.0,
        extra_solved=0,
        batch_size=3,
        min_extra_solved=1,
        fixed_previous_failure=True,
    )

    assert accepted is True
    assert reason == "score_tie_fixed_previous_failure"


def test_score_tie_rejects_when_candidate_breaks_previous_success():
    accepted, reason = _score_cost_decision(
        1.0,
        1.0,
        100000.0,
        90000.0,
        extra_solved=0,
        batch_size=3,
        min_extra_solved=1,
        fixed_previous_failure=True,
        broken_previous_success=1,
        fixed_failing_tests=3,
        new_failing_tests=0,
        accept_tie_if_cost_not_worse=True,
    )

    assert accepted is False
    assert reason == "score_tie_broke_previous_success(1)"


def test_difficulty_policy_selects_expected_modes(monkeypatch):
    monkeypatch.delenv("COMPAS_PHASE2_DIFFICULTY_POLICY", raising=False)

    assert compas_phase2._difficulty_search_policy("Easy").mode == "conservative"
    assert compas_phase2._difficulty_search_policy("Medium").mode == "balanced"
    assert compas_phase2._difficulty_search_policy("Hard").mode == "aggressive"
    assert compas_phase2._difficulty_search_policy("Global") is None
    assert "under 15 minutes" in compas_phase2._difficulty_search_policy("Easy").reflection_text
    assert "concrete reusable bug-pattern rule" in compas_phase2._difficulty_search_policy("Easy").reflection_text
    assert "value serialization/fallback" in compas_phase2._difficulty_search_policy("Easy").reflection_text
    assert "renderer whitespace suppression" in compas_phase2._difficulty_search_policy("Easy").reflection_text
    assert "If two Easy failures have different patterns" in compas_phase2._difficulty_search_policy("Easy").reflection_text
    assert "15 minutes to 1 hour" in compas_phase2._difficulty_search_policy("Medium").reflection_text
    assert "more than 1 hour" in compas_phase2._difficulty_search_policy("Hard").reflection_text
    assert "one or two targeted commands/tests" in compas_phase2._difficulty_search_policy("Medium").reflection_text
    assert "classify the failure as API behavior" in compas_phase2._difficulty_search_policy("Medium").reflection_text
    assert "build a short causal map" in compas_phase2._difficulty_search_policy("Hard").reflection_text
    assert "nearby regression/protected behavior" in compas_phase2._difficulty_search_policy("Hard").reflection_text
    assert "Sphinx Hard failures" in compas_phase2._difficulty_search_policy("Hard").reflection_text
    assert "autodoc/import analysis" in compas_phase2._difficulty_search_policy("Hard").reflection_text

    monkeypatch.setenv("COMPAS_PHASE2_DIFFICULTY_POLICY", "off")
    assert compas_phase2._difficulty_search_policy("Easy") is None


def test_static_history_cross_problem_requires_explicit_diagnostic_flag(monkeypatch):
    monkeypatch.delenv("COMPAS_PHASE2_HISTORY_ALLOW_CROSS_PROBLEM", raising=False)
    adapter = CodeGenPhase2AdapterJoint(
        problems=[_problem("current_problem", "Hard")],
        evaluate_func=lambda *args, **kwargs: None,
        backend=None,
        model_id="deepseek-v4-pro",
        n_samples=1,
        tokens_counter=[0],
        history_pack_by_group={
            "difficulty_Hard__type_functional": [
                {
                    "problem_id": "other_problem",
                    "candidate": {"instruction": "other"},
                    "test_pass_ratio": 1.0,
                    "generated_code": "diff --git a/a.py b/a.py\n+fix",
                }
            ]
        },
        difficulty_group="Hard",
        problem_type="functional",
    )
    assert adapter._load_static_history() == []

    monkeypatch.setenv("COMPAS_PHASE2_HISTORY_ALLOW_CROSS_PROBLEM", "1")
    rows = adapter._load_static_history()
    assert [row["problem_id"] for row in rows] == ["other_problem"]


def test_accepted_target_history_builds_deployable_pareto_entry():
    adapter = CodeGenPhase2AdapterJoint(
        problems=[],
        evaluate_func=lambda *args, **kwargs: None,
        backend=None,
        model_id="deepseek-v4-pro",
        n_samples=1,
        tokens_counter=[0],
    )
    accepted = {
        "instruction": "Fix Sphinx LaTeX inline code whitespace with percent markers.",
        "temperature": 0.1,
        "top_p": 0.15,
        "frequency_penalty": 0.0,
    }
    adapter.target_perf_history = [
        {
            "accepted": False,
            "target_value": compas_phase2._candidate_target_value(
                {
                    "instruction": "rejected",
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "frequency_penalty": 0.0,
                }
            ),
            "gate_ratio": 0.0,
            "gate_new_cost": 100.0,
        },
        {
            "accepted": True,
            "target_value": compas_phase2._candidate_target_value(accepted),
            "gate_ratio": 1.0,
            "gate_reason": "mini_accepted_no_gate_available",
            "gate_new_cost": 536.0,
            "mini_new_cost": 536.0,
        },
    ]

    pareto, accepted_signatures = compas_phase2._accepted_target_history_pareto(adapter)
    assert len(pareto) == 1
    candidate, score, cost, signature = pareto[0]
    assert score == 1.0
    assert cost == 536.0
    assert signature in accepted_signatures
    assert candidate.to_pipeline_config("deepseek-v4-pro").instruction_prefix == accepted["instruction"]


def test_easy_reflection_prompt_demands_concrete_bug_pattern(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a precise Easy SWE-bench repair agent.",
                    "workflow_strategy": "For serializer/display or renderer whitespace bugs, compare expected and actual output first.",
                    "localization_instruction": "Inspect the directly implicated helper and one focused test/example.",
                    "edit_instruction": "Make the smallest semantic edit that preserves fallback, escaping, delimiter, and protected behavior.",
                    "test_instruction": "Run one targeted failing check when feasible.",
                    "failure_recovery_instruction": "If the same assertion fails, avoid the previous wrong edit pattern and re-check expected-vs-actual output.",
                    "submission_instruction": "Submit only the minimal local patch.",
                },
                "temperature": 1.0,
                "top_p": 1.0,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "", "temperature": 1.0, "top_p": 1.0, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-12308",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/django/contrib/admin/utils.py b/django/contrib/admin/utils.py\n+bad",
                "failing_tests": ["test_json_display_for_field"],
                "test_output_snippet": "AssertionError: expected JSON string fallback got Python repr",
            }
        ],
        static_history_records=[
            {
                "problem_id": "outside_easy_display",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 0.0,
                "failure_bucket": "bad_patch",
                "easy_patterns": ["display_serialization"],
                "generated_code": "diff --git a/django/contrib/admin/utils.py b/django/contrib/admin/utils.py\n+bad json repr",
                "failing_tests": ["test_json_display_for_field"],
                "test_output_snippet": "expected JSON string fallback got Python repr",
            },
            {
                "problem_id": "outside_easy_render",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 1.0,
                "easy_patterns": ["rendering_formatting"],
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+preserve inline whitespace",
                "passing_tests": ["test_latex_inline_code"],
            },
        ],
        success_examples=[],
        difficulty_group="Easy",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    prompt_text = backend.messages[-1]["content"]
    assert "Difficulty Policy: Easy / conservative" in prompt_text
    assert "concrete reusable bug-pattern rule" in prompt_text
    assert "value serialization/fallback" in prompt_text
    assert "renderer whitespace suppression" in prompt_text
    assert "pattern_focus:" in prompt_text
    assert "easy_patterns={'display_serialization': 1, 'rendering_formatting': 1}" in prompt_text
    assert "easy_patterns=['display_serialization']" in prompt_text
    assert "previous wrong edit pattern" in prompt_text
    assert "generic workflow without failure-specific behavior is a bad candidate" in prompt_text
    assert "serializer/display or renderer whitespace bugs" in candidate["instruction"]
    assert debug["difficulty_policy"]["mode"] == "conservative"
    assert debug["instruction_validation"]["used_structured_prompt"] is True


def test_easy_reflection_rejects_parser_prompt_when_display_history_is_required(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a precise parser repair agent.",
                    "workflow_strategy": "For regex parser edge cases, compare expected and actual parsed values.",
                    "localization_instruction": "Inspect the parser regex and conversion helper.",
                    "edit_instruction": "Make a minimal parser edit that propagates signs and optional groups.",
                    "test_instruction": "Run the targeted parser test.",
                    "failure_recovery_instruction": "If the parser assertion still fails, print intermediate parsed groups.",
                    "submission_instruction": "Submit the minimal parser patch.",
                },
                "temperature": 0.2,
                "top_p": 0.35,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "", "temperature": 1.0, "top_p": 1.0, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-easy-display",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/django/contrib/admin/utils.py b/django/contrib/admin/utils.py\n+bad",
                "failing_tests": ["test_json_display_for_field"],
                "test_output_snippet": "AssertionError: expected JSON display fallback got Python repr",
            }
        ],
        success_examples=[],
        static_history_records=[
            {
                "problem_id": "outside_easy_display",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 0.0,
                "failure_bucket": "bad_patch",
                "easy_patterns": ["display_serialization"],
                "generated_code": "diff --git a/django/contrib/admin/utils.py b/django/contrib/admin/utils.py\n+bad json repr",
                "failing_tests": ["test_json_display_for_field"],
                "test_output_snippet": "expected JSON string fallback got Python repr",
            },
            {
                "problem_id": "outside_easy_render",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 0.0,
                "failure_bucket": "bad_patch",
                "easy_patterns": ["rendering_formatting"],
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+bad whitespace",
                "failing_tests": ["test_latex_inline_code"],
                "test_output_snippet": "expected inline latex whitespace suppression",
            },
            {
                "problem_id": "outside_easy_parser",
                "source_kind": "easy_pattern_history",
                "test_pass_ratio": 0.0,
                "failure_bucket": "bad_patch",
                "easy_patterns": ["parser_edge_case"],
                "generated_code": "diff --git a/django/utils/dateparse.py b/django/utils/dateparse.py\n+bad sign",
                "failing_tests": ["test_negative_duration"],
            },
        ],
        difficulty_group="Easy",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"bad_patch": 1},
            "patch_generated": 1,
        },
    )

    assert candidate["instruction"] == current["instruction"]
    assert "display_serialization" in debug["request_summary"]["pattern_focus"]["required_pattern_labels"]
    assert "rendering_formatting" in debug["request_summary"]["pattern_focus"]["required_pattern_labels"]
    assert any(
        str(error).startswith("missing_required_pattern_behavior")
        for error in debug["instruction_validation"]["structured_prompt_errors"]
    )
    assert "easy_display_rendering_conflicts_with_parser_edge_case" in debug[
        "instruction_validation"
    ]["structured_prompt_errors"]
    # Index 1 (not -1): a rejected proposal now triggers a regeneration retry,
    # which appends corrective turns after the original system+user prompt
    # rather than replacing it, so the original task prompt stays at a fixed
    # position instead of always being the last message.
    prompt_text = backend.messages[1]["content"]
    assert "required_pattern_behavior: display_serialization, rendering_formatting" in prompt_text


def test_hard_reflection_rejects_generic_prompt_when_sphinx_pattern_required(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful bug-fixing agent.",
                    "workflow_strategy": "Reproduce the failing test, trace the root cause, then make a minimal edit.",
                    "localization_instruction": "Read the traceback and inspect the directly responsible code.",
                    "edit_instruction": "Make the smallest logical code change and avoid broad rewrites.",
                    "test_instruction": "Run the same failing test after editing.",
                    "failure_recovery_instruction": "If the test still fails, compare expected and actual output.",
                    "submission_instruction": "Submit only after the targeted behavior is fixed.",
                },
                "temperature": 0.2,
                "top_p": 0.35,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {"instruction": "", "temperature": 1.0, "top_p": 1.0, "frequency_penalty": 0.0}

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "sphinx-doc__sphinx-hard-train",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/sphinx/domains/python.py b/sphinx/domains/python.py\n+bad",
                "failing_tests": ["test_python_domain_literal_suffix"],
                "test_output_snippet": "AssertionError: expected literal suffix handling",
            }
        ],
        success_examples=[],
        static_history_records=[
            {
                "problem_id": "sphinx-doc__sphinx-7590",
                "source_kind": "default_fixed_ds_failure_diagnostic",
                "diagnostic_role": "fixed_ds_failure",
                "repair_pattern": "sphinx_domain_parser",
                "test_pass_ratio": 1.0,
                "generated_code": "diff --git a/sphinx/domains/python.py b/sphinx/domains/python.py\n+preserve literal suffix parser semantics",
                "passing_tests": ["test_python_domain_literal_suffix"],
                "test_output_snippet": "Patch passed domain parser regression",
            },
            {
                "problem_id": "sphinx-doc__sphinx-8548",
                "source_kind": "default_fixed_ds_failure_diagnostic",
                "diagnostic_role": "fixed_ds_failure",
                "repair_pattern": "sphinx_autodoc_semantics",
                "test_pass_ratio": 1.0,
                "generated_code": "diff --git a/sphinx/ext/autodoc/importer.py b/sphinx/ext/autodoc/importer.py\n+preserve attribute discovery",
                "passing_tests": ["test_autodoc_attribute_discovery"],
            },
        ],
        difficulty_group="Hard",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"bad_patch": 1},
            "patch_generated": 1,
        },
    )

    assert candidate["instruction"] == current["instruction"]
    assert debug["request_summary"]["pattern_focus"]["required_pattern_labels"] == [
        "sphinx_domain_parser",
        "sphinx_autodoc_semantics",
    ]
    assert any(
        str(error).startswith("missing_required_pattern_behavior")
        for error in debug["instruction_validation"]["structured_prompt_errors"]
    )
    # Index 1, not -1: see comment in the Easy-group test above.
    prompt_text = backend.messages[1]["content"]
    assert "required_pattern_behavior: sphinx_domain_parser, sphinx_autodoc_semantics" in prompt_text


def test_easy_policy_rejects_protected_success_regression():
    policy = compas_phase2._difficulty_search_policy("Easy")

    accepted, reason = compas_phase2._score_cost_decision_with_difficulty_policy(
        1.0,
        1.0,
        100000.0,
        90000.0,
        difficulty_policy=policy,
        fixed_previous_failure=True,
        broken_previous_success=1,
        fixed_failing_tests=3,
        new_failing_tests=0,
        accept_tie_if_cost_not_worse=True,
    )

    assert accepted is False
    assert reason == "easy_broke_protected_success(1)"


def test_medium_policy_accepts_failure_test_gain_even_with_higher_cost():
    policy = compas_phase2._difficulty_search_policy("Medium")

    accepted, reason = compas_phase2._score_cost_decision_with_difficulty_policy(
        1.0,
        1.0,
        100000.0,
        120000.0,
        difficulty_policy=policy,
        fixed_failing_tests=2,
        new_failing_tests=0,
    )

    assert accepted is True
    assert reason == "medium_score_tie_fixed_failing_tests(2>0)"


def test_easy_policy_accepts_quality_gain_even_with_higher_cost():
    policy = compas_phase2._difficulty_search_policy("Easy")

    accepted, reason = compas_phase2._score_cost_decision_with_difficulty_policy(
        1.0,
        1.0,
        1000.0,
        2000.0,
        difficulty_policy=policy,
        old_quality_sum=1.0,
        new_quality_sum=2.0,
    )

    assert accepted is True
    assert reason == "easy_score_tie_quality_gain"


def test_efficiency_tie_uses_runtime_only_within_token_threshold():
    accepted, reason = _score_cost_decision(
        1.0,
        1.0,
        1000.0,
        1050.0,
        old_runtime_sum=100.0,
        new_runtime_sum=85.0,
    )

    assert accepted is True
    assert reason == "score_tie_lower_runtime_material"


def test_efficiency_tie_rejects_material_token_increase_before_runtime():
    accepted, reason = _score_cost_decision(
        1.0,
        1.0,
        1000.0,
        1110.0,
        old_runtime_sum=100.0,
        new_runtime_sum=50.0,
    )

    assert accepted is False
    assert reason == "score_tie_higher_tokens_material"


def test_hard_policy_accepts_failure_test_gain_even_with_higher_cost():
    policy = compas_phase2._difficulty_search_policy("Hard")

    accepted, reason = compas_phase2._score_cost_decision_with_difficulty_policy(
        0.0,
        0.0,
        100000.0,
        150000.0,
        difficulty_policy=policy,
        fixed_failing_tests=2,
        new_failing_tests=0,
    )

    assert accepted is True
    assert reason == "hard_score_tie_fixed_failing_tests(2>0)"


def test_score_tie_accepts_when_failing_tests_are_fixed():
    accepted, reason = _score_cost_decision(
        0.0,
        0.0,
        100000.0,
        120000.0,
        extra_solved=0,
        batch_size=3,
        min_extra_solved=1,
        fixed_failing_tests=2,
        new_failing_tests=0,
    )

    assert accepted is True
    assert reason == "score_tie_fixed_failing_tests(2>0)"


def test_score_tie_rejects_when_fixed_tests_are_offset_by_new_failures():
    accepted, reason = _score_cost_decision(
        0.0,
        0.0,
        100000.0,
        120000.0,
        extra_solved=0,
        batch_size=3,
        min_extra_solved=1,
        fixed_failing_tests=1,
        new_failing_tests=1,
    )

    assert accepted is False
    assert reason == "insufficient_extra_solved(0<1)"


def test_batch_failure_test_delta_records_fixed_and_new_tests():
    rows = [
        {
            "problem_id": "p1",
            "parent": {"failing_tests": ["test_a", "test_b"]},
            "candidate": {"failing_tests": ["test_b"]},
        },
        {
            "problem_id": "p2",
            "parent": {"failing_tests": ["test_old"]},
            "candidate": {"failing_tests": ["test_old", "test_new"]},
        },
    ]

    delta = compas_phase2._batch_failure_test_delta(rows)

    assert delta["fixed_count"] == 1
    assert delta["new_count"] == 1
    assert rows[0]["failure_test_delta"]["fixed_failing_tests"] == ["test_a"]
    assert rows[1]["failure_test_delta"]["new_failing_tests"] == ["test_new"]


def test_batch_failure_test_delta_ignores_stale_tests_on_passed_rows():
    rows = [
        {
            "problem_id": "p1",
            "parent": {"pass": True, "test_pass_ratio": 1.0, "failing_tests": ["stale_test"]},
            "candidate": {"pass": False, "test_pass_ratio": 0.0, "failing_tests": ["stale_test"]},
        },
    ]

    delta = compas_phase2._batch_failure_test_delta(rows)

    assert delta["fixed_count"] == 0
    assert delta["new_count"] == 1
    assert rows[0]["failure_test_delta"]["new_failing_tests"] == ["stale_test"]


def test_seed_sampling_matches_lcb_default_and_agent_search_default(monkeypatch):
    monkeypatch.delenv("COMPAS_PHASE2_INIT_TOP_P", raising=False)
    monkeypatch.delenv("COMPAS_PHASE2_AGENTLESS_MODE", raising=False)
    monkeypatch.delenv("COMPAS_PHASE2_AGENT_BACKEND", raising=False)

    free_seed = compas_phase2._seed_candidate(fix_sampling=False)
    fixed_seed = compas_phase2._seed_candidate(fix_sampling=True)

    assert free_seed["top_p"] == 0.75
    assert fixed_seed["temperature"] == 0.0
    assert fixed_seed["top_p"] == 0.55
    assert fixed_seed["frequency_penalty"] == 0.0

    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    agent_seed = compas_phase2._seed_candidate(fix_sampling=False)
    assert agent_seed["top_p"] == 0.55


def test_lcb_missing_generated_code_is_wrong_answer_not_no_patch(monkeypatch):
    monkeypatch.delenv("COMPAS_PHASE2_AGENTLESS_MODE", raising=False)
    monkeypatch.delenv("COMPAS_PHASE2_AGENT_BACKEND", raising=False)

    assert compas_phase2._record_failure_bucket_signal({"test_pass_ratio": 0.0}) == "wrong_answer"

    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    assert compas_phase2._record_failure_bucket_signal({"test_pass_ratio": 0.0}) == "no_patch"


def test_agent_no_acceptance_stopper_stops_repeated_rejections(monkeypatch):
    class Adapter:
        reflect_calls = 6
        target_perf_history = [{"accepted": False} for _ in range(6)]

    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")

    assert compas_phase2.AgentNoAcceptanceStopper(Adapter(), 6)() is True

    Adapter.target_perf_history.append({"accepted": True})

    assert compas_phase2.AgentNoAcceptanceStopper(Adapter(), 6)() is False


def test_agent_reflection_call_stopper_caps_any_reflection(monkeypatch):
    class Adapter:
        reflect_calls = 1

    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")

    assert compas_phase2.AgentReflectionCallStopper(Adapter(), 1)() is True
    assert compas_phase2.AgentReflectionCallStopper(Adapter(), 2)() is False


def test_agent_accepted_candidate_stopper_stops_after_first_accept(monkeypatch):
    class Adapter:
        target_perf_history = [{"accepted": False}]

    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")

    assert compas_phase2.AgentAcceptedCandidateStopper(Adapter(), enabled=True)() is False

    Adapter.target_perf_history.append({"accepted": True})

    assert compas_phase2.AgentAcceptedCandidateStopper(Adapter(), enabled=True)() is True
    assert compas_phase2.AgentAcceptedCandidateStopper(Adapter(), enabled=False)() is False


def test_swebench_gate_can_accept_quality_gain_without_extra_solved():
    accepted, reason = _score_cost_decision(
        0.0,
        0.0,
        100000.0,
        100000.0,
        extra_solved=0,
        batch_size=2,
        min_extra_solved=0,
        old_quality_sum=0.0,
        new_quality_sum=1.0,
    )

    assert accepted is True
    assert reason == "score_tie_quality_gain"


def test_gate_accepts_tie_after_mini_gain_when_cost_not_worse():
    accepted, reason = _score_cost_decision(
        1.0,
        1.0,
        80000.0,
        80000.0,
        extra_solved=0,
        batch_size=1,
        min_extra_solved=0,
        accept_tie_if_cost_not_worse=True,
    )

    assert accepted is True
    assert reason == "score_tie_equivalent_efficiency_after_mini_gain"


def test_gate_still_rejects_tie_when_cost_is_higher():
    accepted, reason = _score_cost_decision(
        1.0,
        1.0,
        80000.0,
        90000.0,
        extra_solved=0,
        batch_size=1,
        min_extra_solved=0,
        accept_tie_if_cost_not_worse=True,
    )

    assert accepted is False
    assert reason == "score_tie_higher_tokens_material"


def test_default_gate_still_requires_extra_solved():
    accepted, reason = _score_cost_decision(
        0.0,
        0.0,
        100000.0,
        90000.0,
        extra_solved=0,
        batch_size=2,
        min_extra_solved=1,
        old_quality_sum=0.0,
        new_quality_sum=1.0,
    )

    assert accepted is False
    assert reason == "insufficient_extra_solved(0<1)"


def test_global_swebench_group_uses_safe_internal_difficulty():
    assert _compas_p2_group_id("Global", "all") == "difficulty_Global__type_all"


def test_reflection_test_output_removes_setup_noise():
    cleaned = compas_phase2._clean_reflection_test_output(
        "ERROR: Could not install packages due to an OSError: [Errno 22] Invalid argument: '/tmp/pip-uninstall-x/django-admin'\n"
        "FAIL: test_username_field_max_length_defaults_to_254\n"
        "Traceback (most recent call last):\n"
        "AssertionError: '254' != 254\n",
        500,
    )

    assert "pip-uninstall" not in cleaned
    assert "Could not install packages" not in cleaned
    assert "AssertionError" in cleaned


def test_reflection_test_output_keeps_assertion_context():
    cleaned = compas_phase2._clean_reflection_test_output(
        "+ conda activate testbed\n"
        "sympy/printing/tests/test_conventions.py[3]\n"
        "test_super_sub F\n"
        "___________ sympy/printing/tests/test_conventions.py:test_super_sub ____________\n"
        "Traceback (most recent call last):\n"
        "  File \"/testbed/sympy/printing/tests/test_conventions.py\", line 35, in test_super_sub\n"
        "    assert split_super_sub(\"w𝟙\") == (\"w\", [], [\"𝟙\"])\n"
        "AssertionError\n"
        "Successfully installed sympy\n",
        1000,
    )

    assert "conda activate" not in cleaned
    assert "Successfully installed" not in cleaned
    assert "assert split_super_sub" in cleaned
    assert "AssertionError" in cleaned


def test_clean_reflection_record_keeps_failure_evidence_and_strips_infra_noise():
    card = compas_phase2._clean_reflection_record(
        {
            "problem_id": "django__django-1",
            "fail_kind": "evaluated_failed",
            "generated_code": "diff --git a/a.py b/a.py\n+fix",
            "failing_tests": ["test_bug"],
            "test_output_snippet": (
                "Singularity setup complete\n"
                "ERROR: Could not install packages\n"
                "AssertionError: expected 1 got 0\n"
            ),
            "model_id": "deepseek-v4-pro",
            "tokens_in": 100,
            "tokens_out": 25,
            "tokens": 1234,
            "cost_usd": 0.001,
            "runtime_s": 56.7,
            "cost_source": "usd",
            "cost_metric": "usd",
        }
    )

    assert card["problem_id"] == "django__django-1"
    assert card["summary"] == "patch generated but tests failed"
    assert card["failing_tests"] == ["test_bug"]
    assert "diff --git" in card["patch_diff"]
    assert "AssertionError" in card["test_output"]
    assert "install packages" not in card["test_output"]
    assert card["tokens"] == 1234
    assert card["tokens_in"] == 100
    assert card["tokens_out"] == 25
    assert card["cost_usd"] == 0.001
    assert card["cost_source"] == "usd"


def test_global_history_key_uses_safe_internal_difficulty():
    assert _compas_internal_difficulty("Global") == "Medium"
    assert compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[],
        holdout_problems=[],
        evaluate_func=lambda *_: None,
        backend=object(),
        model_id="mistral-large-2411",
        n_samples=1,
        tokens_counter=[0],
        difficulty_group="Global",
        problem_type="all",
    )._history_group_key() == "difficulty_Global__type_all"
    assert _compas_internal_difficulty("Hard") == "Hard"


def test_strict_reflection_rejects_unchanged_mini_swe_prompt(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_STRICT_REFLECTION", "1")
    backend = _ReflectionBackend(
        '{"instruction":"","temperature":0.0,"top_p":1.0,"frequency_penalty":0.0}'
    )
    current = {
        "instruction": "base repair prompt",
        "temperature": 0.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-1",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": ["test_bug"],
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
        fix_sampling=True,
    )

    assert candidate == current
    assert debug["sampling_fallback"]["strict_reflection"] is True
    assert debug["sampling_fallback"]["strict_no_change_rejected"] is True
    assert debug["sampling_fallback"]["stalled_rescue_applied"] is False


def test_mini_swe_bad_patch_rejects_generic_structured_prompt(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful bug-fixing agent.",
                    "workflow_strategy": "Run the failing tests, inspect code, edit minimally, and retest.",
                    "localization_instruction": "Read expected vs actual output before editing.",
                    "edit_instruction": "Make the smallest source patch.",
                    "test_instruction": "Run the exact failing test.",
                    "failure_recovery_instruction": "If it fails, inspect the assertion and try again.",
                    "submission_instruction": "Submit only after the test passes.",
                },
                "temperature": 0.1,
                "top_p": 0.95,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {
        "instruction": "",
        "temperature": 1.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "sphinx-doc__sphinx-10435",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+bad",
                "failing_tests": ["tests/test_build_latex.py::test_latex_code_role"],
                "test_output_snippet": "AssertionError: Inline sphinxcode Verbatim latex output mismatch",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert candidate["instruction"] == current["instruction"]
    assert candidate["temperature"] == current["temperature"]
    assert candidate["top_p"] == current["top_p"]
    assert "missing_reusable_failure_behavior" in debug["instruction_validation"]["structured_prompt_errors"]
    assert debug["sampling_fallback"]["missing_evidence_rejected"] is True
    assert debug["sampling_fallback"]["forced_current_fields"] == []
    assert "latex" in debug["bad_patch_evidence_terms"]


def test_mini_swe_bad_patch_rejects_overfit_structured_prompt(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful Sphinx LaTeX bug-fixing agent.",
                    "workflow_strategy": "For Sphinx latex formatter bugs, compare exact rendered output before editing.",
                    "localization_instruction": "Inspect sphinx/writers/latex.py and the failing latex code role assertion before changing code.",
                    "edit_instruction": "Avoid fragile Verbatim string slicing; preserve delimiters semantically and edit the smallest source region.",
                    "test_instruction": "Run tests/test_build_latex.py::test_latex_code_role after the edit.",
                    "failure_recovery_instruction": "If the latex assertion still fails, compare the expected sphinxcode text with the generated output.",
                    "submission_instruction": "Submit only after the targeted Sphinx latex test passes.",
                },
                "temperature": 0.1,
                "top_p": 0.95,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {
        "instruction": "",
        "temperature": 1.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "sphinx-doc__sphinx-10435",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+bad",
                "failing_tests": ["tests/test_build_latex.py::test_latex_code_role"],
                "test_output_snippet": "AssertionError: Inline sphinxcode Verbatim latex output mismatch",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert candidate["instruction"] == current["instruction"]
    assert candidate["temperature"] == current["temperature"]
    assert candidate["top_p"] == current["top_p"]
    assert any(
        str(error).startswith("overfit_task_specific_evidence")
        for error in debug["instruction_validation"]["structured_prompt_errors"]
    )
    assert debug["sampling_fallback"]["missing_evidence_rejected"] is True
    assert debug["instruction_validation"]["used_structured_prompt"] is False
    assert debug["sampling_fallback"]["forced_current_fields"] == []


def test_mini_swe_bad_patch_allows_targeted_structured_prompt_when_enabled(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    monkeypatch.setenv("COMPAS_PHASE2_ALLOW_TASK_SPECIFIC_REFLECTION", "1")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful Sphinx LaTeX bug-fixing agent.",
                    "workflow_strategy": "For Sphinx latex formatter bugs, compare exact rendered output before editing.",
                    "localization_instruction": "Inspect sphinx/writers/latex.py and the failing latex code role assertion before changing code.",
                    "edit_instruction": "Preserve delimiters semantically, add percent markers for whitespace, and edit the smallest source region.",
                    "test_instruction": "Run tests/test_build_latex.py::test_latex_code_role after the edit.",
                    "failure_recovery_instruction": "If the latex assertion still fails, compare the expected sphinxcode text with the generated output.",
                    "submission_instruction": "Submit only after the targeted Sphinx latex test passes.",
                },
                "temperature": 0.1,
                "top_p": 0.95,
                "frequency_penalty": 0.0,
            }
        )
    )

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate={
            "instruction": "",
            "temperature": 1.0,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
        },
        failure_examples=[
            {
                "problem_id": "sphinx-doc__sphinx-10435",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+bad",
                "failing_tests": ["tests/test_build_latex.py::test_latex_code_role"],
                "test_output_snippet": "AssertionError: Inline sphinxcode Verbatim latex output mismatch",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {"passed": 0, "no_patch": 0, "bad_patch": 1, "timeout": 0, "infra": 0, "unknown": 0},
            "patch_generated": 1,
        },
    )

    assert "sphinx/writers/latex.py" in candidate["instruction"]
    assert debug["instruction_validation"]["used_structured_prompt"] is True
    assert debug["sampling_fallback"]["missing_evidence_rejected"] is False


def test_mini_swe_bad_patch_accepts_generalized_behavior_structured_prompt(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful repository repair agent.",
                    "workflow_strategy": "For formatter or renderer regressions, compare expected and actual rendered output before editing.",
                    "localization_instruction": "Classify whether the failure is formatting, escaping, compatibility, or API behavior, then inspect the closest implementation path.",
                    "edit_instruction": "Make a minimal semantic edit that preserves delimiters, escaping, and protected regression behavior.",
                    "test_instruction": "Run one targeted failing behavior check plus one nearby regression check when feasible.",
                    "failure_recovery_instruction": "If the assertion still fails, compare the rendered output against the protected expected behavior before changing strategy.",
                    "submission_instruction": "Submit only after the targeted behavior is fixed or the best bounded check is complete.",
                },
                "temperature": 0.1,
                "top_p": 0.95,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {
        "instruction": "",
        "temperature": 1.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "sphinx-doc__sphinx-10435",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+bad",
                "failing_tests": ["tests/test_build_latex.py::test_latex_code_role"],
                "test_output_snippet": "AssertionError: Inline sphinxcode Verbatim latex output mismatch",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert "formatter or renderer regressions" in candidate["instruction"]
    assert "sphinx/writers/latex.py" not in candidate["instruction"]
    assert candidate["temperature"] == 0.1
    assert candidate["top_p"] == 0.95
    assert debug["instruction_validation"]["used_structured_prompt"] is True
    assert debug["sampling_fallback"]["forced_current_fields"] == []


def test_mini_swe_ds_thinking_bad_patch_keeps_sampling_read_only(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("SWEBENCH_AGENT_MODEL", "deepseek-v4-pro")
    monkeypatch.delenv("COMPAS_MINI_SWE_DISABLE_THINKING", raising=False)
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful repository repair agent.",
                    "workflow_strategy": "For formatter or renderer regressions, compare expected and actual rendered output before editing.",
                    "localization_instruction": "Classify whether the failure is formatting, escaping, compatibility, or API behavior, then inspect the closest implementation path.",
                    "edit_instruction": "Make a minimal semantic edit that preserves delimiters, escaping, and protected regression behavior.",
                    "test_instruction": "Run one targeted failing behavior check plus one nearby regression check when feasible.",
                    "failure_recovery_instruction": "If the assertion still fails, compare the rendered output against the protected expected behavior before changing strategy.",
                    "submission_instruction": "Submit only after the targeted behavior is fixed or the best bounded check is complete.",
                },
                "temperature": 0.1,
                "top_p": 0.95,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {
        "instruction": "",
        "temperature": 1.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "sphinx-doc__sphinx-10435",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/sphinx/writers/latex.py b/sphinx/writers/latex.py\n+bad",
                "failing_tests": ["tests/test_build_latex.py::test_latex_code_role"],
                "test_output_snippet": "AssertionError: Inline sphinxcode Verbatim latex output mismatch",
            }
        ],
        success_examples=[],
        difficulty_group="Global",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert "formatter or renderer regressions" in candidate["instruction"]
    assert candidate["temperature"] == 1.0
    assert candidate["top_p"] == 1.0
    assert set(debug["sampling_fallback"]["forced_current_fields"]) == {"temperature", "top_p"}


def test_mini_swe_hard_bad_patch_allows_domain_terms_without_exact_ids(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENTLESS_MODE", "0")
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    backend = _ReflectionBackend(
        json.dumps(
            {
                "structured_prompt": {
                    "system_prefix": "You are a careful repository repair agent for hard SWE-bench bugs.",
                    "workflow_strategy": "Build a causal map from failing assertion to root cause before editing.",
                    "localization_instruction": "For annotation, ordering, subquery, aggregation, fallback, transform, import, registration, mask, and compatibility failures, trace the full behavior chain before patching.",
                    "edit_instruction": "Make a minimal semantic edit that preserves protected regression behavior and avoids ad-hoc conditionals.",
                    "test_instruction": "Run the specific failing test and one nearby protected regression check.",
                    "failure_recovery_instruction": "If the assertion still fails, compare expected and actual behavior and refine the causal map.",
                    "submission_instruction": "Submit only after targeted checks pass.",
                },
                "temperature": 0.1,
                "top_p": 0.95,
                "frequency_penalty": 0.0,
            }
        )
    )
    current = {
        "instruction": "",
        "temperature": 1.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
    }

    candidate, _, _, _, debug = reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[
            {
                "problem_id": "django__django-16263",
                "test_pass_ratio": 0.0,
                "fail_kind": "evaluated_failed",
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/django/db/models/sql/query.py b/django/db/models/sql/query.py\n+bad",
                "failing_tests": ["tests/aggregation/test_filter_argument.py::test_filtered_aggregate_ref"],
                "test_output_snippet": "AssertionError: annotation mask removed needed subquery ordering fallback",
            }
        ],
        success_examples=[],
        difficulty_group="Hard",
        problem_type="swebench",
        current_mini_batch_stats={
            "n_problems": 1,
            "n_unique_problems": 1,
            "n_failed": 1,
            "n_success": 0,
            "n_samples": 1,
            "mean_test_pass_ratio": 0.0,
            "failure_buckets": {
                "passed": 0,
                "no_patch": 0,
                "bad_patch": 1,
                "timeout": 0,
                "infra": 0,
                "unknown": 0,
            },
            "patch_generated": 1,
        },
    )

    assert "causal map" in candidate["instruction"]
    assert "django/db/models/sql/query.py" not in candidate["instruction"]
    assert debug["instruction_validation"]["used_structured_prompt"] is True
    assert debug["instruction_validation"]["structured_prompt_errors"] == []


def test_phase2_checkpoint_file_can_recover_trace_front(tmp_path):
    trace_dir = tmp_path / "difficulty_Global__type_all"
    trace_dir.mkdir()
    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[],
        holdout_problems=[],
        evaluate_func=lambda *_: None,
        backend=object(),
        model_id="deepseek-v4-pro",
        n_samples=1,
        tokens_counter=[0],
        trace_path=str(trace_dir / "phase2_joint_rounds_medium.jsonl"),
        difficulty_group="Global",
        problem_type="all",
    )
    payload = {
        "round": 4,
        "difficulty": "Global",
        "type": "all",
        "accepted": True,
        "proposed_candidate": {
            "instruction": "run the failing test, inspect the traceback, make one minimal source edit",
            "temperature": 0.0,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
        },
        "mini_new_ratio": 1.0,
        "mini_new_cost": 1555.0,
        "gate_new_ratio": 0.3333333333,
        "gate_new_cost": 1299.0,
        "gate_reason": "score_gain",
        "gate_problem_results": [
            {
                "problem_id": "django__django-1",
                "parent": {"pass": False, "failure_bucket": "bad_patch"},
                "candidate": {"pass": True, "failure_bucket": "passed"},
            }
        ],
    }

    adapter._write_round_checkpoint(payload)
    assert (trace_dir / "phase2_joint_rounds_medium.jsonl").exists()
    assert (trace_dir / "phase2_checkpoints.jsonl").exists()
    assert (trace_dir / "phase2_latest_checkpoint.json").exists()

    metadata = _build_trace_resume_front(tmp_path, model_id="deepseek-v4-pro", phase2_ablate="")
    selected = _select_group_config(tmp_path, "deepseek-v4-pro", _problem("django__django-2"))
    fronts = json.loads((tmp_path / "pareto_fronts.json").read_text())

    assert metadata["trace_rows"] >= 1
    assert fronts["difficulty_Global__type_all"][0]["accepted"] is True
    assert selected[0].instruction_prefix.startswith("run the failing test")
