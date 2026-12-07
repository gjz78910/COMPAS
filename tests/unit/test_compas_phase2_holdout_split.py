from types import ModuleType, SimpleNamespace
import json
import random
import sys
import tempfile

import pytest

import src.compas_phase2 as compas_phase2
from src.compas_offline_core import DIFFICULTY_ORDER
from src.config import SamplingParams
from src.data import CodeProblem
import src.compas_offline_runner as runner


def _make_problem(problem_id: str, difficulty: str) -> CodeProblem:
    return CodeProblem(
        problem_id=problem_id,
        dataset="livecodebench",
        split="release_v6",
        prompt=f"{problem_id} prompt",
        signature="def solve():",
        entry_point="solve",
        test_code="assert True",
        difficulty=difficulty,
    )


def _problem_ids(items) -> list[str]:
    return [item["problem_id"] if isinstance(item, dict) else item.problem_id for item in items]


def _install_fake_phase2_optimize(monkeypatch, calls: list[dict]) -> None:
    # Mocks sys.modules["gepa"] — the vendored EXTERNAL library that
    # run_compas_phase2_search() imports internally (`from gepa.api import
    # optimize`) — not our own src/compas_phase2.py module.
    fake_api = ModuleType("gepa.api")

    def fake_optimize(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            candidates=[kwargs["seed_candidate"]],
            val_aggregate_scores=[0.5],
            num_candidates=1,
        )

    fake_api.optimize = fake_optimize
    fake_pkg = ModuleType("gepa")
    fake_pkg.__path__ = []  # type: ignore[attr-defined]
    fake_pkg.api = fake_api
    monkeypatch.setitem(sys.modules, "gepa", fake_pkg)
    monkeypatch.setitem(sys.modules, "gepa.api", fake_api)


def test_phase2_split_is_deterministic_stratified_and_disjoint():
    problems_by_difficulty = {
        difficulty: [
            _make_problem(f"{difficulty.lower()}_{idx}", difficulty)
            for idx in range(5)
        ]
        for difficulty in DIFFICULTY_ORDER
    }

    train_a, holdout_a, meta_a = compas_phase2._split_problems_by_difficulty(
        problems_by_difficulty,
        seed=123,
    )
    train_b, holdout_b, meta_b = compas_phase2._split_problems_by_difficulty(
        problems_by_difficulty,
        seed=123,
    )

    assert meta_a == meta_b
    for difficulty in DIFFICULTY_ORDER:
        original_ids = {p.problem_id for p in problems_by_difficulty[difficulty]}
        train_ids_a = {p.problem_id for p in train_a[difficulty]}
        holdout_ids_a = {p.problem_id for p in holdout_a[difficulty]}
        train_ids_b = {p.problem_id for p in train_b[difficulty]}
        holdout_ids_b = {p.problem_id for p in holdout_b[difficulty]}

        assert train_ids_a == train_ids_b
        assert holdout_ids_a == holdout_ids_b
        assert train_ids_a.isdisjoint(holdout_ids_a)
        assert train_ids_a | holdout_ids_a == original_ids
        assert all(p.difficulty == difficulty for p in train_a[difficulty])
        assert all(p.difficulty == difficulty for p in holdout_a[difficulty])
        assert len(holdout_a[difficulty]) == 1


def test_structured_phase2_entrypoint_uses_separate_train_and_val_sets(monkeypatch):
    calls: list[dict] = []
    _install_fake_phase2_optimize(monkeypatch, calls)

    problems = [_make_problem(f"easy_{idx}", "Easy") for idx in range(5)]
    problems_by_difficulty = {"Easy": problems, "Medium": [], "Hard": []}
    token_budget_by_difficulty = {"Easy": 100, "Medium": 0, "Hard": 0}
    kwargs = dict(
        problems_by_difficulty=problems_by_difficulty,
        evaluate_func=lambda problem, config, n_samples: (0.0, 1, 0, 0, 0, {}),
        backend=None,
        model_id="model-a",
        token_budget_by_difficulty=token_budget_by_difficulty,
        dataset=SimpleNamespace(),
        experiment_name="exp",
        n_samples=1,
        seed=11,
        mini_batch_size=2,
        gate_batch_size=2,
        min_pass_delta=0.01,
    )
    result = compas_phase2.run_compas_phase2_search(**kwargs)

    assert len(calls) == 1
    call = calls[0]
    train_ids = set(_problem_ids(call["trainset"]))
    val_ids = set(_problem_ids(call["valset"]))
    assert call["trainset"] is not call["valset"]
    assert train_ids.isdisjoint(val_ids)
    assert set(_problem_ids(call["adapter"].holdout_problems)) == val_ids

    split_meta = result[4]["Easy"]
    assert split_meta["gate_enabled"] is True
    assert split_meta["n_holdout"] >= 1
    assert set(split_meta["holdout_problem_ids"]) == val_ids


def test_run_compas_search_persists_phase2_split_metadata(monkeypatch):
    old_examples = runner.load_mbpp_few_shot_examples
    old_dataset = runner.get_dataset
    old_create_eval = runner.create_evaluator
    old_assert_valid = runner.assert_v3_model_valid if hasattr(runner, "assert_v3_model_valid") else None

    train_problems = [
        _make_problem("easy_func_0", "Easy"),
        _make_problem("easy_func_1", "Easy"),
        _make_problem("easy_stdin_0", "Easy"),
    ]
    train_problems[0].test_type = "functional"
    train_problems[0].starter_code = "def solve():\n    pass"
    train_problems[1].test_type = "functional"
    train_problems[1].starter_code = "def solve():\n    pass"
    train_problems[2].test_type = "stdin"
    train_problems[2].starter_code = None

    def fake_run_compas_phase2_search(**kwargs):
        difficulty = next(iter(kwargs["problems_by_difficulty"]))
        problems = kwargs["problems_by_difficulty"][difficulty]
        split_meta = {
            difficulty: {
                "seed": 99,
                "holdout_ratio": 0.2,
                "n_total": len(problems),
                "n_train": len(problems) - 1,
                "n_holdout": 1,
                "train_problem_ids": [problem.problem_id for problem in problems[:-1]],
                "holdout_problem_ids": [problems[-1].problem_id],
                "gate_enabled": True,
            }
        }
        return (
            {difficulty: []},
            {f"difficulty_{difficulty}": []},
            {},
            {difficulty: 0},
            split_meta,
        )

    monkeypatch.setattr(runner, "load_mbpp_few_shot_examples", lambda n=3: [])
    monkeypatch.setattr(runner, "get_dataset", lambda: SimpleNamespace())
    monkeypatch.setattr(runner, "create_evaluator", lambda **kwargs: (lambda p, c, n: (0.0, 0, 0, 0.0, "")))
    monkeypatch.setattr(compas_phase2, "run_compas_phase2_search", fake_run_compas_phase2_search)
    monkeypatch.setattr("src.config.assert_v3_model_valid", lambda model_id: None)

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            runner.run_compas_search(
                train_problems=train_problems,
                model_pool=["model-a"],
                n_samples=1,
                output_dir=tmpdir,
                seed=5,
                max_tokens=10,
                stage1_budget_share=0.0,
                experiment_name="exp",
                problem_type="functional",
                backend=None,
            )

            with open(f"{tmpdir}/metadata.json", encoding="utf-8") as fh:
                metadata = json.load(fh)

            group_meta = metadata["phase2"]["by_group"]["difficulty_Easy__type_functional"]
            split = group_meta["split"]
            assert split["gate_enabled"] is True
            assert split["n_total"] == 2
            assert metadata["problem_assignments"]["easy_func_0"]["group_id"] == "difficulty_Easy__type_functional"
            assert metadata["problem_assignments"]["easy_stdin_0"]["group_id"] == "difficulty_Easy__type_stdin"
            assert metadata["problem_assignments"]["easy_stdin_0"]["test_type"] == "stdin"
    finally:
        runner.load_mbpp_few_shot_examples = old_examples
        runner.get_dataset = old_dataset
        runner.create_evaluator = old_create_eval
        if old_assert_valid is not None:
            runner.assert_v3_model_valid = old_assert_valid


def test_joint_module_selector_is_fixed_single_update():
    first = compas_phase2._joint_module_selector(None, None, None, 0, {})
    second = compas_phase2._joint_module_selector(None, None, None, 0, {})
    assert first == ["instruction", "temperature", "top_p", "frequency_penalty"]
    assert second == first


def test_seed_candidate_from_history_row_uses_complete_defaults():
    ip = "Write a Python function that satisfies the following requirement:"
    row = {
        "config_id": "deepseek-v3.2__zero_shot__single_pass__t0.0_p0.75_f0.0",
        "instruction_prefix": ip,
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    cand = compas_phase2._seed_candidate_from_history_row(row)
    assert cand is not None
    # Old packs with instruction_prefix should be loaded into instruction field
    assert cand["instruction"] == ip
    assert cand["temperature"] == 0.0


def test_joint_gate_accepts_only_when_extra_solved_reaches_threshold(monkeypatch):
    holdout = [_make_problem("holdout_0", "Easy"), _make_problem("holdout_1", "Easy")]
    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[
            _make_problem("train_0", "Easy"),
            _make_problem("seed_fail", "Easy"),
            _make_problem("seed_succ", "Easy"),
        ],
        evaluate_func=lambda problem, config, n_samples: (0.0, 0, 0, 0, 0, {}),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=holdout,
        gate_batch_size=2,
        gate_min_extra_solved=1,
        round_trace_dump=False,
    )
    adapter._last_batch = [compas_phase2._problem_record(_make_problem("train_0", "Easy"))]

    parent_candidate = {
        "instruction": "old instruction",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }

    def fake_reflect_v3_joint(_backend, **kwargs):
        cand = dict(kwargs["current_candidate"])
        cand["instruction"] = "new instruction"
        return cand, 0, 0.0, False, {"ok": True}

    def fake_evaluate(batch, candidate, capture_traces=False):
        del capture_traces
        is_parent = candidate["instruction"] == "old instruction"
        scores = [1.0, 0.0] if is_parent else [1.0, 1.0]
        return SimpleNamespace(
            outputs=["ok" for _ in batch],
            scores=scores,
            trajectories=[
                {
                    "problem_id": _problem_ids([item])[0],
                    "error_msg": "",
                    "problem_desc": "desc",
                    "generated_code": "code",
                    "tokens": 10,
                    "runtime_s": 0.1,
                }
                for item in batch
            ],
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.evaluate = fake_evaluate

    reflective_dataset = {
        "joint": [
            {"problem_id": "p0", "test_pass_ratio": 0.0, "success": False},
            {"problem_id": "p1", "test_pass_ratio": 1.0, "success": True},
        ]
    }

    updated = adapter.propose_new_texts(parent_candidate, reflective_dataset, ["instruction"])
    assert updated["instruction"] == "new instruction"
    assert any(row.get("accepted") is True and row.get("extra_solved") == 1 for row in adapter.change_log)


def test_joint_gate_rejects_when_no_extra_solved(monkeypatch):
    holdout = [_make_problem("holdout_0", "Easy"), _make_problem("holdout_1", "Easy")]
    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[
            _make_problem("train_0", "Easy"),
            _make_problem("seed_fail", "Easy"),
            _make_problem("seed_succ", "Easy"),
        ],
        evaluate_func=lambda problem, config, n_samples: (0.0, 0, 0, 0, 0, {}),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=holdout,
        gate_batch_size=2,
        gate_min_extra_solved=1,
        round_trace_dump=False,
    )
    adapter._last_batch = [compas_phase2._problem_record(_make_problem("train_0", "Easy"))]

    parent_candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }

    def fake_reflect_v3_joint(_backend, **kwargs):
        cand = dict(kwargs["current_candidate"])
        cand["reasoning_instruction"] = "new reasoning"
        cand["constraints"] = "new constraints"
        return cand, 0, 0.0, False, {"ok": True}

    def fake_evaluate(batch, candidate, capture_traces=False):
        del candidate, capture_traces
        return SimpleNamespace(
            outputs=["ok" for _ in batch],
            scores=[0.5 for _ in batch],  # better ratio possible elsewhere, but solved count stays 0
            trajectories=[
                {
                    "problem_id": _problem_ids([item])[0],
                    "error_msg": "failed",
                    "problem_desc": "desc",
                    "generated_code": "code",
                    "tokens": 10,
                    "runtime_s": 0.1,
                }
                for item in batch
            ],
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.evaluate = fake_evaluate

    reflective_dataset = {
        "joint": [{"problem_id": "p0", "test_pass_ratio": 0.0, "success": False}]
    }

    updated = adapter.propose_new_texts(parent_candidate, reflective_dataset, ["reasoning_instruction"])
    assert updated["reasoning_instruction"] == "old reasoning"
    assert updated["constraints"] == "old constraints"
    assert any(row.get("accepted") is False and row.get("extra_solved") == 0 for row in adapter.change_log)


def test_sample_gate_batch_draws_only_from_holdout_and_not_current_batch():
    # Ported from the pre-phase2 legacy adapter's holdout-isolation test
    # (dropped during the phase2 rename because it targeted the now-removed
    # legacy CodeGenGEPAAdapterV3 subclass). The legacy test drove a full
    # propose_new_texts() call and asserted a specific evaluate()-call
    # sequence; that sequence no longer holds against the current, more
    # elaborate CodeGenPhase2AdapterJoint.propose_new_texts (it legitimately
    # re-evaluates current-batch problems for separate best-seen bookkeeping,
    # which is not a holdout leak). The actual holdout-isolation guarantee
    # lives in the standalone _sample_gate_batch helper that propose_new_texts
    # calls to build its gate batch — test that contract directly instead,
    # which is both simpler and robust to orchestration changes.
    train = [compas_phase2._problem_record(_make_problem(f"train_{i}", "Medium")) for i in range(3)]
    holdout = [_make_problem(f"holdout_{i}", "Medium") for i in range(6)]
    current_batch = train[:2]

    rng = random.Random(7)
    gate_problems = compas_phase2._sample_gate_batch(holdout, current_batch, 3, rng)

    current_ids = {item["problem_id"] for item in current_batch}
    holdout_ids = {p.problem_id for p in holdout}
    gate_ids = {p.problem_id for p in gate_problems}

    assert len(gate_problems) <= 3
    assert gate_ids.issubset(holdout_ids)
    assert gate_ids.isdisjoint(current_ids)

    # Also confirm every problem tried across a batch small enough not to
    # need sampling still respects the same isolation guarantee.
    small_holdout = holdout[:2]
    gate_problems_small = compas_phase2._sample_gate_batch(small_holdout, current_batch, 3, rng)
    gate_ids_small = {p.problem_id for p in gate_problems_small}
    assert gate_ids_small.issubset({p.problem_id for p in small_holdout})
    assert gate_ids_small.isdisjoint(current_ids)


def test_joint_reflection_includes_pattern_cards_and_seed_history_priors(monkeypatch):
    group_id = "difficulty_Easy__type_functional"
    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[
            _make_problem("train_0", "Easy"),
            _make_problem("seed_fail", "Easy"),
            _make_problem("seed_succ", "Easy"),
        ],
        evaluate_func=lambda problem, config, n_samples: (0.0, 0, 0, 0, 0, {}),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=[],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=False,
        difficulty_group="Easy",
        problem_type="functional",
        history_pack_by_group={
            group_id: [
                {
                    "problem_id": "seed_fail",
                    "problem_desc": "seed fail desc",
                    "generated_code": "code",
                    "error_msg": "err",
                    "test_pass_ratio": 0.0,
                    "tokens": 111,
                    "runtime_s": 0.1,
                    "success": False,
                },
                {
                    "problem_id": "seed_succ",
                    "problem_desc": "seed succ desc",
                    "generated_code": "code",
                    "error_msg": "",
                    "test_pass_ratio": 1.0,
                    "tokens": 99,
                    "runtime_s": 0.1,
                    "success": True,
                },
            ]
        },
    )
    adapter._last_batch = [compas_phase2._problem_record(_make_problem("train_0", "Easy"))]

    parent_candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }

    captured: dict = {}

    def fake_reflect_v3_joint(_backend, **kwargs):
        captured["failures"] = list(kwargs.get("failure_examples") or [])
        captured["successes"] = list(kwargs.get("success_examples") or [])
        captured["history"] = list(kwargs.get("static_history_records") or [])
        # Keep candidate unchanged so no gate evaluation path is needed.
        return dict(kwargs["current_candidate"]), 0, 0.0, False, {"ok": True}

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    reflective_dataset = {"joint": []}
    updated = adapter.propose_new_texts(parent_candidate, reflective_dataset, ["reasoning_instruction"])
    assert updated["reasoning_instruction"] == "old reasoning"
    assert isinstance(captured["failures"], list)
    assert captured["successes"] == []
    assert any(r.get("problem_id") == "seed_fail" for r in captured["history"])
    assert any(r.get("problem_id") == "seed_succ" for r in captured["history"])


def test_reflect_v3_joint_includes_pattern_cards_and_prior_sections():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None
            self.sampling = None

        def call(self, messages, sampling):
            self.messages = messages
            self.sampling = sampling
            return SimpleNamespace(
                text=(
                    '{"reasoning_instruction":"updated reasoning",'
                    '"constraints":"updated constraints",'
                    '"temperature":0.0,"top_p":0.75,"frequency_penalty":0.0}'
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    candidate = {
        "instruction": "old instruction",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    failure_examples = [
        {
            "problem_id": "fail_1",
            "problem_desc": "empty input boundary issue",
            "generated_code": "code",
            "error_msg": "IndexError",
            "test_pass_ratio": 0.0,
            "tokens": 100,
            "runtime_s": 0.1,
            "success": False,
        }
    ]
    success_examples = [
        {
            "problem_id": "succ_1",
            "problem_desc": "simple greedy solution",
            "generated_code": "code",
            "error_msg": "",
            "test_pass_ratio": 1.0,
            "tokens": 42,
            "runtime_s": 0.1,
            "success": True,
        }
    ]
    static_history_records = [
        {
            "problem_id": "seed_1",
            "problem_desc": "historical win",
            "generated_code": "code",
            "error_msg": "",
            "test_pass_ratio": 1.0,
            "tokens": 33,
            "runtime_s": 0.1,
            "success": True,
            "config_id": "deepseek-v3.2__phase2__single_pass__t0.0_p0.75_f0.0__ip44819b6c",
            "gain_over_default": 0.2,
            "support_count": 2,
        }
    ]
    change_ledger = [
        {
            "round": 4,
            "accepted": True,
            "mini_ratio": 0.2,
            "gate_ratio": 0.3,
            "extra_solved": 1,
            "gate_reason": "score_gain",
            "target_value": "payload",
        }
    ]
    pareto_front = [
        {
            "round": 4,
            "score": 0.3,
            "cost": 42.0,
            "mini_ratio": 0.2,
            "gate_ratio": 0.3,
            "target_value": "payload",
        }
    ]

    updated, _, _, _, debug = compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=candidate,
        failure_examples=failure_examples,
        success_examples=success_examples,
        static_history_records=static_history_records,
        change_ledger=change_ledger,
        current_pareto_front=pareto_front,
        difficulty_group="Easy",
        problem_type="functional",
        max_failures=2,
        max_successes=2,
    )

    # Backend returned {"reasoning_instruction": ...} which is now ignored;
    # "instruction" key is missing so current_candidate's instruction is kept.
    assert updated["instruction"] == "old instruction"
    assert backend.messages is not None
    user_content = backend.messages[1]["content"]
    assert "History Summary" in user_content
    assert "Selected Feedback Signals From History" in user_content
    assert "Reference History (top-5, difficulty+type)" not in user_content
    assert "Current Pareto Front" in user_content
    assert "Target group: difficulty=Easy, type=functional." in user_content
    assert "Protected Successes From Current Mini-Batch" in user_content
    assert "prob=succ_1" in user_content
    assert "passing_tests=[]" in user_content
    assert "Keep the instruction under 1600 characters" in user_content
    assert "Problem Catalog:" not in user_content
    assert "prob=fail_1" in user_content
    assert "empty input boundary issue" not in user_content
    assert "historical win" not in user_content
    assert "mini_batch_mean_test_pass_ratio=0.20" in user_content
    assert "validation_batch_mean_test_pass_ratio=0.30" in user_content
    assert "pareto_primary_pass_ratio=0.30" in user_content
    assert "pareto_token_cost=42.0" in user_content
    assert "sampling=t=0.00 p=0.75 f=0.00" in user_content
    assert debug["request_summary"]["successes_protected"] == 1
    assert "Allowed temperature values:" in user_content
    assert "Allowed top_p values:" in user_content
    assert "Allowed frequency_penalty values:" in user_content
    assert "mini_ratio=" not in user_content
    assert "gate_ratio=" not in user_content
    assert "target_value=" not in user_content
    assert "HistAggregate" not in user_content
    assert "HistSuccess" not in user_content
    assert "HistFailure" not in user_content
    assert "PromptSummary:" not in user_content
    assert "config_id=" not in user_content
    assert "sampling=[missing]" in user_content
    assert "t=None p=None f=None" not in user_content
    assert "Instruction:" in user_content
    assert "Provide complete JSON fields" in user_content
    assert "Target=joint" not in user_content
    assert "Successes:" not in user_content
    assert "Code Catalog:" not in user_content
    assert "Failure Detail Catalog:" not in user_content
    assert "fail_code=" not in user_content
    assert debug["request_summary"]["static_history"] == 1
    assert debug["request_summary"]["static_history_selected"] == 1
    assert debug["request_summary"]["prompt_chars"] > 0
    assert debug["static_history_selection"]["selected"] == 1
    assert debug["static_history_selection"]["cards"][0]["problem_id"] == "seed_1"
    assert debug["request_summary"]["pareto_front"] == 1


def test_select_static_history_records_prefers_useful_evidence_not_first_rows(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_STATIC_HISTORY_MAX", "3")
    rows = [
        {
            "problem_id": "infra_first",
            "test_pass_ratio": 0.0,
            "error_msg": "api_error",
            "fail_kind": "infra",
            "generated_code": "",
        },
        {
            "problem_id": "weak_no_patch",
            "test_pass_ratio": 0.0,
            "error_msg": "no_patch",
            "generated_code": "",
        },
        {
            "problem_id": "bad_patch_rich",
            "test_pass_ratio": 0.0,
            "error_msg": "tests_failed",
            "generated_code": "diff --git a/pkg/x.py b/pkg/x.py\n+bad",
            "failing_tests": ["test_target"],
            "test_output_snippet": "AssertionError: target mismatch",
        },
            {
                "problem_id": "fixed_one",
                "source_kind": "phase2_mini_parent",
                "test_pass_ratio": 0.0,
            "error_msg": "tests_failed",
            "generated_code": "diff --git a/pkg/y.py b/pkg/y.py\n+bad",
            "failing_tests": ["test_fixed"],
            "test_output_snippet": "AssertionError: old",
        },
            {
                "problem_id": "fixed_one",
                "source_kind": "phase2_mini_candidate",
                "test_pass_ratio": 1.0,
            "error_msg": "passed",
            "generated_code": "diff --git a/pkg/y.py b/pkg/y.py\n+good",
            "passing_tests": ["test_fixed"],
        },
            {
                "problem_id": "regression_one",
                "source_kind": "phase2_mini_parent",
                "test_pass_ratio": 1.0,
            "error_msg": "passed",
            "generated_code": "diff --git a/pkg/z.py b/pkg/z.py\n+good",
            "passing_tests": ["test_keep"],
        },
            {
                "problem_id": "regression_one",
                "source_kind": "phase2_mini_candidate",
                "test_pass_ratio": 0.0,
            "error_msg": "tests_failed",
            "generated_code": "diff --git a/pkg/z.py b/pkg/z.py\n+regress",
            "failing_tests": ["test_keep"],
        },
    ]

    selected, meta = compas_phase2._select_static_history_records(
        rows,
        current_failures=[
            {
                "problem_id": "mini",
                "test_pass_ratio": 0.0,
                "generated_code": "diff --git a/pkg/x.py b/pkg/x.py\n+bad",
                "failing_tests": ["test_target"],
                "test_output_snippet": "AssertionError: target mismatch",
            }
        ],
        dominant_failure="bad_patch",
    )

    ids = [row["problem_id"] for row in selected]
    selected_roles = {row["_history_role"] for row in selected}
    assert len(selected) == 3
    assert "infra_first" not in ids
    assert "bad_patch_rich" in ids
    assert "fixed_one" in ids
    assert "regression_one" in ids
    assert "fixed_failure" in selected_roles
    assert "regression_to_avoid" in selected_roles
    assert meta["available"] == len(rows)
    assert meta["selected"] == 3
    assert meta["roles"]["fixed_failure"] == 1


def test_reflect_v3_joint_history_instruction_dedupe_and_missing():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None

        def call(self, messages, sampling):
            self.messages = messages
            return SimpleNamespace(
                text=(
                    '{"reasoning_instruction":"updated reasoning",'
                    '"constraints":"updated constraints",'
                    '"temperature":0.0,"top_p":0.75,"frequency_penalty":0.0}'
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    candidate = {
        "instruction": "old instruction",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    failure_examples = [
        {
            "problem_id": "fail_1",
            "problem_desc": "desc",
            "error_msg": "IndexError",
            "test_pass_ratio": 0.0,
            "tokens": 100,
            "runtime_s": 0.1,
            "success": False,
        }
    ]
    static_history_records = [
        {"config_id": "cfg_1", "instruction_prefix": "same inst", "pass_rate_unique_problem": 0.9, "avg_tokens_unique_problem": 100, "avg_runtime_unique_problem": 1.0, "n_unique_problems": 3, "group_size": 3, "coverage": 1.0, "support_count": 3, "aggregate_over_group": True},
        {"config_id": "cfg_2", "instruction_prefix": "same inst", "pass_rate_unique_problem": 0.85, "avg_tokens_unique_problem": 110, "avg_runtime_unique_problem": 1.1, "n_unique_problems": 3, "group_size": 3, "coverage": 1.0, "support_count": 2, "aggregate_over_group": True},
        {"config_id": "cfg_3", "instruction_prefix": "", "pass_rate_unique_problem": 0.8, "avg_tokens_unique_problem": 120, "avg_runtime_unique_problem": 1.2, "n_unique_problems": 3, "group_size": 3, "coverage": 1.0, "support_count": 1, "aggregate_over_group": True},
    ]

    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=candidate,
        failure_examples=failure_examples,
        success_examples=[],
        static_history_records=static_history_records,
        change_ledger=[],
        current_pareto_front=[],
        difficulty_group="Easy",
        problem_type="functional",
    )
    user_content = backend.messages[1]["content"]
    assert "Instruction: same inst" in user_content
    assert "Instruction: [same as #1]" in user_content

    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=candidate,
        failure_examples=failure_examples,
        success_examples=[],
        static_history_records=[{"config_id": "cfg_x", "instruction_prefix": "", "aggregate_over_group": True}],
        change_ledger=[],
        current_pareto_front=[],
        difficulty_group="Easy",
        problem_type="functional",
    )
    user_content2 = backend.messages[1]["content"]
    assert "Instruction: [missing]" in user_content2


def test_reflect_v3_joint_history_instruction_falls_back_from_config_id_template():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None

        def call(self, messages, sampling):
            self.messages = messages
            return SimpleNamespace(
                text=(
                    '{"reasoning_instruction":"updated reasoning",'
                    '"constraints":"updated constraints",'
                    '"temperature":0.0,"top_p":0.75,"frequency_penalty":0.0}'
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    failure_examples = [
        {
            "problem_id": "fail_1",
            "problem_desc": "desc",
            "error_msg": "tests_failed",
            "test_pass_ratio": 0.0,
            "tokens": 100,
            "runtime_s": 0.1,
            "success": False,
        }
    ]
    static_history_records = [
        {"config_id": "deepseek-v3.2__zero_shot__single_pass__t0.0_p0.75_f0.0", "instruction_prefix": "", "aggregate_over_group": True},
    ]

    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=candidate,
        failure_examples=failure_examples,
        success_examples=[],
        static_history_records=static_history_records,
        change_ledger=[],
        current_pareto_front=[],
        difficulty_group="Easy",
        problem_type="functional",
    )
    user_content = backend.messages[1]["content"]
    assert "ReasoningInstruction: [missing]" not in user_content
    assert "Write a Python function that satisfies the following requirement:" in user_content


def test_reflect_v3_joint_failure_details_skip_empty_and_unknown_fail_code():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None

        def call(self, messages, sampling):
            self.messages = messages
            return SimpleNamespace(
                text=(
                    '{"reasoning_instruction":"updated reasoning",'
                    '"constraints":"updated constraints",'
                    '"temperature":0.0,"top_p":0.75,"frequency_penalty":0.0}'
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    # Empty failure detail fields + passed-like message should not produce PASSED fail code.
    failure_examples = [
        {
            "problem_id": "fail_1",
            "problem_desc": "desc",
            "error_msg": "passed",
            "test_pass_ratio": 0.0,
            "tokens": 100,
            "runtime_s": 0.1,
            "success": False,
            "fail_code": "",
            "fail_case_idx": None,
            "expected_snippet": "",
            "predicted_snippet": "",
            "exception_type": "",
            "exception_msg": "",
        }
    ]

    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=candidate,
        failure_examples=failure_examples,
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
        difficulty_group="Easy",
        problem_type="functional",
    )
    user_content = backend.messages[1]["content"]
    assert "fail_code=PASSED" not in user_content
    assert "fail_code=UNKNOWN_FAIL" not in user_content
    assert "Failure Detail Catalog:" not in user_content
    assert "trace='unavailable" not in user_content
    assert "evaluator_status='passed'" in user_content

    # Partial failure detail should still be emitted.
    failure_examples[0]["exception_msg"] = "IndexError"
    failure_examples[0]["error_msg"] = "tests_failed"
    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=candidate,
        failure_examples=failure_examples,
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
        difficulty_group="Easy",
        problem_type="functional",
    )
    user_content2 = backend.messages[1]["content"]
    assert "runtime_exception='IndexError'" in user_content2


def test_propose_new_texts_injects_fallback_trace_for_selected_tests_failed(monkeypatch):
    problem = _make_problem("train_0", "Easy")

    # Return failed evaluation with empty trace detail fields.
    def _eval(_problem, _config, _n_samples):
        return (
            0.0,
            20,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": 0.0,
                "runtime_s": 0.12,
                "error_msg": "tests_failed",
                "fail_case_idx": None,
                "expected_snippet": "",
                "predicted_snippet": "",
                "exception_type": "",
                "exception_msg": "",
            },
        )

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[problem],
        evaluate_func=_eval,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=[],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=False,
        difficulty_group="Easy",
        problem_type="functional",
        reflect_max_failures=1,
        reflect_max_successes=0,
    )
    adapter._last_batch = [compas_phase2._problem_record(problem)]

    captured = {}

    def fake_reflect_v3_joint(_backend, **kwargs):
        failures = list(kwargs.get("failure_examples") or [])
        captured["failure_examples"] = failures
        return dict(kwargs["current_candidate"]), 0, 0.0, False, {"ok": True}

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)

    candidate = {
        "system_role": "role",
        "reasoning_instruction": "reasoning",
        "constraints": "constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    adapter.propose_new_texts(candidate, {"joint": []}, ["reasoning_instruction"])

    failures = captured.get("failure_examples") or []
    assert len(failures) == 1
    assert failures[0]["fail_case_idx"] == -1
    assert failures[0]["fail_kind"] == "unknown"
    assert str(failures[0].get("exception_msg") or "").strip() != ""


def test_joint_seed_history_is_read_only_across_rounds(monkeypatch):
    original_seed = [
        {
            "problem_id": "seed_fail",
            "problem_desc": "seed fail desc",
            "generated_code": "code",
            "error_msg": "err",
            "test_pass_ratio": 0.0,
            "tokens": 111,
            "runtime_s": 0.1,
            "success": False,
        }
    ]

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[_make_problem("train_0", "Easy")],
        evaluate_func=lambda problem, config, n_samples: (0.0, 0, 0, 0, 0, {}),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=[],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=False,
        difficulty_group="Easy",
        problem_type="functional",
        history_pack_by_group={"difficulty_Easy__type_functional": original_seed},
    )
    adapter._last_batch = [compas_phase2._problem_record(_make_problem("train_0", "Easy"))]

    parent_candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }

    def fake_reflect_v3_joint(_backend, **kwargs):
        # No mutation accepted; this should still not mutate seed history records.
        return dict(kwargs["current_candidate"]), 0, 0.0, False, {"ok": True}

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(parent_candidate, {"joint": []}, ["reasoning_instruction"])

    # Adapter keeps its own normalized copy; caller-provided seed payload remains untouched.
    assert original_seed == [
        {
            "problem_id": "seed_fail",
            "problem_desc": "seed fail desc",
            "generated_code": "code",
            "error_msg": "err",
            "test_pass_ratio": 0.0,
            "tokens": 111,
            "runtime_s": 0.1,
            "success": False,
        }
    ]


def test_joint_round_trace_compact_mode_omits_full_prompt_and_raw(tmp_path, monkeypatch):
    train_problem = _make_problem("train_0", "Easy")
    trace_path = str(tmp_path / "phase2_joint_rounds_easy.jsonl")

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        evaluate_func=lambda problem, config, n_samples: (
            0.0,
            20,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": 0.0,
                "runtime_s": 0.12,
                "error_msg": "tests_failed",
                "fail_case_idx": 1,
                "expected_snippet": "A",
                "predicted_snippet": "B",
                "exception_type": "",
                "exception_msg": "",
            },
        ),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=[],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=True,
        round_trace_mode="compact",
        round_trace_full_on_error=True,
        trace_path=trace_path,
        difficulty_group="Easy",
        problem_type="functional",
        history_pack_by_group={
            "difficulty_Easy__type_functional": [
                {
                    "config_id": "cfg_a",
                    "pass_rate_unique_problem": 0.8,
                    "avg_tokens_unique_problem": 100,
                    "avg_runtime_unique_problem": 1.0,
                    "support_count": 3,
                    "temperature": 0.0,
                    "top_p": 0.75,
                    "frequency_penalty": 0.0,
                    "reasoning_instruction": "seed reasoning",
                    "system_role": "role",
                    "constraints": "constraints",
                    "output_format": "output",
                }
            ]
        },
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    parent_candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }

    def fake_reflect_v3_joint(_backend, **kwargs):
        del kwargs
        return (
            dict(parent_candidate),
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Easy",
                "problem_type": "functional",
                "request_summary": {"failures": 1},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "parse_error": None,
                "parsed": {"reasoning_instruction": "x", "constraints": "y", "temperature": 0.0, "top_p": 0.75, "frequency_penalty": 0.0},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "{\"ok\":true}",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(parent_candidate, {"joint": []}, ["reasoning_instruction"])

    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert len(rows) == 2
    assert rows[0]["stage"] == "proposal_before_eval"
    row = rows[-1]
    assert row["stage"] == "decision_after_eval"
    assert "reflection_feed_summary" in row
    assert row["reflection_feed_summary"]["failures_selected"]
    assert "n_failures_with_case_idx" in row["reflection_feed_summary"]
    assert "n_failures_with_input_snippet" in row["reflection_feed_summary"]
    rd = row["reflect_debug"]
    assert rd["full_snapshot_included"] is False
    assert "prompt_input" not in rd
    assert "raw_text" not in rd
    assert rd.get("prompt_hash")
    assert rd.get("raw_hash")


def test_joint_round_trace_compact_mode_includes_full_snapshot_on_parse_error(tmp_path, monkeypatch):
    train_problem = _make_problem("train_0", "Easy")
    trace_path = str(tmp_path / "phase2_joint_rounds_easy.jsonl")

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        evaluate_func=lambda problem, config, n_samples: (0.0, 20, 1, 0.1, 0, {"test_pass_ratio": 0.0, "error_msg": "tests_failed"}),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=[],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=True,
        round_trace_mode="compact",
        round_trace_full_on_error=True,
        trace_path=trace_path,
        difficulty_group="Easy",
        problem_type="functional",
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    parent_candidate = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }

    def fake_reflect_v3_joint(_backend, **kwargs):
        del kwargs
        return (
            dict(parent_candidate),
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Easy",
                "problem_type": "functional",
                "request_summary": {"failures": 1},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "parse_error": "json_parse_failed",
                "parsed": {},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "bad-json",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(parent_candidate, {"joint": []}, ["reasoning_instruction"])

    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert len(rows) == 2
    assert rows[0]["stage"] == "proposal_before_eval"
    rd = rows[-1]["reflect_debug"]
    assert rd["full_snapshot_included"] is True
    assert rd["prompt_input"]["system"] == "sys text"
    assert rd["raw_text"] == "bad-json"


def test_joint_round_trace_checkpoints_proposal_before_candidate_eval(tmp_path, monkeypatch):
    train_problem = _make_problem("train_0", "Easy")
    holdout_problem = _make_problem("gate_0", "Easy")
    trace_path = str(tmp_path / "phase2_joint_rounds_easy.jsonl")

    def evaluate_func(problem, config, n_samples):
        del config, n_samples
        return (
            0.0,
            20,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": 0.0,
                "error_msg": "tests_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": ["test_bug"],
                "test_output_snippet": "AssertionError: expected 1 got 0",
            },
        )

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        holdout_problems=[holdout_problem],
        evaluate_func=evaluate_func,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        gate_batch_size=1,
        gate_min_extra_solved=0,
        round_trace_dump=True,
        round_trace_mode="full",
        trace_path=trace_path,
        difficulty_group="Easy",
        problem_type="functional",
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    def fake_reflect_v3_joint(_backend, **kwargs):
        updated = dict(kwargs["current_candidate"])
        updated["instruction"] = "inspect the failing test and make one minimal source edit"
        return (
            updated,
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Easy",
                "problem_type": "functional",
                "request_summary": {"failures": 1, "successes_protected": 0},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "parse_error": None,
                "parsed": {"instruction": updated["instruction"]},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "{\"instruction\":\"x\"}",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(
        {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0},
        {"joint": []},
        ["instruction"],
    )

    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert rows[0]["stage"] == "proposal_before_eval"
    assert rows[0]["proposal_evaluated"] is False
    assert rows[0]["accepted"] is None
    assert rows[0]["proposed_candidate"]["instruction"].startswith("inspect the failing test")
    assert rows[-1]["stage"] == "decision_after_eval"
    assert rows[-1]["proposal_evaluated"] is True


def test_joint_can_accept_mini_gain_when_gate_unavailable_with_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_ACCEPT_MINI_IMPROVEMENT_WITHOUT_GATE", "1")
    monkeypatch.setenv("COMPAS_PHASE2_NO_GATE_MIN_EXTRA_SOLVED", "1")
    train_problem = _make_problem("train_0", "Easy")
    trace_path = str(tmp_path / "phase2_joint_rounds_easy.jsonl")

    def evaluate_func(problem, config, n_samples):
        del n_samples
        is_candidate = "minimal source edit" in str(config.instruction_prefix or "")
        score = 1.0 if is_candidate else 0.0
        return (
            score,
            100 if is_candidate else 120,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": score,
                "error_msg": "" if is_candidate else "tests_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+fixed" if is_candidate else "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": [] if is_candidate else ["test_bug"],
                "test_output_snippet": "" if is_candidate else "AssertionError: expected 1 got 0",
                "tokens": 100 if is_candidate else 120,
                "runtime_s": 0.1,
                "cost_source": "test",
            },
        )

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        holdout_problems=[],
        evaluate_func=evaluate_func,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=True,
        round_trace_mode="full",
        trace_path=trace_path,
        difficulty_group="Easy",
        problem_type="functional",
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    def fake_reflect_v3_joint(_backend, **kwargs):
        updated = dict(kwargs["current_candidate"])
        updated["instruction"] = "inspect the failing test and make one minimal source edit"
        return (
            updated,
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Easy",
                "problem_type": "functional",
                "request_summary": {"failures": 1, "successes_protected": 0},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "parse_error": None,
                "parsed": {"instruction": updated["instruction"]},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "{\"instruction\":\"x\"}",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(
        {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0},
        {"joint": []},
        ["instruction"],
    )

    assert adapter.target_perf_history[-1]["accepted"] is True
    assert adapter.target_perf_history[-1]["gate_reason"] == "mini_effectiveness_gain_no_gate_available"
    assert adapter.target_perf_history[-1]["extra_solved"] == 1
    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert rows[-1]["accepted"] is True
    assert rows[-1]["gate_reason"] == "mini_effectiveness_gain_no_gate_available"
    assert rows[-1]["gate_selection"]["accepted_without_gate"] is True


def test_easy_no_gate_accepts_single_mini_gain(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_ACCEPT_MINI_IMPROVEMENT_WITHOUT_GATE", "1")
    train_problem = _make_problem("train_0", "Easy")
    trace_path = str(tmp_path / "phase2_joint_rounds_easy.jsonl")

    def evaluate_func(problem, config, n_samples):
        del problem, n_samples
        is_candidate = "minimal source edit" in str(config.instruction_prefix or "")
        score = 1.0 if is_candidate else 0.0
        return (
            score,
            100 if is_candidate else 120,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": score,
                "error_msg": "" if is_candidate else "tests_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+fixed" if is_candidate else "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": [] if is_candidate else ["test_bug"],
                "test_output_snippet": "" if is_candidate else "AssertionError: expected 1 got 0",
                "tokens": 100 if is_candidate else 120,
                "runtime_s": 0.1,
                "cost_source": "test",
            },
        )

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        holdout_problems=[],
        evaluate_func=evaluate_func,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=True,
        round_trace_mode="full",
        trace_path=trace_path,
        difficulty_group="Easy",
        problem_type="functional",
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    def fake_reflect_v3_joint(_backend, **kwargs):
        updated = dict(kwargs["current_candidate"])
        updated["instruction"] = "inspect the failing test and make one minimal source edit"
        return (
            updated,
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Easy",
                "problem_type": "functional",
                "request_summary": {"failures": 1, "successes_protected": 0},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "parse_error": None,
                "parsed": {"instruction": updated["instruction"]},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "{\"instruction\":\"x\"}",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(
        {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0},
        {"joint": []},
        ["instruction"],
    )

    assert adapter.target_perf_history[-1]["accepted"] is True
    assert adapter.target_perf_history[-1]["gate_reason"] == "mini_effectiveness_gain_no_gate_available"
    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert rows[-1]["accepted"] is True
    assert rows[-1]["gate_reason"] == "mini_effectiveness_gain_no_gate_available"


def test_history_first_structured_prompt_materializes_candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_ACCEPT_MINI_IMPROVEMENT_WITHOUT_GATE", "1")
    monkeypatch.setenv("COMPAS_PHASE2_NO_GATE_MIN_EXTRA_SOLVED", "1")
    train_problem = _make_problem("train_structured", "Easy")
    trace_path = str(tmp_path / "phase2_joint_rounds_easy.jsonl")

    def evaluate_func(problem, config, n_samples):
        del problem, n_samples
        prompt = str(config.instruction_prefix or "")
        is_candidate = "Structured Test Instruction" in prompt
        score = 1.0 if is_candidate else 0.0
        return (
            score,
            100 if is_candidate else 120,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": score,
                "error_msg": "" if is_candidate else "tests_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+fixed" if is_candidate else "diff --git a/x.py b/x.py\n+bad",
                "failing_tests": [] if is_candidate else ["test_bug"],
                "test_output_snippet": "" if is_candidate else "AssertionError: expected 1 got 0",
                "tokens": 100 if is_candidate else 120,
                "runtime_s": 0.1,
                "cost_source": "test",
            },
        )

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        holdout_problems=[],
        evaluate_func=evaluate_func,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        gate_batch_size=1,
        gate_min_extra_solved=1,
        round_trace_dump=True,
        round_trace_mode="full",
        trace_path=trace_path,
        difficulty_group="Easy",
        problem_type="functional",
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    structured_prompt = {
        "system_prefix": "Structured Test Instruction for a precise bug-fixing agent.",
        "workflow_strategy": "Read the failing assertion, localize the source behavior, then edit minimally.",
        "localization_instruction": "Use expected and actual output to find the responsible helper.",
        "edit_instruction": "Make one complete source edit that fixes the observed mismatch.",
        "test_instruction": "Run the failing test and one nearby regression check.",
        "failure_recovery_instruction": "If the test still fails, compare expected and actual output once more.",
        "submission_instruction": "Submit a clean diff with only necessary changes.",
    }

    def fake_reflect_v3_joint(_backend, **kwargs):
        updated = dict(kwargs["current_candidate"])
        instruction, debug = compas_phase2._coerce_instruction_from_reflection(
            {"structured_prompt": structured_prompt},
            kwargs["current_candidate"],
            fix_instruction=False,
        )
        updated["instruction"] = instruction
        return (
            updated,
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Easy",
                "problem_type": "functional",
                "request_summary": {"failures": 1, "successes_protected": 0},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "instruction_validation": debug,
                "parse_error": None,
                "parsed": {"structured_prompt": structured_prompt},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "{\"structured_prompt\":{}}",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(
        {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0},
        {"joint": []},
        ["instruction"],
    )

    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert rows[0]["stage"] == "proposal_before_eval"
    assert "Structured Test Instruction" in rows[0]["proposed_candidate"]["instruction"]
    assert rows[-1]["stage"] == "decision_after_eval"
    assert rows[-1]["proposal_evaluated"] is True
    assert rows[-1]["accepted"] is True
    assert rows[-1]["mini_new_ratio"] == 1.0


def test_joint_accepts_mini_gain_failed_gate_for_replay_with_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_ACCEPT_MINI_GAIN_WITH_FAILED_GATE", "1")
    train_problem = _make_problem("train_gain", "Medium")
    gate_problem = _make_problem("gate_tie", "Medium")
    trace_path = str(tmp_path / "phase2_joint_rounds_medium.jsonl")

    def evaluate_func(problem, config, n_samples):
        del n_samples
        prompt = str(config.instruction_prefix or "")
        is_candidate = "minimal source edit" in prompt
        if problem.problem_id == "train_gain" and is_candidate:
            score = 1.0
        else:
            score = 0.0
        return (
            score,
            100 if is_candidate else 100,
            1,
            0.1,
            0,
            {
                "test_pass_ratio": score,
                "error_msg": "" if score >= 0.999 else "tests_failed",
                "generated_code": "diff --git a/x.py b/x.py\n+candidate" if is_candidate else "diff --git a/x.py b/x.py\n+parent",
                "failing_tests": [] if score >= 0.999 else ["test_bug"],
                "test_output_snippet": "" if score >= 0.999 else "AssertionError: expected 1 got 0",
                "tokens": 100,
                "runtime_s": 0.1,
                "cost_source": "test",
            },
        )

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[train_problem],
        holdout_problems=[gate_problem],
        evaluate_func=evaluate_func,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        gate_batch_size=1,
        gate_min_extra_solved=0,
        round_trace_dump=True,
        round_trace_mode="full",
        trace_path=trace_path,
        difficulty_group="Medium",
        problem_type="functional",
    )
    adapter._last_batch = [compas_phase2._problem_record(train_problem)]

    def fake_reflect_v3_joint(_backend, **kwargs):
        updated = dict(kwargs["current_candidate"])
        updated["instruction"] = "inspect the failing test and make one minimal source edit"
        return (
            updated,
            0,
            0.0,
            False,
            {
                "target": "joint",
                "difficulty_group": "Medium",
                "problem_type": "functional",
                "request_summary": {"failures": 1, "successes_protected": 0},
                "sampling_fallback": {"default_filled_fields": [], "invalid_fields": []},
                "parse_error": None,
                "parsed": {"instruction": updated["instruction"]},
                "prompt_input": {"system": "sys text", "user": "user text"},
                "raw_text": "{\"instruction\":\"x\"}",
            },
        )

    monkeypatch.setattr(compas_phase2, "reflect_v3_joint", fake_reflect_v3_joint)
    adapter.propose_new_texts(
        {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0},
        {"joint": []},
        ["instruction"],
    )

    rows = [json.loads(line) for line in open(trace_path, "r", encoding="utf-8") if line.strip()]
    assert rows[-1]["accepted"] is True
    assert rows[-1]["mini_parent_solved"] == 0
    assert rows[-1]["mini_new_solved"] == 1
    assert rows[-1]["gate_parent_solved"] == 0
    assert rows[-1]["gate_new_solved"] == 0
    assert rows[-1]["gate_reason"] == "mini_gain_gate_tie_replay_candidate"
    assert rows[-1]["gate_selection"]["accepted_failed_gate_for_replay"] is True


def test_parent_gate_evaluation_cache_reuses_same_parent_batch():
    problem = _make_problem("gate_0", "Easy")
    calls = []

    def evaluate_func(problem, config, n_samples):
        calls.append((problem.problem_id, config.config_id, n_samples))
        return (0.0, 20, 1, 0.1, 0, {"test_pass_ratio": 0.0, "error_msg": "tests_failed"})

    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[problem],
        holdout_problems=[],
        evaluate_func=evaluate_func,
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        round_trace_dump=False,
    )
    batch = [compas_phase2._problem_record(problem)]
    candidate = {"instruction": "", "temperature": 0.0, "top_p": 0.55, "frequency_penalty": 0.0}

    first = adapter._evaluate_parent_cached(batch, candidate, "gate_parent")
    second = adapter._evaluate_parent_cached(batch, candidate, "gate_parent")

    assert first is second
    assert len(calls) == 1


def test_sanitize_component_truncates_on_boundary_not_midword():
    raw = (
        "Write a complete, self-contained Python function that reads from standard input "
        "and prints to standard output. Do not include explanations outside the code block."
    )
    # Force truncation (raw is ~180 chars; set max to 120) and ensure no mid-word cut.
    import src.compas_phase2 as _phase2_mod
    original_max = _phase2_mod._INSTRUCTION_MAX_CHARS
    _phase2_mod._INSTRUCTION_MAX_CHARS = 120
    try:
        sanitized = compas_phase2._sanitize_instruction(raw, fallback="fallback text")
    finally:
        _phase2_mod._INSTRUCTION_MAX_CHARS = original_max
    assert "outside th" not in sanitized
    assert sanitized.endswith(("output.", "code block.", "code", "output"))


def test_reflect_v3_joint_enforces_instruction_budget():
    long_instruction = "Analyze constraints carefully. " * 120  # ~3600 chars, over 1600 limit

    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128

        def call(self, _messages, _sampling):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "instruction": long_instruction,
                        "temperature": 0.0,
                        "top_p": 0.75,
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    current = {
        "instruction": "old instruction",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    updated, *_ = compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
    )
    assert len(updated["instruction"]) <= compas_phase2._INSTRUCTION_MAX_CHARS


def test_reflect_v3_joint_sampling_fallback_missing_field_uses_default():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128

        def call(self, _messages, _sampling):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "reasoning_instruction": "new reasoning",
                        "constraints": "new constraints",
                        "temperature": 0.0,
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    current = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.4,
        "top_p": 0.55,
        "frequency_penalty": -0.1,
    }
    updated, _, _, _, debug = compas_phase2.reflect_v3_joint(
        FakeBackend(),
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
    )
    assert updated["temperature"] == 0.0
    assert updated["frequency_penalty"] == 0.0
    assert updated["top_p"] == 0.55
    assert "top_p" in debug["sampling_fallback"]["default_filled_fields"]


def test_reflect_v3_joint_sampling_fallback_invalid_field_uses_default():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128

        def call(self, _messages, _sampling):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "reasoning_instruction": "new reasoning",
                        "constraints": "new constraints",
                        "temperature": 0.0,
                        "top_p": "bad",
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    current = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.2,
        "top_p": 0.55,
        "frequency_penalty": -0.1,
    }
    updated, _, _, _, debug = compas_phase2.reflect_v3_joint(
        FakeBackend(),
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
    )
    assert updated["top_p"] == 0.55
    assert "top_p" in debug["sampling_fallback"]["default_filled_fields"]
    assert "top_p" in debug["sampling_fallback"]["invalid_fields"]


def test_reflect_v3_joint_sampling_complete_json_keeps_all_fields():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128

        def call(self, _messages, _sampling):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "reasoning_instruction": "new reasoning",
                        "constraints": "new constraints",
                        "temperature": 0.0,
                        "top_p": 0.75,
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    current = {
        "system_role": "role",
        "reasoning_instruction": "old reasoning",
        "constraints": "old constraints",
        "output_format": "fmt",
        "temperature": 0.2,
        "top_p": 0.55,
        "frequency_penalty": -0.1,
    }
    updated, _, _, _, debug = compas_phase2.reflect_v3_joint(
        FakeBackend(),
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
    )
    assert updated["temperature"] == 0.0
    assert updated["top_p"] == 0.75
    assert updated["frequency_penalty"] == 0.0
    assert debug["sampling_fallback"]["default_filled_fields"] == []


def test_reflect_v3_joint_no_failures_placeholder():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None

        def call(self, messages, _sampling):
            self.messages = messages
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "reasoning_instruction": "new reasoning",
                        "constraints": "new constraints",
                        "temperature": 0.0,
                        "top_p": 0.75,
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    current = {
        "system_role": "",
        "reasoning_instruction": "",
        "constraints": "",
        "output_format": "",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    backend = FakeBackend()
    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=[],
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
    )
    user_content = backend.messages[1]["content"]
    assert "## Current Mini-Batch Failures (primary reflection signal)" in user_content
    assert "[no failure results yet]" in user_content


def test_reflect_v3_joint_keeps_distinct_failures_by_kind_and_input():
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None

        def call(self, messages, _sampling):
            self.messages = messages
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "reasoning_instruction": "new reasoning",
                        "constraints": "new constraints",
                        "temperature": 0.0,
                        "top_p": 0.75,
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    current = {
        "system_role": "",
        "reasoning_instruction": "",
        "constraints": "",
        "output_format": "",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
    }
    failures = [
        {
            "problem_id": "p1",
            "error_msg": "tests_failed",
            "test_pass_ratio": 0.0,
            "tokens": 100,
            "runtime_s": 0.1,
            "fail_kind": "wrong_answer",
            "fail_case_idx": 0,
            "fail_input_snippet": "1 2",
        },
        {
            "problem_id": "p1",
            "error_msg": "tests_failed",
            "test_pass_ratio": 0.0,
            "tokens": 100,
            "runtime_s": 0.1,
            "fail_kind": "runtime_exception",
            "fail_case_idx": 0,
            "fail_input_snippet": "3 4",
        },
    ]

    compas_phase2.reflect_v3_joint(
        backend,
        current_candidate=current,
        failure_examples=failures,
        success_examples=[],
        static_history_records=[],
        change_ledger=[],
        current_pareto_front=[],
    )
    user_content = backend.messages[1]["content"]
    assert "occurrences=2" not in user_content
    assert "kind=wrong_answer" in user_content
    assert "kind=runtime_exception" in user_content

def test_select_diverse_records_prefers_error_type_and_problem_diversity():
    failures = [
        {"problem_id": "p1", "error_msg": "IndexError", "test_pass_ratio": 0.0, "tokens": 900, "runtime_s": 2.0},
        {"problem_id": "p1", "error_msg": "IndexError", "test_pass_ratio": 0.0, "tokens": 800, "runtime_s": 1.8},
        {"problem_id": "p2", "error_msg": "TypeError", "test_pass_ratio": 0.0, "tokens": 700, "runtime_s": 1.0},
        {"problem_id": "p3", "error_msg": "Timeout exceeded", "test_pass_ratio": 0.0, "tokens": 600, "runtime_s": 5.0},
        {"problem_id": "p4", "error_msg": "tests_failed", "test_pass_ratio": 0.2, "tokens": 400, "runtime_s": 0.9},
    ]
    selected = compas_phase2._select_diverse_records(failures, limit=5, is_failure=True)
    assert len(selected) == 5
    selected_ids = [row["problem_id"] for row in selected]
    assert len(set(selected_ids[:4])) >= 3
    selected_types = {compas_phase2._error_type(row) for row in selected[:4]}
    assert len(selected_types) >= 3


def test_load_static_history_prefers_group_pack_and_is_type_aware():
    group_history = {
        "difficulty_Easy__type_functional": [
            {"problem_id": "f1", "test_pass_ratio": 1.0},
            {"problem_id": "f2", "test_pass_ratio": 0.0},
        ],
        "difficulty_Easy__type_stdin": [
            {"problem_id": "s1", "test_pass_ratio": 1.0},
        ],
    }
    adapter = compas_phase2.CodeGenPhase2AdapterJoint(
        problems=[_make_problem("s1", "Easy")],
        evaluate_func=lambda problem, config, n_samples: (0.0, 0, 0, 0, 0, {}),
        backend=None,
        model_id="model-a",
        n_samples=1,
        tokens_counter=[0],
        holdout_problems=[],
        round_trace_dump=False,
        difficulty_group="Easy",
        problem_type="stdin",
        history_pack_by_group=group_history,
    )
    loaded = adapter._load_static_history()
    assert len(loaded) == 1
    assert loaded[0]["problem_id"] == "s1"


def test_failure_rich_gate_batch_prefers_matching_evidence():
    holdout = [
        _make_problem("plain_fail", "Medium"),
        _make_problem("matching_bad_patch", "Medium"),
        _make_problem("timeout_fail", "Medium"),
    ]
    selected = compas_phase2._sample_failure_rich_gate_batch(
        holdout,
        current_batch=[],
        gate_batch_size=1,
        evidence_records=[
            {
                "problem_id": "plain_fail",
                "test_pass_ratio": 0.0,
                "error_msg": "evaluated_failed",
            },
            {
                "problem_id": "matching_bad_patch",
                "test_pass_ratio": 0.0,
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/pkg/models.py b/pkg/models.py",
                "failing_tests": ["test_model_choice"],
                "test_output_snippet": "AssertionError: expected blank choice",
            },
            {
                "problem_id": "timeout_fail",
                "test_pass_ratio": 0.0,
                "error_msg": "timeout",
            },
        ],
        current_failures=[
            {
                "problem_id": "mini_fail",
                "test_pass_ratio": 0.0,
                "error_msg": "evaluated_failed",
                "failing_tests": ["test_model_choice"],
            }
        ],
        dominant_failure="bad_patch",
    )

    assert _problem_ids(selected) == ["matching_bad_patch"]


def test_reflection_prompt_labels_current_failures_and_history(monkeypatch):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    class FakeBackend:
        def __init__(self):
            self._max_completion_tokens = 128
            self.messages = None

        def call(self, messages, _sampling):
            self.messages = messages
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "instruction": "updated",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "frequency_penalty": 0.0,
                    }
                ),
                tokens_in=1,
                tokens_out=1,
                time_s=0.1,
            )

    backend = FakeBackend()
    _, _, _, _, debug = compas_phase2.reflect_v3_joint(
        backend,
        current_candidate={
            "instruction": "old",
            "temperature": 1.0,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
        },
        failure_examples=[
            {
                "problem_id": "mini_fail",
                "test_pass_ratio": 0.0,
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/a.py b/a.py",
                "failing_tests": ["test_x"],
                "test_output_snippet": "AssertionError",
            }
        ],
        success_examples=[],
        difficulty_group="Medium",
        problem_type="functional",
        static_history_records=[
            {
                "problem_id": "hist_fail",
                "test_pass_ratio": 0.0,
                "error_msg": "evaluated_failed",
                "generated_code": "diff --git a/b.py b/b.py",
                "failing_tests": ["test_x"],
                "test_output_snippet": "AssertionError",
            }
        ],
        current_mini_batch_stats={"n_samples": 1},
    )

    user = backend.messages[1]["content"]
    assert "## Current Mini-Batch Failures (primary reflection signal)" in user
    assert "## Protected Successes From Current Mini-Batch" in user
    assert "## Selected Feedback Signals From History" in user
    assert debug["request_summary"]["static_history_selected"] == 1


def test_history_first_required_cache_fails_before_live_eval(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPAS_PHASE2_AGENT_BACKEND", "mini-swe-agent")
    monkeypatch.setenv("COMPAS_PHASE2_HISTORY_FIRST_REFLECTION", "1")
    monkeypatch.setenv("COMPAS_PHASE2_REQUIRE_HISTORY_FIRST_CACHE", "1")

    def live_eval_should_not_run(*_args, **_kwargs):
        raise AssertionError("live evaluator should not run when history cache is required")

    with pytest.raises(RuntimeError, match="cached default rows do not cover"):
        compas_phase2.run_compas_phase2_search(
            problems_by_difficulty={"Easy": [_make_problem("wanted_id", "Easy")]},
            evaluate_func=live_eval_should_not_run,
            backend=None,
            model_id="deepseek-v4-pro",
            token_budget_by_difficulty={"Easy": 1000},
            dataset=None,
            experiment_name="history-first-cache-required",
            n_samples=1,
            seed=42,
            mini_batch_size=1,
            gate_batch_size=0,
            trace_output_dir=str(tmp_path),
            history_pack_by_group={
                "difficulty_Easy__type_functional": [
                    {
                        "problem_id": "different_id",
                        "candidate": {
                            "instruction": "",
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "frequency_penalty": 0.0,
                        },
                        "test_pass_ratio": 0.0,
                        "pass_at_1": 0.0,
                        "generated_code": "diff --git a/a.py b/a.py\n+fix",
                        "failing_tests": ["test_bug"],
                    }
                ]
            },
            problem_type="functional",
            display_difficulty_group="Easy",
            fix_sampling=True,
        )
