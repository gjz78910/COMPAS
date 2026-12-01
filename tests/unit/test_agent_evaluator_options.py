import json
import subprocess
from pathlib import Path

from src.agent_evaluator import (
    AgentHarnessOptions,
    AgentlessCLIBackend,
    MiniSWEAgentBackend,
    _agentless_model_name,
    build_agentless_trace,
    build_mini_swe_config_args,
    build_mini_swe_trace,
    config_to_agent_options,
    create_agent_evaluator,
    _mini_model_name,
    _mini_config_args,
    _mini_model_class_args,
    _extract_mini_swe_usage,
    _write_mini_prompt_config,
    resolve_agentless_edit_temperature,
    _mini_swe_subset_arg,
)
from src.config import PipelineConfig
from scripts.run_agent_compas import _mini_swe_subset_arg as _batch_mini_swe_subset_arg


def test_agentless_options_default_to_full_profile_knobs(monkeypatch):
    monkeypatch.delenv("COMPAS_AGENTLESS_TOP_N", raising=False)
    monkeypatch.delenv("COMPAS_AGENTLESS_CONTEXT_WINDOW", raising=False)
    monkeypatch.delenv("COMPAS_AGENTLESS_MAX_SAMPLES", raising=False)

    options = config_to_agent_options(
        PipelineConfig(
            model_id="mistral-large-2411",
            template_id="zero_shot",
            strategy_id="single_pass",
            sampling_id="t0.0_p0.55_f0.0",
        )
    )

    assert options.top_n == 3
    assert options.context_window == 10
    assert options.max_samples == 10


def test_mini_swe_subset_mapping_keeps_verified_mini_dataset_name():
    assert _mini_swe_subset_arg("princeton-nlp/SWE-bench_Verified") == "verified"
    assert (
        _mini_swe_subset_arg("MariusHobbhahn/swe-bench-verified-mini")
        == "MariusHobbhahn/swe-bench-verified-mini"
    )
    assert (
        _batch_mini_swe_subset_arg("MariusHobbhahn/swe-bench-verified-mini")
        == "MariusHobbhahn/swe-bench-verified-mini"
    )


def test_resolve_agentless_edit_temperature_for_greedy_full_profile():
    assert resolve_agentless_edit_temperature(0.0, profile="full", loc_samples=4) == 0.8
    assert resolve_agentless_edit_temperature(0.8, profile="full", loc_samples=4) == 0.8
    assert resolve_agentless_edit_temperature(0.0, profile="minimal", loc_samples=1) == 0.0
    assert resolve_agentless_edit_temperature(0.0, profile="full", loc_samples=1) == 0.0


def test_build_agentless_trace_includes_patch_and_failure_evidence(tmp_path):
    out = tmp_path
    iid = "django__django-123"
    (out / "summary.json").write_text(json.dumps({"total": 1, "resolved": 0}))
    (out / "all_preds.jsonl").write_text(
        json.dumps({"instance_id": iid, "model_patch": "diff --git a/x.py b/x.py\n+fix"}) + "\n"
    )
    (out / "eval_results.jsonl").write_text(
        json.dumps({"instance_id": iid, "resolved": False, "failure_type": "evaluated_failed"}) + "\n"
    )
    log_dir = out / "eval_logs" / iid
    log_dir.mkdir(parents=True)
    (log_dir / "report.json").write_text(
        json.dumps({iid: {"resolved": False, "tests_status": {"FAIL_TO_PASS": ["test_bug"]}}})
    )
    (log_dir / "test_output.txt").write_text("AssertionError: expected 1 got 0")

    trace = build_agentless_trace(out, iid, elapsed=12.5)

    assert trace["has_patch"] is True
    assert trace["fail_kind"] == "evaluated_failed"
    assert "diff --git" in trace["generated_code"]
    assert trace["failing_tests"] == ["test_bug"]
    assert "AssertionError" in trace["test_output_snippet"]


def test_build_agentless_trace_marks_clear_harness_failure_as_infra(tmp_path):
    out = tmp_path
    iid = "scikit-learn__scikit-learn-14710"
    (out / "summary.json").write_text(json.dumps({"total": 1, "resolved": 0}))
    (out / "all_preds.jsonl").write_text(
        json.dumps({"instance_id": iid, "model_patch": "diff --git a/x.py b/x.py\n+fix"}) + "\n"
    )
    (out / "eval_results.jsonl").write_text(
        json.dumps({"instance_id": iid, "resolved": False, "failure_type": "evaluated_failed"}) + "\n"
    )
    log_dir = out / "eval_logs" / iid
    log_dir.mkdir(parents=True)
    (log_dir / "test_output.txt").write_text(
        "/opt/miniconda3/bin/activate: No such file or directory\n"
        "conda: command not found\n"
        "git: command not found\n"
        "python: command not found\n"
    )

    trace = build_agentless_trace(out, iid, elapsed=12.5)

    assert trace["fail_kind"] == "infra"
    assert trace["fail_code"] == "INFRA"


def test_agentless_backend_timeout_returns_failure_when_not_strict(monkeypatch, tmp_path):
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=kwargs.get("args", "agentless"), timeout=1, output="partial log")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("COMPAS_AGENT_STRICT_ERRORS", "0")
    monkeypatch.setenv("COMPAS_AGENT_EVAL_TIMEOUT", "1")

    problem = type("Problem", (), {"problem_id": "django__django-1"})()
    config = PipelineConfig(
        model_id="arc:custom-model",
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id="t0.0_p0.55_f0.0",
    )
    options = AgentHarnessOptions(
        model_id="arc:custom-model",
        instruction="",
        temperature=0.0,
        top_p=0.55,
        frequency_penalty=0.0,
    )
    backend = AgentlessCLIBackend(
        repo_dir=str(tmp_path),
        script_path=str(tmp_path / "missing.sh"),
        results_root=str(tmp_path / "results"),
    )

    score, tokens, calls, elapsed, compile_errors, trace = backend.evaluate(
        problem, config, options, n_samples=1
    )

    assert score == 0.0
    assert tokens == 0
    assert calls == 1
    assert compile_errors == 1
    assert trace["fail_kind"] == "timeout"
    assert trace["exception_type"] == "TimeoutExpired"
    assert "agentless_stdout.log" in trace["stdout_file"]


def test_agentless_backend_defaults_to_strict_known_good_env(monkeypatch, tmp_path):
    captured_env = {}

    def fake_run(cmd, cwd, env, text, stdout, stderr, timeout):
        del cwd, text, stdout, stderr, timeout
        captured_env.update(env)
        run_dir = Path(env["SWEBENCH_AGENTLESS_OUT"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(json.dumps({"total": 1, "resolved": 0}))
        (run_dir / "all_preds.jsonl").write_text(
            json.dumps({"instance_id": "django__django-1", "model_patch": ""}) + "\n"
        )
        (run_dir / "eval_results.jsonl").write_text(
            json.dumps({"instance_id": "django__django-1", "resolved": False}) + "\n"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.delenv("SWEBENCH_AGENTLESS_STRICT_FORMAT", raising=False)
    monkeypatch.delenv("SWEBENCH_AGENT_API_MAX_RETRIES", raising=False)
    monkeypatch.delenv("SWEBENCH_AGENT_API_RATE_SLEEP_S", raising=False)

    problem = type("Problem", (), {"problem_id": "django__django-1"})()
    config = PipelineConfig(
        model_id="arc:custom-model",
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id="t0.0_p0.55_f0.0",
    )
    options = AgentHarnessOptions(
        model_id="arc:custom-model",
        instruction="",
        temperature=0.0,
        top_p=0.55,
        frequency_penalty=0.0,
    )
    backend = AgentlessCLIBackend(
        repo_dir=str(tmp_path),
        script_path=str(tmp_path / "job.sh"),
        results_root=str(tmp_path / "results"),
    )

    backend.evaluate(problem, config, options, n_samples=1)

    assert captured_env["SWEBENCH_AGENTLESS_STRICT_FORMAT"] == "1"
    assert captured_env["SWEBENCH_AGENT_API_MAX_RETRIES"] == "240"
    assert captured_env["SWEBENCH_AGENT_API_RATE_SLEEP_S"] == "30"


def test_agentless_backend_maps_internal_model_id_to_api_model(monkeypatch, tmp_path):
    captured_env = {}

    def fake_run(cmd, cwd, env, text, stdout, stderr, timeout):
        del cwd, text, stdout, stderr, timeout
        captured_env.update(env)
        run_dir = Path(env["SWEBENCH_AGENTLESS_OUT"])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(json.dumps({"total": 1, "resolved": 0}))
        (run_dir / "all_preds.jsonl").write_text(
            json.dumps({"instance_id": "django__django-1", "model_patch": ""}) + "\n"
        )
        (run_dir / "eval_results.jsonl").write_text(
            json.dumps({"instance_id": "django__django-1", "resolved": False}) + "\n"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", fake_run)

    problem = type("Problem", (), {"problem_id": "django__django-1"})()
    config = PipelineConfig(
        model_id="devstral-large",
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id="t0.0_p1.0_f0.0",
    )
    options = AgentHarnessOptions(
        model_id="devstral-large",
        instruction="",
        temperature=0.0,
        top_p=1.0,
        frequency_penalty=0.0,
    )
    backend = AgentlessCLIBackend(
        repo_dir=str(tmp_path),
        script_path=str(tmp_path / "job.sh"),
        results_root=str(tmp_path / "results"),
    )

    backend.evaluate(problem, config, options, n_samples=1)

    assert _agentless_model_name("devstral-large") == "devstral-2512"
    assert captured_env["SWEBENCH_AGENTLESS_MODEL"] == "devstral-2512"


def test_mini_swe_model_name_maps_arc_to_openai_provider():
    assert _mini_model_name("arc:custom-model") == "openai/arc:custom-model"
    assert _mini_model_name("openai/gpt-4o") == "openai/gpt-4o"
    assert _mini_model_name("devstral-large") == "mistral/devstral-2512"


def test_mini_swe_defaults_to_official_swebench_config(monkeypatch):
    monkeypatch.delenv("COMPAS_MINI_SWE_CONFIG", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_EXTRA_CONFIGS", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_MODEL_CLASS", raising=False)

    assert _mini_config_args() == ["swebench.yaml"]
    assert _mini_model_class_args() == []


def test_mini_swe_can_use_xml_text_fallback(monkeypatch):
    monkeypatch.setenv("COMPAS_MINI_SWE_CONFIG", "swebench_xml.yaml")
    monkeypatch.setenv("COMPAS_MINI_SWE_EXTRA_CONFIGS", "local_prompt.yaml,extra.yaml")
    monkeypatch.setenv("COMPAS_MINI_SWE_MODEL_CLASS", "litellm_textbased")

    assert _mini_config_args() == ["swebench_xml.yaml", "local_prompt.yaml", "extra.yaml"]
    assert _mini_model_class_args() == ["--model-class", "litellm_textbased"]


def test_mini_swe_prompt_config_uses_yaml_suffix(tmp_path):
    path = _write_mini_prompt_config(tmp_path, "Inspect the repository before editing.")

    assert path is not None
    assert path.name == "compas_mini_prompt.yaml"
    assert path.exists()
    data = json.loads(path.read_text())
    assert "Inspect the repository" in data["agent"]["system_template"]
    assert "mswea_bash_command" not in data["agent"]["system_template"]
    assert "exactly ONE bash code block" not in data["agent"]["system_template"]


def test_mini_swe_prompt_config_preserves_xml_mode_when_requested(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPAS_MINI_SWE_CONFIG", "swebench_xml.yaml")

    path = _write_mini_prompt_config(tmp_path, "Inspect the repository before editing.")
    data = json.loads(path.read_text())

    assert "Inspect the repository" in data["agent"]["system_template"]
    assert "mswea_bash_command" in data["agent"]["system_template"]


def test_build_mini_swe_trace_includes_patch_and_trajectory(tmp_path):
    iid = "django__django-1"
    (tmp_path / "preds.json").write_text(
        json.dumps({iid: {"instance_id": iid, "model_patch": "diff --git a/a.py b/a.py\n+fix"}})
    )
    (tmp_path / "eval_results.jsonl").write_text(
        json.dumps({"instance_id": iid, "resolved": False, "failure_type": "evaluated_failed"})
        + "\n"
    )
    traj_dir = tmp_path / iid
    traj_dir.mkdir()
    (traj_dir / f"{iid}.traj.json").write_text(
        json.dumps(
            {
                "info": {
                    "model_stats": {
                        "api_calls": 7,
                        "prompt_tokens": 100,
                        "completion_tokens": 25,
                    }
                }
            }
        )
    )
    log_dir = tmp_path / "eval_logs" / iid
    log_dir.mkdir(parents=True)
    (log_dir / "report.json").write_text(
        json.dumps({iid: {"resolved": False, "tests_status": {"FAIL_TO_PASS": ["test_bug"]}}})
    )
    (log_dir / "test_output.txt").write_text("AssertionError: expected 1 got 0")

    trace = build_mini_swe_trace(tmp_path, iid, elapsed=3.0, model_id="deepseek-v4-pro")

    assert trace["has_patch"] is True
    assert trace["patch_chars"] > 0
    assert trace["api_calls"] == 7
    assert trace["prompt_tokens"] == 100
    assert trace["completion_tokens"] == 25
    assert trace["tokens_in"] == 100
    assert trace["tokens_out"] == 25
    assert trace["tokens"] == 125
    assert trace["cost_source"] == "usd"
    assert trace["cost_metric"] == "usd"
    assert trace["cost_usd"] == (100 * 0.435 + 25 * 0.87) / 1_000_000
    assert trace["fail_kind"] == "evaluated_failed"
    assert trace["failing_tests"] == ["test_bug"]
    assert "AssertionError" in trace["test_output_snippet"]


def test_extract_mini_swe_usage_prefers_real_trajectory_tokens(tmp_path):
    traj = tmp_path / "demo.traj.json"
    traj.write_text(
        json.dumps(
            {
                "info": {
                    "model_stats": {
                        "api_calls": 2,
                        "prompt_tokens": 100,
                        "completion_tokens": 25,
                    }
                }
            }
        )
    )

    usage = _extract_mini_swe_usage(tmp_path)

    assert usage["api_calls"] == 2
    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 25
    assert usage["tokens"] == 125
    assert usage["cost_source"] == "tokens"
    assert usage["trajectory_path"].endswith("demo.traj.json")


def test_build_mini_swe_trace_marks_eval_log_timeout(tmp_path):
    iid = "django__django-1"
    (tmp_path / "preds.json").write_text(
        json.dumps({iid: {"instance_id": iid, "model_patch": "diff --git a/a.py b/a.py\n+fix"}})
    )
    log_dir = tmp_path / "eval_logs" / iid
    log_dir.mkdir(parents=True)
    (log_dir / "instance.log").write_text("ERROR Eval timed out after 1200s")

    trace = build_mini_swe_trace(tmp_path, iid, elapsed=1200.0)

    assert trace["fail_kind"] == "timeout"
    assert trace["fail_code"] == "TIMEOUT"
    assert "timed out" in trace["instance_log_tail"]


def test_build_mini_swe_trace_marks_singularity_build_failure_as_infra(tmp_path):
    iid = "django__django-1"
    (tmp_path / "preds.json").write_text(json.dumps({}))
    (tmp_path / "mini_swe_stdout.log").write_text(
        "subprocess.CalledProcessError: Command '['singularity', 'build', '--sandbox'] "
        "returned non-zero exit status 255."
    )

    trace = build_mini_swe_trace(tmp_path, iid, elapsed=3.0)

    assert trace["fail_kind"] == "infra"
    assert trace["fail_code"] == "INFRA"
    assert "CalledProcessError" in trace["stdout_tail"]


def test_mini_swe_no_prediction_still_charges_estimated_tokens(monkeypatch, tmp_path):
    class Proc:
        returncode = 0
        stdout = "no prediction was written"

    def fake_run(*args, **kwargs):
        return Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("COMPAS_AGENT_STRICT_ERRORS", "0")
    monkeypatch.setenv("COMPAS_MINI_SWE_EST_TOKENS_PER_EVAL", "12345")
    monkeypatch.setenv("COMPAS_PROJECT_ROOT", str(tmp_path / "project"))

    problem = type("Problem", (), {"problem_id": "django__django-1"})()
    config = PipelineConfig(
        model_id="arc:custom-model",
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id="t0.0_p0.55_f0.0",
    )
    options = AgentHarnessOptions(
        model_id="arc:custom-model",
        instruction="",
        temperature=0.0,
        top_p=0.55,
        frequency_penalty=0.0,
    )
    backend = MiniSWEAgentBackend(
        repo_dir=str(tmp_path),
        results_root=str(tmp_path / "mini_results"),
        python_bin="python",
    )

    score, tokens, calls, elapsed, compile_errors, trace = backend.evaluate(
        problem, config, options, n_samples=1
    )

    assert score == 0.0
    assert tokens == 12345
    assert calls == 1
    assert compile_errors == 1
    assert trace["fail_kind"] == "no_patch"


def test_mini_swe_eval_timeout_returns_timeout_when_not_strict(monkeypatch, tmp_path):
    calls = {"n": 0}

    class Proc:
        returncode = 0
        stdout = "mini-swe ok"

    def fake_run(*args, **kwargs):
        calls["n"] += 1
        cmd = kwargs.get("args") or (args[0] if args else [])
        if isinstance(cmd, list) and "scripts.evaluate_swebench_official_image" in cmd:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1, output="eval partial")
        return Proc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("COMPAS_AGENT_STRICT_ERRORS", "0")
    monkeypatch.setenv("COMPAS_MINI_SWE_EST_TOKENS_PER_EVAL", "222")
    monkeypatch.setenv("COMPAS_PROJECT_ROOT", str(tmp_path / "project"))

    problem = type("Problem", (), {"problem_id": "django__django-1"})()
    config = PipelineConfig(
        model_id="arc:custom-model",
        template_id="zero_shot",
        strategy_id="single_pass",
        sampling_id="t0.0_p0.55_f0.0",
    )
    options = AgentHarnessOptions(
        model_id="arc:custom-model",
        instruction="",
        temperature=0.0,
        top_p=0.55,
        frequency_penalty=0.0,
    )
    backend = MiniSWEAgentBackend(
        repo_dir=str(tmp_path),
        results_root=str(tmp_path / "mini_results"),
        python_bin="python",
    )

    def fake_write(_out_dir):
        (_out_dir / "preds.jsonl").write_text(
            json.dumps({"instance_id": "django__django-1", "model_patch": "diff --git a/a b/a\n+fix"}) + "\n"
        )
        return 1

    monkeypatch.setattr("src.agent_evaluator._write_mini_preds_jsonl", fake_write)

    score, tokens, calls_count, elapsed, compile_errors, trace = backend.evaluate(
        problem, config, options, n_samples=1
    )

    assert score == 0.0
    assert tokens == 222
    assert calls_count == 1
    assert compile_errors == 1
    assert trace["fail_kind"] == "timeout"
    assert trace["fail_code"] == "TIMEOUT"
    assert trace["exception_type"] == "TimeoutExpired"


def test_mini_swe_single_task_eval_uses_official_image_backend(monkeypatch, tmp_path):
    eval_cmds = []

    class Proc:
        returncode = 0
        stdout = "ok"

    def fake_run(*args, **kwargs):
        cmd = kwargs.get("args") or (args[0] if args else [])
        if isinstance(cmd, list) and "minisweagent.run.benchmarks.swebench" in cmd:
            return Proc()
        if isinstance(cmd, list) and "scripts.evaluate_swebench_official_image" in cmd:
            eval_cmds.append(cmd)
            out_jsonl = Path(cmd[cmd.index("--output-jsonl") + 1])
            out_summary = Path(cmd[cmd.index("--output-summary") + 1])
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            out_jsonl.write_text(
                json.dumps(
                    {
                        "instance_id": "django__django-1",
                        "resolved": True,
                        "has_patch": True,
                    }
                )
                + "\n"
            )
            out_summary.write_text(json.dumps({"total": 1, "resolved": 1}) + "\n")
            return Proc()
        return Proc()

    def fake_write(out_dir):
        (out_dir / "preds.json").write_text(
            json.dumps(
                {
                    "django__django-1": {
                        "instance_id": "django__django-1",
                        "model_patch": "diff --git a/a.py b/a.py\n+fix",
                    }
                }
            )
        )
        (out_dir / "preds.jsonl").write_text(
            json.dumps(
                {
                    "instance_id": "django__django-1",
                    "model_patch": "diff --git a/a.py b/a.py\n+fix",
                }
            )
            + "\n"
        )
        return 1

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("src.agent_evaluator._write_mini_preds_jsonl", fake_write)
    monkeypatch.setenv("COMPAS_AGENT_STRICT_ERRORS", "0")
    monkeypatch.setenv("COMPAS_PROJECT_ROOT", str(tmp_path / "project"))
    monkeypatch.setenv("SWEBENCH_COMPAS_DATASET", "MariusHobbhahn/swe-bench-verified-mini")

    problem = type("Problem", (), {"problem_id": "django__django-1"})()
    config = PipelineConfig(
        model_id="deepseek-v4-pro",
        template_id="phase2",
        strategy_id="single_pass",
        sampling_id="t0.0_p1.0_f0.0",
        instruction_prefix="Inspect only relevant files before editing.",
    )
    options = AgentHarnessOptions(
        model_id="deepseek-v4-pro",
        instruction="Inspect only relevant files before editing.",
        temperature=0.0,
        top_p=1.0,
        frequency_penalty=0.0,
    )
    backend = MiniSWEAgentBackend(
        repo_dir=str(tmp_path),
        results_root=str(tmp_path / "mini_results"),
        python_bin="python",
    )

    score, *_ = backend.evaluate(problem, config, options, n_samples=1)

    assert score == 1.0
    assert eval_cmds
    eval_cmd = eval_cmds[0]
    assert "scripts.evaluate_swebench_official_image" in eval_cmd
    assert "--sif-dir" not in eval_cmd
    assert eval_cmd[eval_cmd.index("--dataset-name") + 1] == "MariusHobbhahn/swe-bench-verified-mini"


def test_create_mini_swe_agent_backend(tmp_path):
    evaluator = create_agent_evaluator(
        "mini-swe-agent",
        repo_dir=str(tmp_path),
        results_root=str(tmp_path / "mini_results"),
        python_bin="python",
    )
    assert callable(evaluator)


def test_build_mini_swe_config_args_official_arc(monkeypatch):
    monkeypatch.setenv("COMPAS_AGENT_OFFICIAL_BASELINE", "1")
    monkeypatch.delenv("COMPAS_MINI_SWE_MAX_TOKENS", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_REASONING_EFFORT", raising=False)

    config_args, manifest = build_mini_swe_config_args(
        model_id="arc:custom-model",
        temperature=0.0,
        top_p=1.0,
    )

    assert "environment.env.BASH_ENV=/root/.bashrc" in config_args
    assert "model.model_kwargs.max_tokens=65536" in config_args
    assert "model.model_kwargs.reasoning_effort=high" in config_args
    assert manifest["model_kwargs"]["reasoning_effort"] == "high"


def test_build_mini_swe_config_args_official_deepseek_thinking(monkeypatch):
    monkeypatch.setenv("COMPAS_AGENT_OFFICIAL_BASELINE", "1")
    monkeypatch.delenv("COMPAS_MINI_SWE_MAX_TOKENS", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_REASONING_EFFORT", raising=False)

    config_args, manifest = build_mini_swe_config_args(
        model_id="deepseek-v4-pro",
        temperature=0.0,
        top_p=1.0,
    )

    assert "model.model_kwargs.max_tokens=65536" in config_args
    assert "model.model_kwargs.thinking.type=enabled" in config_args
    assert "model.model_kwargs.reasoning_effort=high" in config_args
    assert manifest["model_kwargs"]["reasoning_effort"] == "high"


def test_build_mini_swe_config_args_official_deepseek_no_thinking(monkeypatch):
    monkeypatch.setenv("COMPAS_AGENT_OFFICIAL_BASELINE", "1")
    monkeypatch.setenv("COMPAS_MINI_SWE_DISABLE_THINKING", "1")
    monkeypatch.delenv("COMPAS_MINI_SWE_MAX_TOKENS", raising=False)
    monkeypatch.delenv("COMPAS_MINI_SWE_REASONING_EFFORT", raising=False)

    config_args, manifest = build_mini_swe_config_args(
        model_id="deepseek-v4-pro",
        temperature=1.0,
        top_p=1.0,
    )

    assert "model.model_kwargs.max_tokens=65536" in config_args
    assert "model.model_kwargs.extra_body.thinking.type=disabled" in config_args
    assert "model.model_kwargs.thinking.type=disabled" not in config_args
    assert "model.model_kwargs.reasoning_effort=none" not in config_args
    assert manifest["model_kwargs"]["reasoning_effort"] is None

