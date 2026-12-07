"""Agent evaluators for COMPAS.

COMPAS owns the search algorithm.  Agent backends only answer:

    evaluate(problem, PipelineConfig, n_samples) -> pass/tokens/calls/time

This keeps the COMPAS/phase-2 implementation reusable for Agentless,
OpenHands, or another agent runner.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from src.config import MODEL_REGISTRY, PipelineConfig
from src.costing import cost_trace_fields
from src.data import CodeProblem


@dataclass(frozen=True)
class AgentHarnessOptions:
    """Agent-facing knobs derived from a COMPAS PipelineConfig."""

    model_id: str
    instruction: str | None
    temperature: float
    top_p: float
    frequency_penalty: float
    top_n: int = 3
    context_window: int = 10
    max_samples: int = 10
    cot: bool = True
    diff_format: bool = True


class AgentBackend(Protocol):
    def evaluate(
        self,
        problem: CodeProblem,
        config: PipelineConfig,
        options: AgentHarnessOptions,
        n_samples: int,
    ) -> tuple:
        ...


def resolve_agentless_edit_temperature(
    sampling_temperature: float,
    *,
    profile: str = "full",
    loc_samples: int = 4,
    default_loc_temperature: float | None = None,
) -> float:
    """Fine-grain localization needs temp>0 when drawing multiple loc samples."""
    if default_loc_temperature is None:
        default_loc_temperature = float(
            os.environ.get("SWEBENCH_AGENTLESS_LOC_TEMPERATURE", "0.8")
        )
    if (
        profile == "full"
        and loc_samples > 1
        and abs(float(sampling_temperature)) < 1e-12
    ):
        return default_loc_temperature
    return float(sampling_temperature)


def config_to_agent_options(config: PipelineConfig) -> AgentHarnessOptions:
    """Map COMPAS config fields onto generic agent knobs.

    COMPAS tunes instruction plus sampling only.  Agent harness knobs
    stay fixed here so the agent experiment is not confounded by extra search
    dimensions.
    """
    sampling = config.sampling_params
    return AgentHarnessOptions(
        model_id=config.model_id,
        instruction=config.instruction_prefix,
        temperature=float(sampling.temperature),
        top_p=float(sampling.top_p),
        frequency_penalty=float(sampling.frequency_penalty),
        top_n=int(os.environ.get("COMPAS_AGENTLESS_TOP_N", "3")),
        context_window=int(os.environ.get("COMPAS_AGENTLESS_CONTEXT_WINDOW", "10")),
        max_samples=int(os.environ.get("COMPAS_AGENTLESS_MAX_SAMPLES", "10")),
        cot=os.environ.get("COMPAS_AGENTLESS_COT", "1") == "1",
        diff_format=os.environ.get("COMPAS_AGENTLESS_DIFF_FORMAT", "1") == "1",
    )


class DryRunAgentBackend:
    """Cheap deterministic backend for local/unit tests."""

    def evaluate(
        self,
        problem: CodeProblem,
        config: PipelineConfig,
        options: AgentHarnessOptions,
        n_samples: int,
    ) -> tuple:
        key = f"{problem.problem_id}|{config.config_id}".encode()
        score = int(hashlib.sha256(key).hexdigest()[:2], 16)
        resolved = 1.0 if score % 7 == 0 else 0.0
        tokens = 1000 + score
        trace = {
            "error_msg": "passed" if resolved else "tests_failed",
            "fail_kind": "" if resolved else "agent_dry_run",
            "runtime_s": 0.01,
            "generated_code": "",
        }
        return resolved, tokens * max(1, n_samples), max(1, n_samples), 0.01, 0, trace


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _first_existing(globs: list[str], root: Path) -> Path | None:
    for pattern in globs:
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def _clip(text: object, limit: int = 1200) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[:limit].rstrip()


def _looks_like_infra_failure(text: object) -> bool:
    low = str(text or "").lower()
    markers = (
        "/opt/miniconda3/bin/activate: no such file or directory",
        "conda: command not found",
        "micromamba: command not found",
        "git: command not found",
        "python: command not found",
        "singularity: command not found",
        "apptainer: command not found",
        "failed to mount",
        "fuse: device not found",
        "no space left on device",
        "disk quota exceeded",
        "agentless_subprocess_failed",
    )
    return any(marker in low for marker in markers)


def _clean_swebench_test_output(text: object, limit: int = 2000) -> str:
    """Keep reflection snippets focused on failing tests, not setup chatter."""
    lines = str(text or "").splitlines()
    useful_markers = (
        "FAIL:",
        "FAILED",
        "ERROR:",
        "Traceback",
        "AssertionError",
        "E       ",
        "Expected",
        "Actual",
        "short test summary",
    )
    useful = [line for line in lines if any(marker in line for marker in useful_markers)]
    if useful:
        return _clip("\n".join(useful), limit)
    noisy_prefixes = ("INFO:    ", "+ source ", "++", "+++", "++++", "set -")
    cleaned = [
        line for line in lines
        if line.strip() and not line.lstrip().startswith(noisy_prefixes)
    ]
    return _clip("\n".join(cleaned) if cleaned else text, limit)


def build_agentless_trace(out_dir: Path, problem_id: str, elapsed: float) -> dict:
    """Collect useful phase-2 reflection evidence from one Agentless task run."""
    summary = _read_json(out_dir / "summary.json")
    pred_rows = _read_jsonl(out_dir / "all_preds.jsonl")
    eval_rows = _read_jsonl(out_dir / "eval_results.jsonl")
    pred = next((row for row in pred_rows if row.get("instance_id") == problem_id), {})
    eval_row = next((row for row in eval_rows if row.get("instance_id") == problem_id), {})

    patch = str(pred.get("model_patch") or "")
    resolved = bool(eval_row.get("resolved")) if eval_row else bool(summary.get("resolved"))
    has_patch = bool(patch.strip())
    failure_type = (
        eval_row.get("failure_type")
        or pred.get("failure_type")
        or (None if has_patch else "no_patch")
        or ("passed" if resolved else "evaluated_failed")
    )

    log_root = out_dir / "eval_logs" / problem_id
    report_path = _first_existing(["report.json", "*report*.json", "**/report.json"], log_root)
    test_output_path = _first_existing(["test_output.txt", "*test_output*", "**/*test_output*"], log_root)
    report = _read_json(report_path) if report_path else {}
    instance_report = report.get(problem_id, {}) if isinstance(report, dict) else {}
    tests_status = instance_report.get("tests_status") if isinstance(instance_report, dict) else {}

    failing_tests: list[str] = []
    passing_tests: list[str] = []
    if isinstance(tests_status, dict):
        for key in ("FAIL_TO_PASS", "FAIL_TO_FAIL"):
            values = tests_status.get(key)
            if isinstance(values, dict):
                for status_values in values.values():
                    if isinstance(status_values, list):
                        failing_tests.extend(str(v) for v in status_values[:10])
            elif isinstance(values, list):
                failing_tests.extend(str(v) for v in values[:10])
        for key in ("PASS_TO_PASS",):
            values = tests_status.get(key)
            if isinstance(values, dict):
                for status_values in values.values():
                    if isinstance(status_values, list):
                        passing_tests.extend(str(v) for v in status_values[:10])
            elif isinstance(values, list):
                passing_tests.extend(str(v) for v in values[:10])

    test_output_snippet = ""
    if test_output_path and test_output_path.exists():
        try:
            test_output_snippet = _clean_swebench_test_output(
                test_output_path.read_text(errors="replace"), 2000
            )
        except Exception:
            test_output_snippet = ""
    stdout_snippet = ""
    stdout_path = out_dir / "agentless_stdout.log"
    if stdout_path.exists():
        try:
            stdout_snippet = _clip(stdout_path.read_text(errors="replace"), 2000)
        except Exception:
            stdout_snippet = ""

    if not resolved and _looks_like_infra_failure(f"{failure_type}\n{test_output_snippet}\n{stdout_snippet}"):
        failure_type = "infra"
    error_msg = "passed" if resolved else str(failure_type or "tests_failed")

    return {
        "error_msg": error_msg,
        "fail_kind": "" if resolved else str(failure_type or "evaluated_failed"),
        "fail_code": "PASSED" if resolved else str(failure_type or "EVALUATED_FAILED").upper(),
        "runtime_s": elapsed,
        "generated_code": _clip(patch, 2000),
        "patch_chars": len(patch),
        "has_patch": has_patch,
        "prediction_file": str(out_dir / "all_preds.jsonl"),
        "eval_results_file": str(out_dir / "eval_results.jsonl"),
        "summary_file": str(out_dir / "summary.json"),
        "report_file": str(report_path) if report_path else "",
        "stdout_file": str(out_dir / "agentless_stdout.log"),
        "failing_tests": failing_tests[:10],
        "passing_tests": passing_tests[:10],
        "test_output_snippet": test_output_snippet,
    }


def _mini_model_name(model_id: str) -> str:
    if model_id.startswith("arc:") or model_id.startswith("agent:"):
        return f"openai/{model_id}"
    info = MODEL_REGISTRY.get(model_id)
    if info and info.family == "deepseek":
        return f"openai/{info.api_model or model_id}"
    if info and info.backend == "mistral_api":
        return f"mistral/{info.api_model or model_id}"
    return model_id


def _mini_swe_subset_arg(dataset_name: str) -> str:
    normalized = str(dataset_name or "").strip()
    if normalized == "princeton-nlp/SWE-bench_Verified":
        return "verified"
    return normalized


def _agentless_model_name(model_id: str) -> str:
    """Map internal COMPAS model ids to provider model ids for Agentless."""

    info = MODEL_REGISTRY.get(model_id)
    if info and info.api_model:
        return info.api_model
    return model_id


def _mini_prompt_system_template(prefix: str) -> str:
    config_name = Path(os.environ.get("COMPAS_MINI_SWE_CONFIG", "swebench.yaml").strip()).name
    if config_name == "swebench_xml.yaml":
        base_system = (
            "You are a helpful assistant that can interact multiple times with a computer shell "
            "to solve programming tasks.\n"
            "Your response must contain exactly ONE bash code block with ONE command "
            "(or commands connected with && or ||).\n\n"
            "Include a THOUGHT section before your command where you explain your reasoning process.\n"
            "Format your response as shown in <format_example>.\n\n"
            "<format_example>\n"
            "THOUGHT: Your reasoning and analysis here\n\n"
            "<mswea_bash_command>your_command_here</mswea_bash_command>\n"
            "</format_example>\n"
        )
    elif config_name == "swebench_backticks.yaml":
        base_system = (
            "You are a helpful assistant that can interact multiple times with a computer shell "
            "to solve programming tasks.\n"
            "Your response must contain exactly ONE bash code block with ONE command "
            "(or commands connected with && or ||).\n\n"
            "Include a THOUGHT section before your command where you explain your reasoning process.\n"
            "Format your response as shown in <format_example>.\n\n"
            "<format_example>\n"
            "THOUGHT: Your reasoning and analysis here\n\n"
            "```mswea_bash_command\n"
            "your_command_here\n"
            "```\n"
            "</format_example>\n"
        )
    else:
        base_system = (
            "You are a helpful assistant that can interact with a computer shell "
            "to solve programming tasks.\n"
        )
    return f"{prefix}\n\n{base_system}"


def _mini_prompt_instance_template(prefix: str) -> str | None:
    """Append the evolved instruction to the *end* of the fixed instance
    template, right before the model reaches the fix-writing/submission
    steps -- not just as a prefix shown once at the very start.

    The system-prompt prefix's influence fades by the time the agent is
    30+ steps deep into a SWE-bench trajectory (confirmed by trace
    inspection: same diagnosis, different micro-implementation choices at
    the final edit). Repeating the guidance here keeps it live right where
    the final patch actually gets written.
    """
    try:
        from minisweagent.config import get_config_from_spec
    except Exception:
        return None
    config_name = Path(os.environ.get("COMPAS_MINI_SWE_CONFIG", "swebench.yaml").strip()).name
    try:
        base_config = get_config_from_spec(config_name)
        base_instance_template = base_config["agent"]["instance_template"]
    except Exception:
        return None
    return (
        f"{base_instance_template}\n\n"
        "## Additional Implementation Guidance\n\n"
        f"{prefix}\n"
    )


def _write_mini_prompt_config(out_dir: Path, instruction: str | None) -> Path | None:
    prefix = (instruction or "").strip()
    if not prefix:
        return None
    # mini-SWE-agent v2 treats every config-file spec as a YAML path, even if
    # the provided path has a different suffix. JSON is valid YAML, so write
    # JSON content to a .yaml file to keep quoting deterministic.
    config_path = out_dir / "compas_mini_prompt.yaml"
    agent_overrides: dict[str, str] = {"system_template": _mini_prompt_system_template(prefix)}
    instance_template = _mini_prompt_instance_template(prefix)
    if instance_template is not None:
        agent_overrides["instance_template"] = instance_template
    config_path.write_text(json.dumps({"agent": agent_overrides}))
    return config_path


def _write_mini_preds_jsonl(out_dir: Path) -> int:
    preds_path = out_dir / "preds.json"
    if not preds_path.exists():
        return 0
    try:
        preds = json.loads(preds_path.read_text())
    except Exception:
        return 0
    rows = list(preds.values()) if isinstance(preds, dict) else []
    with (out_dir / "preds.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return len(rows)


def _reset_tmp_dir(tmp_dir: Path) -> None:
    """Create a clean per-run temp directory for mini-SWE/Singularity."""

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)


def _cleanup_tmp_dir(tmp_dir: Path) -> None:
    if os.environ.get("COMPAS_KEEP_MINI_SWE_TMP", "0") == "1":
        return
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _mini_estimated_tokens() -> int:
    return int(os.environ.get("COMPAS_MINI_SWE_EST_TOKENS_PER_EVAL", "80000"))


def _extract_mini_swe_usage(out_dir: Path, problem_id: str = "") -> dict:
    """Best-effort token/call extraction from mini-SWE trajectory metadata."""
    usage = {
        "api_calls": 1,
        "tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_source": "fallback",
        "trajectory_path": "",
    }
    search_roots = [out_dir / problem_id, out_dir] if problem_id else [out_dir]
    traj_path = None
    for root in search_roots:
        traj_path = _first_existing(["*.traj.json", "*/*.traj.json"], root)
        if traj_path:
            break
    if not traj_path:
        return usage
    usage["trajectory_path"] = str(traj_path)
    traj = _read_json(traj_path)
    stats = traj.get("info", {}).get("model_stats", {}) if isinstance(traj, dict) else {}
    if not isinstance(stats, dict):
        return usage
    usage["api_calls"] = int(stats.get("api_calls") or stats.get("calls") or 1)
    for key in ("tokens", "total_tokens", "n_tokens", "input_tokens", "output_tokens"):
        try:
            usage[key] = int(stats.get(key) or 0)
        except (TypeError, ValueError):
            usage[key] = 0
    prompt_tokens = int(
        stats.get("prompt_tokens")
        or stats.get("input_tokens")
        or stats.get("tokens_in")
        or 0
    )
    completion_tokens = int(
        stats.get("completion_tokens")
        or stats.get("output_tokens")
        or stats.get("tokens_out")
        or 0
    )
    total_tokens = int(stats.get("total_tokens") or stats.get("tokens") or 0)
    if total_tokens <= 0 and (prompt_tokens or completion_tokens):
        total_tokens = prompt_tokens + completion_tokens
    usage["prompt_tokens"] = prompt_tokens
    usage["completion_tokens"] = completion_tokens
    usage["tokens"] = total_tokens
    if total_tokens > 0:
        usage["cost_source"] = "tokens"
    return usage


def _mini_config_args() -> list[str]:
    config_name = os.environ.get("COMPAS_MINI_SWE_CONFIG", "swebench.yaml").strip()
    config_args = [config_name] if config_name else []
    extra = os.environ.get("COMPAS_MINI_SWE_EXTRA_CONFIGS", "").strip()
    if extra:
        config_args.extend(part.strip() for part in extra.split(",") if part.strip())
    return config_args


def _mini_model_class_args() -> list[str]:
    model_class = os.environ.get("COMPAS_MINI_SWE_MODEL_CLASS", "").strip()
    return ["--model-class", model_class] if model_class else []


def _mini_official_baseline_enabled() -> bool:
    return os.environ.get("COMPAS_AGENT_OFFICIAL_BASELINE", "0") == "1"


def _mini_default_max_tokens(model_id: str, official_baseline: bool) -> int:
    override = os.environ.get("COMPAS_MINI_SWE_MAX_TOKENS", "").strip()
    if override:
        return int(override)
    if official_baseline:
        if model_id.startswith("arc:") or model_id.startswith("agent:"):
            return 65536
        if model_id in {"deepseek-v4-pro", "deepseek-v4-flash"}:
            return 65536
    return 16384


def _mini_reasoning_effort(model_id: str, official_baseline: bool) -> str | None:
    if os.environ.get("COMPAS_MINI_SWE_DISABLE_THINKING", "0") == "1":
        return None
    explicit = os.environ.get("COMPAS_MINI_SWE_REASONING_EFFORT", "").strip()
    if explicit:
        return explicit
    if official_baseline and (
        model_id in {"deepseek-v4-pro", "deepseek-v4-flash"}
        or model_id.startswith("arc:")
        or model_id.startswith("agent:")
    ):
        return "high"
    return None


def build_mini_swe_config_args(
    *,
    model_id: str,
    temperature: float,
    top_p: float,
    official_baseline: bool | None = None,
) -> tuple[list[str], dict]:
    """Build mini-SWE `--config` args shared by single-task and batch replay."""
    if official_baseline is None:
        official_baseline = _mini_official_baseline_enabled()
    api_timeout_s = int(os.environ.get("COMPAS_MINI_SWE_API_TIMEOUT", "300"))
    mini_swe_max_tokens = _mini_default_max_tokens(model_id, official_baseline)
    bash_env_path = os.environ.get("COMPAS_MINI_SWE_BASH_ENV", "/root/.bashrc")
    reasoning_effort = _mini_reasoning_effort(model_id, official_baseline)

    config_args = [
        *_mini_config_args(),
        'environment.exec_args=["--cleanenv","--no-home"]',
        f"environment.env.BASH_ENV={bash_env_path}",
        "model.model_kwargs.drop_params=true",
        f"model.model_kwargs.temperature={float(temperature)}",
        f"model.model_kwargs.top_p={float(top_p)}",
        f"model.model_kwargs.max_tokens={mini_swe_max_tokens}",
        f"model.model_kwargs.timeout={api_timeout_s}",
    ]
    if model_id in {"deepseek-v4-pro", "deepseek-v4-flash"}:
        if os.environ.get("COMPAS_MINI_SWE_DISABLE_THINKING", "0") == "1":
            config_args.append("model.model_kwargs.extra_body.thinking.type=disabled")
        else:
            config_args.append("model.model_kwargs.thinking.type=enabled")
    if reasoning_effort:
        config_args.append(f"model.model_kwargs.reasoning_effort={reasoning_effort}")

    manifest = {
        "official_baseline": official_baseline,
        "model_kwargs": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": mini_swe_max_tokens,
            "timeout": api_timeout_s,
            "reasoning_effort": reasoning_effort,
        },
        "bash_env": bash_env_path,
    }
    return config_args, manifest


def _mini_stdout_indicates_infra(stdout: str) -> bool:
    text = (stdout or "").lower()
    markers = (
        "calledprocesserror",
        "singularity build",
        "apptainer build",
        "returned non-zero exit status",
        "could not find config file",
        "filenotfounderror",
        "failed to pull image",
        "unexpected end of json input",
    )
    return any(marker in text for marker in markers)


def build_mini_swe_trace(
    out_dir: Path,
    problem_id: str,
    elapsed: float,
    model_id: str = "",
) -> dict:
    preds = _read_json(out_dir / "preds.json")
    pred = preds.get(problem_id, {}) if isinstance(preds, dict) else {}
    patch = str(pred.get("model_patch") or "")
    eval_rows = _read_jsonl(out_dir / "eval_results.jsonl")
    eval_row = next((row for row in eval_rows if row.get("instance_id") == problem_id), {})
    resolved = bool(eval_row.get("resolved")) if eval_row else False

    log_root = out_dir / "eval_logs" / problem_id
    report_path = _first_existing(["report.json", "*report*.json", "**/report.json"], log_root)
    test_output_path = _first_existing(["test_output.txt", "*test_output*", "**/*test_output*"], log_root)
    instance_log_path = _first_existing(["instance.log", "*.log", "**/*.log"], log_root)
    report = _read_json(report_path) if report_path else {}
    instance_report = report.get(problem_id, {}) if isinstance(report, dict) else {}
    tests_status = instance_report.get("tests_status") if isinstance(instance_report, dict) else {}

    failing_tests: list[str] = []
    passing_tests: list[str] = []
    if isinstance(tests_status, dict):
        for key in ("FAIL_TO_PASS", "FAIL_TO_FAIL"):
            values = tests_status.get(key)
            if isinstance(values, dict):
                for status_values in values.values():
                    if isinstance(status_values, list):
                        failing_tests.extend(str(v) for v in status_values[:10])
            elif isinstance(values, list):
                failing_tests.extend(str(v) for v in values[:10])
        values = tests_status.get("PASS_TO_PASS")
        if isinstance(values, dict):
            for status_values in values.values():
                if isinstance(status_values, list):
                    passing_tests.extend(str(v) for v in status_values[:10])
        elif isinstance(values, list):
            passing_tests.extend(str(v) for v in values[:10])

    test_output_snippet = ""
    if test_output_path and test_output_path.exists():
        try:
            test_output_snippet = _clean_swebench_test_output(
                test_output_path.read_text(errors="replace"), 2000
            )
        except Exception:
            test_output_snippet = ""
    instance_log_snippet = ""
    if instance_log_path and instance_log_path.exists():
        try:
            instance_log_snippet = _clip(instance_log_path.read_text(errors="replace")[-2000:], 2000)
        except Exception:
            instance_log_snippet = ""

    stdout = ""
    stdout_path = out_dir / "mini_swe_stdout.log"
    if stdout_path.exists():
        stdout = stdout_path.read_text(errors="ignore")
    report_error = str(instance_report.get("error") or "") if isinstance(instance_report, dict) else ""
    failure_type = (
        eval_row.get("failure_type")
        or ("timeout" if "timeout" in report_error.lower() or "timed out" in instance_log_snippet.lower() else None)
        or (None if patch.strip() else "no_patch")
    )
    if not resolved and _mini_stdout_indicates_infra(stdout):
        failure_type = "infra"
    if not resolved and _looks_like_infra_failure(
        f"{failure_type}\n{report_error}\n{test_output_snippet}\n{instance_log_snippet}\n{stdout}"
    ):
        failure_type = "infra"
    if not resolved and not failure_type:
        failure_type = "evaluated_failed"
    usage = _extract_mini_swe_usage(out_dir, problem_id)
    traj_path = Path(str(usage.get("trajectory_path") or "")) if usage.get("trajectory_path") else None
    cost_fields = cost_trace_fields(
        model_id,
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        runtime_s=elapsed,
        fallback_source=usage.get("cost_source") or "fallback",
    )

    return {
        "error_msg": "passed" if resolved else str(failure_type or "evaluated_failed"),
        "fail_kind": "" if resolved else str(failure_type or "evaluated_failed"),
        "fail_code": "PASSED" if resolved else str(failure_type or "EVALUATED_FAILED").upper(),
        "runtime_s": elapsed,
        "generated_code": _clip(patch, 2000),
        "patch_chars": len(patch),
        "has_patch": bool(patch.strip()),
        "prediction_file": str(out_dir / "preds.jsonl"),
        "eval_results_file": str(out_dir / "eval_results.jsonl"),
        "summary_file": str(out_dir / "eval_summary.json"),
        "report_file": str(report_path) if report_path else "",
        "trajectory_path": str(traj_path) if traj_path else "",
        "failing_tests": failing_tests[:10],
        "passing_tests": passing_tests[:10],
        "test_output_snippet": test_output_snippet,
        "api_calls": int(usage.get("api_calls") or 1),
        "tokens": int(usage.get("tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "tokens_in": int(usage.get("prompt_tokens") or 0),
        "tokens_out": int(usage.get("completion_tokens") or 0),
        **cost_fields,
        "stdout_file": str(stdout_path) if stdout_path.exists() else "",
        "instance_log_file": str(instance_log_path) if instance_log_path else "",
        "instance_log_tail": instance_log_snippet,
        "stdout_tail": _clip(stdout[-2000:], 2000) if stdout else "",
    }


class AgentlessCLIBackend:
    """Run the Agentless SWE-bench CLI wrapper for one task."""

    def __init__(
        self,
        *,
        repo_dir: str | None = None,
        script_path: str | None = None,
        results_root: str | None = None,
    ):
        repo_root = str(Path(__file__).resolve().parents[1])
        self.repo_dir = repo_dir or os.environ.get("COMPAS_REPO_DIR", repo_root)
        self.script_path = script_path or os.environ.get(
            "COMPAS_AGENTLESS_SCRIPT_PATH",
            str(Path(self.repo_dir) / "job_swebench_agentless_smoke.sh"),
        )
        if results_root is None:
            project_root = os.environ.get("COMPAS_PROJECT_ROOT", repo_root)
            results_root = os.environ.get(
                "COMPAS_AGENTLESS_RESULTS_ROOT",
                str(Path(project_root) / "results" / "compas_agentless_eval"),
            )
        self.results_root = Path(results_root)
        self.results_root.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        problem: CodeProblem,
        config: PipelineConfig,
        options: AgentHarnessOptions,
        n_samples: int,
    ) -> tuple:
        del n_samples
        is_greedy = abs(float(options.temperature)) < 1e-12
        api_top_p = 1.0 if is_greedy else options.top_p
        api_frequency_penalty = 0.0 if is_greedy else options.frequency_penalty
        profile = os.environ.get("SWEBENCH_AGENTLESS_PROFILE", "full")
        loc_samples = int(os.environ.get("SWEBENCH_AGENTLESS_LOC_SAMPLES", "4"))
        edit_temperature = resolve_agentless_edit_temperature(
            options.temperature,
            profile=profile,
            loc_samples=loc_samples,
        )
        max_attempts = int(os.environ.get("COMPAS_AGENT_SUBPROCESS_RETRIES", "3"))
        t0 = time.time()
        proc = None
        out_dir = self.results_root / "unknown"
        for attempt in range(1, max_attempts + 1):
            run_key = hashlib.sha256(
                f"{problem.problem_id}|{config.config_id}|{time.time()}|{attempt}".encode()
            ).hexdigest()[:12]
            out_dir = self.results_root / f"{problem.problem_id.replace('/', '_')}__{run_key}"
            env = os.environ.copy()
            env.update(
                {
                    "SWEBENCH_AGENTLESS_N": "1",
                    "SWEBENCH_AGENTLESS_DATASET": env.get(
                        "SWEBENCH_AGENTLESS_DATASET",
                        env.get("SWEBENCH_COMPAS_DATASET", "princeton-nlp/SWE-bench_Verified"),
                    ),
                    "SWEBENCH_AGENTLESS_INCLUDE_IDS": problem.problem_id,
                    "SWEBENCH_AGENTLESS_MODEL": _agentless_model_name(options.model_id),
                    "SWEBENCH_AGENTLESS_PROFILE": env.get("SWEBENCH_AGENTLESS_PROFILE", "full"),
                    "SWEBENCH_AGENTLESS_TOP_N": str(options.top_n),
                    "SWEBENCH_AGENTLESS_LOC_SAMPLES": env.get("SWEBENCH_AGENTLESS_LOC_SAMPLES", "4"),
                    "SWEBENCH_AGENTLESS_CONTEXT_WINDOW": str(options.context_window),
                    "SWEBENCH_AGENTLESS_MAX_SAMPLES": str(options.max_samples),
                    "SWEBENCH_AGENTLESS_REPAIR_LOC_COUNT": env.get(
                        "SWEBENCH_AGENTLESS_REPAIR_LOC_COUNT", "4"
                    ),
                    "SWEBENCH_AGENTLESS_EDIT_TEMPERATURE": str(edit_temperature),
                    "SWEBENCH_AGENTLESS_REPAIR_TEMPERATURE": str(edit_temperature),
                    "SWEBENCH_AGENT_TOP_P": str(api_top_p),
                    "SWEBENCH_AGENT_FREQUENCY_PENALTY": str(api_frequency_penalty),
                    "SWEBENCH_AGENTLESS_COT": "1" if options.cot else "0",
                    "SWEBENCH_AGENTLESS_DIFF_FORMAT": "1" if options.diff_format else "0",
                    "SWEBENCH_AGENTLESS_STRICT_FORMAT": env.get(
                        "SWEBENCH_AGENTLESS_STRICT_FORMAT", "1"
                    ),
                    "SWEBENCH_AGENT_API_MAX_RETRIES": env.get(
                        "SWEBENCH_AGENT_API_MAX_RETRIES", "240"
                    ),
                    "SWEBENCH_AGENT_API_RATE_SLEEP_S": env.get(
                        "SWEBENCH_AGENT_API_RATE_SLEEP_S", "30"
                    ),
                    "SWEBENCH_AGENT_INSTRUCTION_PREFIX": options.instruction or "",
                    "SWEBENCH_AGENTLESS_OUT": str(out_dir),
                }
            )
            try:
                proc = subprocess.run(
                    ["bash", self.script_path],
                    cwd=self.repo_dir,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=int(os.environ.get("COMPAS_AGENT_EVAL_TIMEOUT", "2400")),
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = time.time() - t0
                out_dir.mkdir(parents=True, exist_ok=True)
                timeout_stdout = exc.stdout or ""
                if isinstance(timeout_stdout, bytes):
                    timeout_stdout = timeout_stdout.decode("utf-8", errors="replace")
                (out_dir / "agentless_stdout.log").write_text(timeout_stdout)
                trace = {
                    "error_msg": "agentless_subprocess_timeout",
                    "fail_kind": "timeout",
                    "fail_code": "TIMEOUT",
                    "runtime_s": elapsed,
                    "stdout_file": str(out_dir / "agentless_stdout.log"),
                    "exception_type": "TimeoutExpired",
                    "exception_msg": str(exc),
                }
                if os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "1") == "1":
                    raise RuntimeError(
                        f"Agentless subprocess timed out for {problem.problem_id}. "
                        f"Output: {out_dir}"
                    ) from exc
                return 0.0, 0, 1, elapsed, 1, trace
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "agentless_stdout.log").write_text(proc.stdout or "")
            if proc.returncode == 0:
                break
            if attempt < max_attempts:
                time.sleep(float(os.environ.get("COMPAS_AGENT_SUBPROCESS_RETRY_SLEEP_S", "60")))
        elapsed = time.time() - t0
        assert proc is not None
        if proc.returncode != 0:
            trace = {
                "error_msg": "agentless_subprocess_failed",
                "fail_kind": "infra",
                "runtime_s": elapsed,
                "stdout_file": str(out_dir / "agentless_stdout.log"),
            }
            if os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "1") == "1":
                tail = "\n".join((proc.stdout or "").splitlines()[-80:])
                raise RuntimeError(
                    f"Agentless subprocess failed for {problem.problem_id} "
                    f"with return code {proc.returncode}. Output: {out_dir}\n{tail}"
                )
            return 0.0, 0, 1, elapsed, 1, trace

        summary_path = out_dir / "summary.json"
        if not summary_path.exists():
            trace = {
                "error_msg": "missing_summary",
                "fail_kind": "infra",
                "runtime_s": elapsed,
                "stdout_file": str(out_dir / "agentless_stdout.log"),
            }
            return 0.0, 0, 1, elapsed, 1, trace
        summary = json.loads(summary_path.read_text())
        resolved = float(summary.get("resolved") or 0) / max(1, int(summary.get("total") or 1))
        tokens = int(summary.get("tokens") or 0)
        if tokens <= 0:
            tokens = int(os.environ.get("COMPAS_AGENT_EST_TOKENS_PER_EVAL", "8000"))
        trace = build_agentless_trace(out_dir, problem.problem_id, elapsed)
        return resolved, tokens, 1, elapsed, 0, trace


class MiniSWEAgentBackend:
    """Run mini-SWE-agent on one SWE-bench instance for COMPAS search."""

    def __init__(
        self,
        *,
        repo_dir: str | None = None,
        results_root: str | None = None,
        python_bin: str | None = None,
    ):
        repo_root = str(Path(__file__).resolve().parents[1])
        self.repo_dir = repo_dir or os.environ.get("COMPAS_REPO_DIR", repo_root)
        self.python_bin = python_bin or os.environ.get("PYTHON", sys.executable)
        if results_root is None:
            project_root = os.environ.get("COMPAS_PROJECT_ROOT", repo_root)
            results_root = os.environ.get(
                "COMPAS_MINI_SWE_RESULTS_ROOT",
                str(Path(project_root) / "results" / "compas_mini_swe_eval"),
            )
        self.results_root = Path(results_root)
        self.results_root.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        problem: CodeProblem,
        config: PipelineConfig,
        options: AgentHarnessOptions,
        n_samples: int,
    ) -> tuple:
        del n_samples
        t0 = time.time()
        run_key = hashlib.sha256(
            f"{problem.problem_id}|{config.config_id}|{time.time()}".encode()
        ).hexdigest()[:12]
        out_dir = self.results_root / f"{problem.problem_id.replace('/', '_')}__{run_key}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Official-baseline mode: reproduce stock mini-SWE-agent with no COMPAS
        # prompt/sampling overrides, so the resolve rate is comparable to the
        # upstream leaderboard rather than to a COMPAS-tuned configuration.
        official_baseline = os.environ.get("COMPAS_AGENT_OFFICIAL_BASELINE", "0") == "1"
        prompt_config = (
            None if official_baseline
            else _write_mini_prompt_config(out_dir, options.instruction)
        )

        env = os.environ.copy()
        project_root = env.get("COMPAS_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("HF_HOME", f"{project_root}/cache/huggingface")
        env.setdefault("HF_DATASETS_CACHE", f"{project_root}/cache/huggingface/datasets")
        env.setdefault("SINGULARITY_CACHEDIR", f"{project_root}/cache/singularity")
        env.setdefault("APPTAINER_CACHEDIR", env["SINGULARITY_CACHEDIR"])
        env.setdefault("COMPAS_SINGULARITY_LOCK_DIR", f"{project_root}/cache/singularity_locks")
        env.setdefault("MSWEA_SINGULARITY_EXECUTABLE", f"{self.repo_dir}/scripts/singularity_locked.sh")
        env.setdefault("SWEBENCH_SIF_DIR", f"{project_root}/sif")
        env.setdefault("SWEBENCH_CONDA_DIR", f"{project_root}/sif/conda_envs_agentless")
        tmp_dir = out_dir / "_tmp"
        _reset_tmp_dir(tmp_dir)
        env["TMPDIR"] = str(tmp_dir)
        env["SINGULARITY_TMPDIR"] = str(tmp_dir)
        env["APPTAINER_TMPDIR"] = str(tmp_dir)
        env.setdefault("MSWEA_COST_TRACKING", "ignore_errors")
        env.setdefault(
            "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT",
            os.environ.get("COMPAS_MINI_SWE_MODEL_RETRIES", "3"),
        )
        config_args, runtime_manifest = build_mini_swe_config_args(
            model_id=options.model_id,
            temperature=float(options.temperature),
            top_p=float(options.top_p),
            official_baseline=official_baseline,
        )
        if prompt_config is not None:
            config_args.append(str(prompt_config))

        cmd = [
            self.python_bin,
            "-m",
            "minisweagent.run.benchmarks.swebench",
            "--subset",
            _mini_swe_subset_arg(env.get("SWEBENCH_COMPAS_DATASET", "princeton-nlp/SWE-bench_Verified")),
            "--split",
            "test",
            "--filter",
            f"^{re.escape(problem.problem_id)}$",
            "--output",
            str(out_dir),
            "--workers",
            os.environ.get("COMPAS_MINI_SWE_WORKERS", "1"),
            "--model",
            _mini_model_name(options.model_id),
            "--environment-class",
            "singularity",
            "--redo-existing",
        ]
        cmd.extend(_mini_model_class_args())
        for arg in config_args:
            cmd.extend(["--config", arg])

        # Record exactly how this run was invoked for reproducibility / auditing.
        try:
            (out_dir / "run_manifest.json").write_text(
                json.dumps(
                    {
                        "problem_id": problem.problem_id,
                        "model_id": options.model_id,
                        "mini_swe_model": _mini_model_name(options.model_id),
                        **runtime_manifest,
                        "workers": os.environ.get("COMPAS_MINI_SWE_WORKERS", "1"),
                        "config_args": config_args,
                        "prompt_config": str(prompt_config) if prompt_config else None,
                        "mini_swe_config": os.environ.get(
                            "COMPAS_MINI_SWE_CONFIG", "swebench.yaml"
                        ),
                    },
                    indent=2,
                )
            )
        except Exception:
            pass

        try:
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=self.repo_dir,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=int(os.environ.get("COMPAS_MINI_SWE_TIMEOUT", "5400")),
                )
            except subprocess.TimeoutExpired as exc:
                elapsed = time.time() - t0
                stdout = exc.stdout or ""
                if isinstance(stdout, bytes):
                    stdout = stdout.decode("utf-8", errors="replace")
                (out_dir / "mini_swe_stdout.log").write_text(stdout)
                trace = {
                    "error_msg": "mini_swe_subprocess_timeout",
                    "fail_kind": "timeout",
                    "fail_code": "TIMEOUT",
                    "runtime_s": elapsed,
                    "stdout_file": str(out_dir / "mini_swe_stdout.log"),
                    "exception_type": "TimeoutExpired",
                    "exception_msg": str(exc),
                }
                if os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "1") == "1":
                    raise RuntimeError(f"mini-SWE-agent timed out for {problem.problem_id}: {out_dir}") from exc
                return 0.0, _mini_estimated_tokens(), 1, elapsed, 1, trace

            elapsed = time.time() - t0
            (out_dir / "mini_swe_stdout.log").write_text(proc.stdout or "")
            if proc.returncode != 0:
                trace = {
                    "error_msg": "mini_swe_subprocess_failed",
                    "fail_kind": "infra",
                    "runtime_s": elapsed,
                    "stdout_file": str(out_dir / "mini_swe_stdout.log"),
                }
                if os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "1") == "1":
                    tail = "\n".join((proc.stdout or "").splitlines()[-80:])
                    raise RuntimeError(
                        f"mini-SWE-agent failed for {problem.problem_id} "
                        f"with return code {proc.returncode}. Output: {out_dir}\n{tail}"
                    )
                return 0.0, _mini_estimated_tokens(), 1, elapsed, 1, trace

            n_preds = _write_mini_preds_jsonl(out_dir)
            if n_preds <= 0:
                trace = build_mini_swe_trace(out_dir, problem.problem_id, elapsed, options.model_id)
                return 0.0, _mini_estimated_tokens(), 1, elapsed, 1, trace

            eval_backend = os.environ.get("SWEBENCH_MINI_EVAL_BACKEND", "official-image").strip().lower()
            eval_module = (
                "scripts.evaluate_swebench_official_image"
                if eval_backend in {"official", "official-image", "image"}
                else "scripts.evaluate_swebench_agentless"
            )
            eval_cmd = [
                self.python_bin,
                "-m",
                eval_module,
                "--predictions",
                str(out_dir / "preds.jsonl"),
                "--dataset-name",
                env.get("SWEBENCH_COMPAS_DATASET", "princeton-nlp/SWE-bench_Verified"),
                "--split",
                "test",
                "--swebench-dir",
                os.environ.get("SWEBENCH_EVAL_DIR", "swebench-eval/SWE-bench"),
                "--run-id",
                f"mini_compas_{run_key}",
                "--output-jsonl",
                str(out_dir / "eval_results.jsonl"),
                "--output-summary",
                str(out_dir / "eval_summary.json"),
                "--max-workers",
                "1",
                "--timeout",
                os.environ.get("COMPAS_MINI_SWE_EVAL_TIMEOUT", "1800"),
            ]
            if eval_module.endswith("evaluate_swebench_agentless"):
                eval_cmd.extend(["--sif-dir", env["SWEBENCH_SIF_DIR"]])
            try:
                _reset_tmp_dir(tmp_dir)
                eval_proc = subprocess.run(
                    eval_cmd,
                    cwd=self.repo_dir,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=int(os.environ.get("COMPAS_MINI_SWE_EVAL_TIMEOUT", "1800")) + 300,
                )
            except subprocess.TimeoutExpired as exc:
                eval_stdout = exc.stdout or ""
                if isinstance(eval_stdout, bytes):
                    eval_stdout = eval_stdout.decode("utf-8", errors="replace")
                (out_dir / "mini_swe_eval_stdout.log").write_text(eval_stdout)
                trace = build_mini_swe_trace(out_dir, problem.problem_id, elapsed, options.model_id)
                trace.update(
                    {
                        "error_msg": "mini_swe_eval_timeout",
                        "fail_kind": "timeout",
                        "fail_code": "TIMEOUT",
                        "exception_type": "TimeoutExpired",
                        "exception_msg": str(exc),
                        "eval_stdout_file": str(out_dir / "mini_swe_eval_stdout.log"),
                    }
                )
                if os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "1") == "1":
                    raise RuntimeError(
                        f"mini-SWE-agent eval timed out for {problem.problem_id}: {out_dir}"
                    ) from exc
                return 0.0, _mini_estimated_tokens(), 1, elapsed, 1, trace
            (out_dir / "mini_swe_eval_stdout.log").write_text(eval_proc.stdout or "")
            if eval_proc.returncode != 0 and os.environ.get("COMPAS_AGENT_STRICT_ERRORS", "1") == "1":
                tail = "\n".join((eval_proc.stdout or "").splitlines()[-80:])
                raise RuntimeError(f"mini-SWE-agent eval failed for {problem.problem_id}: {out_dir}\n{tail}")

            summary = _read_json(out_dir / "eval_summary.json")
            resolved = float(summary.get("resolved") or 0) / max(1, int(summary.get("total") or 1))
            trace = build_mini_swe_trace(out_dir, problem.problem_id, elapsed, options.model_id)
            calls = int(trace.get("api_calls") or 1)
            tokens = int(trace.get("tokens") or 0)
            if tokens <= 0:
                tokens = max(1, int(round(float(elapsed))))
                trace["tokens"] = tokens
                trace["cost_source"] = "runtime_s"
            else:
                trace["cost_source"] = trace.get("cost_source") or "tokens"
            return resolved, tokens, calls, elapsed, 0 if eval_proc.returncode == 0 else 1, trace
        finally:
            _cleanup_tmp_dir(tmp_dir)


def create_agent_evaluator(agent_backend: str, **kwargs) -> Callable:
    """Create a COMPAS-compatible evaluator for an agent backend."""
    if agent_backend == "dry-run":
        backend: AgentBackend = DryRunAgentBackend()
    elif agent_backend == "agentless":
        backend = AgentlessCLIBackend(**kwargs)
    elif agent_backend in {"mini-swe-agent", "mini"}:
        backend = MiniSWEAgentBackend(**kwargs)
    else:
        raise ValueError(f"Unknown agent backend: {agent_backend}")

    def evaluate(problem: CodeProblem, config: PipelineConfig, n_samples: int = 1) -> tuple:
        options = config_to_agent_options(config)
        return backend.evaluate(problem, config, options, n_samples)

    return evaluate
