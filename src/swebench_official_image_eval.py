"""SWE-bench evaluation using official per-instance images via Singularity.

The micromamba fallback evaluator is useful when official images are absent,
but it is not equivalent for every repo.  In particular, SWE-bench Verified
Mini Sphinx gold patches fail under the fallback env and pass in the official
``swebench/sweb.eval`` image.  This module scores predictions inside those
official images while avoiding a nested Docker dependency.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clip_text(text: str, limit: int = 2000) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[-limit:]


def first_existing(patterns: list[str], root: Path) -> Path | None:
    if not root.exists():
        return None
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def read_json(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def clean_swebench_output(text: str, limit: int = 2000) -> str:
    lines = str(text or "").splitlines()
    markers = (
        "FAIL:", "FAILED", "ERROR:", "Traceback", "AssertionError",
        "E       ", "Expected", "Actual", "short test summary",
    )
    useful = [line for line in lines if any(marker in line for marker in markers)]
    if useful:
        return clip_text("\n".join(useful), limit)
    noisy = ("INFO:    ", "+ source ", "++", "+++", "++++", "set -")
    cleaned = [line for line in lines if line.strip() and not line.lstrip().startswith(noisy)]
    return clip_text("\n".join(cleaned) if cleaned else text, limit)


def classify_failure(
    *,
    resolved: bool,
    has_patch: bool,
    pred_failure_type: str | None,
    report_error: str,
    test_output_snippet: str,
    instance_log_tail: str,
) -> str | None:
    if resolved:
        return None
    if pred_failure_type:
        return pred_failure_type
    if not has_patch:
        return "no_patch"
    control = f"{report_error}\n{test_output_snippet}\n{instance_log_tail}".lower()
    if "timeout" in control or "timed out" in control:
        return "timeout"
    infra_markers = (
        "patch apply failed", "no space left on device", "disk quota exceeded",
        "failed to mount", "fuse: device not found",
    )
    return "infra" if any(marker in control for marker in infra_markers) else "evaluated_failed"


def _load_dataset_rows(dataset_name: str, split: str) -> list[dict]:
    from datasets import load_dataset, load_from_disk

    path = Path(dataset_name)
    if path.exists():
        ds = load_from_disk(str(path))
        if hasattr(ds, "keys"):
            if split not in ds:
                raise ValueError(f"No split '{split}' in {dataset_name}; splits={list(ds.keys())}")
            ds = ds[split]
    else:
        ds = load_dataset(dataset_name, split=split)
    return [dict(row) for row in ds]


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _run_one_official_image(
    instance: dict,
    prediction: str,
    log_dir: Path,
    timeout: int,
    swebench_dir: str,
) -> dict:
    import sys
    from minisweagent.environments.singularity import SingularityEnvironment
    from minisweagent.run.benchmarks.swebench import get_swebench_docker_image_name

    sys.path.insert(0, swebench_dir)
    from swebench.harness.grading import get_eval_report
    from swebench.harness.test_spec.test_spec import make_test_spec

    instance_id = instance["instance_id"]
    log_dir.mkdir(parents=True, exist_ok=True)
    test_output_path = log_dir / "test_output.txt"
    report_path = log_dir / "report.json"
    instance_log_path = log_dir / "run_instance.log"

    env: Optional[SingularityEnvironment] = None
    try:
        image = "docker://" + get_swebench_docker_image_name(instance)
        test_spec = make_test_spec(instance)
        patch_b64 = base64.b64encode(prediction.encode()).decode()
        eval_b64 = base64.b64encode(test_spec.eval_script.encode()).decode()
        safe_iid = re.sub(r"[^A-Za-z0-9_.-]+", "_", instance_id)
        patch_path = f"/tmp/swebench_{safe_iid}_model.patch"
        eval_path = f"/tmp/swebench_{safe_iid}_eval.sh"
        executable = os.environ.get(
            "MSWEA_SINGULARITY_EXECUTABLE",
            str(Path(__file__).resolve().parents[1] / "scripts" / "singularity_locked.sh"),
        )
        env = SingularityEnvironment(
            image=image,
            cwd="/testbed",
            executable=executable,
            exec_args=["--cleanenv", "--no-home"],
            env={"BASH_ENV": "/root/.bashrc"},
            timeout=timeout,
        )
        command = f"""
set -e
python - <<'INPY'
import base64, pathlib
pathlib.Path('{patch_path}').write_bytes(base64.b64decode('{patch_b64}'))
pathlib.Path('{eval_path}').write_bytes(base64.b64decode('{eval_b64}'))
INPY
git -C /testbed apply {patch_path}
bash {eval_path}
rm -f {patch_path} {eval_path}
"""
        out = env.execute({"command": command}, cwd="/testbed", timeout=timeout)
        output = str(out.get("output") or "")
        test_output_path.write_text(output)
        instance_log_path.write_text(
            f"image={image}\nreturncode={out.get('returncode')}\n"
            f"executable={executable}\n"
        )
        report = get_eval_report(
            test_spec=test_spec,
            prediction={"instance_id": instance_id, "model_patch": prediction},
            test_log_path=test_output_path,
            include_tests_status=True,
        )
        _write_json(report_path, report)
        return report
    except Exception as exc:
        instance_log_path.write_text(f"error={type(exc).__name__}: {exc}\n")
        report = {instance_id: {"resolved": False, "error": str(exc)}}
        _write_json(report_path, report)
        test_output_path.write_text("")
        return report
    finally:
        if env is not None and os.environ.get("SWEBENCH_OFFICIAL_IMAGE_CLEANUP", "1") != "0":
            env.cleanup()


def evaluate_with_official_images(
    patches: list[dict],
    dataset_name: str,
    split: str,
    swebench_dir: str,
    run_id: str,
    max_workers: int = 1,
    timeout: int = 1800,
    output_dir: Optional[str] = None,
    progress_jsonl: Optional[str] = None,
    progress_summary: Optional[str] = None,
    progress_total: Optional[int] = None,
    progress_completed_offset: int = 0,
    progress_resolved_offset: int = 0,
    reset_progress: bool = True,
) -> dict[str, bool]:
    rows = _load_dataset_rows(dataset_name, split)
    id_to_instance = {row["instance_id"]: row for row in rows}
    pred_map = {p["instance_id"]: p.get("model_patch", "") for p in patches}
    to_eval = [(id_to_instance[iid], pred_map[iid]) for iid in pred_map if iid in id_to_instance]
    missing = [iid for iid in pred_map if iid not in id_to_instance]

    log_root = Path(output_dir or f"results/swebench_official_image_eval_{run_id}") / "eval_logs"
    log_root.mkdir(parents=True, exist_ok=True)
    progress_jsonl_path = Path(progress_jsonl) if progress_jsonl else None
    progress_summary_path = Path(progress_summary) if progress_summary else None
    progress_seen: set[str] = set()
    progress_total_count = int(progress_total if progress_total is not None else len(to_eval) + len(missing))
    results: dict[str, bool] = {}

    if progress_jsonl_path:
        progress_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if reset_progress:
            progress_jsonl_path.write_text("")
    if progress_summary_path:
        progress_summary_path.parent.mkdir(parents=True, exist_ok=True)

    def write_summary() -> None:
        if not progress_summary_path:
            return
        completed = progress_completed_offset + len(progress_seen)
        resolved_count = progress_resolved_offset + sum(1 for value in results.values() if value)
        _write_json(
            progress_summary_path,
            {
                "run_id": run_id,
                "stage": "official_image_evaluation",
                "total": progress_total_count,
                "completed": completed,
                "resolved": resolved_count,
                "pending": max(0, progress_total_count - completed),
                "resolve_rate_so_far": (resolved_count / completed) if completed else 0.0,
                "progress_jsonl": str(progress_jsonl_path) if progress_jsonl_path else "",
            },
        )

    def append_progress(row: dict) -> None:
        iid = str(row.get("instance_id") or "")
        if iid:
            progress_seen.add(iid)
        if progress_jsonl_path:
            with progress_jsonl_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        write_summary()

    write_summary()
    for iid in missing:
        results[iid] = False
        append_progress({"instance_id": iid, "resolved": False, "failure_type": "missing_instance"})

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _run_one_official_image,
                instance,
                prediction,
                log_root / instance["instance_id"],
                timeout,
                swebench_dir,
            ): instance["instance_id"]
            for instance, prediction in to_eval
        }
        for future in as_completed(futures):
            iid = futures[future]
            report = future.result()
            instance_report = report.get(iid, {}) if isinstance(report, dict) else {}
            resolved = bool(instance_report.get("resolved", False))
            results[iid] = resolved
            logger.info("[%s] resolved=%s", iid, resolved)
            append_progress(
                {
                    "instance_id": iid,
                    "resolved": resolved,
                    "failure_type": None if resolved else instance_report.get("error"),
                    "completed": True,
                    "report_file": str(log_root / iid / "report.json"),
                    "test_output_file": str(log_root / iid / "test_output.txt"),
                    "instance_log_file": str(log_root / iid / "run_instance.log"),
                }
            )
    return results
