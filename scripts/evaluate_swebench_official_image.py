"""Evaluate SWE-bench predictions with official per-instance images."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path

from src.swebench_official_image_eval import (
    classify_failure,
    clean_swebench_output,
    clip_text,
    evaluate_with_official_images,
    first_existing,
    load_jsonl,
    read_json,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--dataset-name", default="princeton-nlp/SWE-bench_Verified")
    parser.add_argument("--split", default="test")
    parser.add_argument("--swebench-dir", default="swebench-eval/SWE-bench")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-summary", required=True)
    parser.add_argument("--progress-jsonl", default="")
    parser.add_argument("--progress-summary", default="")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    predictions_path = Path(args.predictions)
    predictions = load_jsonl(predictions_path)
    print(f"Loaded {len(predictions)} predictions from {predictions_path}")

    runnable_predictions = [pred for pred in predictions if (pred.get("model_patch") or "").strip()]
    skipped_empty = len(predictions) - len(runnable_predictions)
    if skipped_empty:
        print(f"Skipping official-image evaluation for {skipped_empty} empty patches")

    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    progress_jsonl = Path(args.progress_jsonl) if args.progress_jsonl else output_jsonl.parent / "eval_progress.jsonl"
    progress_summary = Path(args.progress_summary) if args.progress_summary else output_jsonl.parent / "progress_live.json"

    initial_completed = 0
    with progress_jsonl.open("w") as f:
        for pred in predictions:
            patch = pred.get("model_patch") or ""
            if patch.strip():
                continue
            row = {
                "instance_id": pred.get("instance_id"),
                "resolved": False,
                "has_patch": False,
                "failure_type": pred.get("failure_type") or "no_patch",
                "completed": True,
            }
            f.write(json.dumps(row) + "\n")
            initial_completed += 1
    progress_summary.write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "stage": "official_image_evaluation",
                "total": len(predictions),
                "completed": initial_completed,
                "resolved": 0,
                "pending": max(0, len(predictions) - initial_completed),
                "resolve_rate_so_far": 0.0,
                "progress_jsonl": str(progress_jsonl),
            },
            indent=2,
        )
        + "\n"
    )

    results = evaluate_with_official_images(
        patches=runnable_predictions,
        dataset_name=args.dataset_name,
        split=args.split,
        swebench_dir=args.swebench_dir,
        run_id=args.run_id,
        max_workers=args.max_workers,
        timeout=args.timeout,
        output_dir=str(output_jsonl.parent),
        progress_jsonl=str(progress_jsonl),
        progress_summary=str(progress_summary),
        progress_total=len(predictions),
        progress_completed_offset=initial_completed,
        reset_progress=False,
    )

    records = []
    with output_jsonl.open("w") as f:
        for pred in predictions:
            patch = pred.get("model_patch") or ""
            instance_id = pred["instance_id"]
            log_root = output_jsonl.parent / "eval_logs" / instance_id
            report_path = first_existing(["report.json", "*report*.json", "**/report.json"], log_root)
            test_output_path = first_existing(["test_output.txt", "*test_output*", "**/*test_output*"], log_root)
            instance_log_path = first_existing(["run_instance.log", "instance.log", "*.log", "**/*.log"], log_root)
            report = read_json(report_path)
            instance_report = report.get(instance_id, {}) if isinstance(report, dict) else {}
            report_error = str(instance_report.get("error") or "") if isinstance(instance_report, dict) else ""
            test_output_snippet = ""
            if test_output_path and test_output_path.exists():
                test_output_snippet = clean_swebench_output(test_output_path.read_text(errors="replace"))
            instance_log_tail = ""
            if instance_log_path and instance_log_path.exists():
                instance_log_tail = clip_text(instance_log_path.read_text(errors="replace"), 2000)
            resolved = bool(results.get(instance_id, False))
            has_patch = bool(patch.strip())
            failure_type = classify_failure(
                resolved=resolved,
                has_patch=has_patch,
                pred_failure_type=pred.get("failure_type"),
                report_error=report_error,
                test_output_snippet=test_output_snippet,
                instance_log_tail=instance_log_tail,
            )
            record = {
                "instance_id": instance_id,
                "model_name_or_path": pred.get("model_name_or_path", "mini-swe-agent"),
                "resolved": resolved,
                "has_patch": has_patch,
                "patch_chars": len(patch),
                "failure_type": failure_type,
                "prediction_file": str(predictions_path),
                "report_file": str(report_path) if report_path else "",
                "test_output_file": str(test_output_path) if test_output_path else "",
                "test_output_snippet": test_output_snippet,
                "instance_log_file": str(instance_log_path) if instance_log_path else "",
                "instance_log_tail": instance_log_tail,
            }
            records.append(record)
            f.write(json.dumps(record) + "\n")

    failure_counts = Counter(
        row.get("failure_type") or "evaluated_failed"
        for row in records
        if not row.get("resolved")
    )
    patch_counts = Counter("has_patch" if row.get("has_patch") else "no_patch" for row in records)
    summary = {
        "run_id": args.run_id,
        "dataset_name": args.dataset_name,
        "split": args.split,
        "total": len(records),
        "resolved": sum(1 for row in records if row.get("resolved")),
        "resolve_rate": (sum(1 for row in records if row.get("resolved")) / len(records) if records else 0.0),
        "has_patch": patch_counts["has_patch"],
        "no_patch": patch_counts["no_patch"],
        "failure_counts": dict(sorted(failure_counts.items())),
        "results_jsonl": str(output_jsonl),
        "prediction_file": str(predictions_path),
        "eval_backend": "official-image",
    }
    output_summary = Path(args.output_summary)
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
