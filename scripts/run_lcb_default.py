"""Evaluate one fixed LiveCodeBench invocation policy on test problems."""

import argparse
import json
import os
import random
import time


def _collect_hw_info() -> dict:
    """Capture reviewer-relevant GPU information for reproducibility."""
    info: dict = {}
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(
                {
                    "gpu_name": torch.cuda.get_device_name(0),
                    "gpu_memory_gb": round(props.total_memory / 1e9, 1),
                    "gpu_count": torch.cuda.device_count(),
                }
            )
    except Exception:  # noqa: BLE001
        pass
    return info

import numpy as np

from src.config import PipelineConfig
from src.data import (
    load_livecodebench,
    load_livecodebench_functional,
    load_livecodebench_stdin,
    load_livecodebench_all,
    load_mbpp_few_shot_examples,
)
from src.evaluation_dataset import EvaluationDataset, set_dataset
from src.evaluator import create_evaluator
from src.metrics import attach_protocol_v2_metrics, infer_n_passed


def run_default_config_eval(
    model_id: str = "qwen2.5-coder-7b",
    template_id: str = "zero_shot",
    strategy_id: str = "single_pass",
    sampling_id: str = "low_temperature_decoding",
    dataset: str = "livecodebench",
    n_train: int = 0,
    n_test: int = 10,
    train_version: str = "",
    test_version: str = "v6",
    n_samples_online: int = 10,
    output_dir: str = "results/lcb_default",
    seed: int = 42,
    resume: bool = False,
    dataset_path: str = "results/evaluation_dataset.jsonl",
    problem_type: str = "functional",
    start_date: str = "",
    end_date: str = "",
):
    random.seed(seed)
    np.random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)
    if resume:
        print("NOTE: --resume is deprecated. Cache reuse is always enabled.")

    dataset_dir = os.path.dirname(dataset_path)
    if dataset_dir:
        os.makedirs(dataset_dir, exist_ok=True)

    set_dataset(EvaluationDataset(dataset_path))
    _loaders = {
        "functional": load_livecodebench_functional,
        "stdin": load_livecodebench_stdin,
        "all": load_livecodebench_all,
    }
    if start_date or end_date:
        from datetime import datetime
        all_probs = load_livecodebench(test_version)
        _filter_fns = {
            "functional": lambda p: bool(p.starter_code) and p.test_type == "functional",
            "stdin": lambda p: not p.starter_code and p.test_type == "stdin",
            "all": lambda p: True,
        }
        _filt = _filter_fns[problem_type]
        start_dt = datetime.fromisoformat(start_date) if start_date else None
        end_dt = datetime.fromisoformat(end_date) if end_date else None
        problems = []
        for p in all_probs:
            if not _filt(p):
                continue
            if p.contest_date:
                try:
                    d = datetime.fromisoformat(p.contest_date.replace("Z", ""))
                    if start_dt and d < start_dt:
                        continue
                    if end_dt and d > end_dt:
                        continue
                except Exception:
                    continue
            problems.append(p)
        problems = problems[:n_test]
    elif test_version.startswith("random"):
        from scripts.run_lcb_experiments import _load_problem_splits

        _, problems = _load_problem_splits(
            n_train=n_train or 0,
            n_test=n_test,
            train_version=train_version or "release_v5",
            test_version=test_version,
            problem_type=problem_type,
            seed=seed,
        )
    else:
        problems = _loaders[problem_type](test_version)[:n_test]

    print("=" * 80)
    print("LiveCodeBench fixed-policy baseline")
    print("=" * 80)
    print(f"Model: {model_id}")
    print(f"Config: {template_id}/{strategy_id}/{sampling_id}")
    print(f"Test problems: {len(problems)} ({test_version})")
    print(f"Samples per test problem: {n_samples_online}")
    print("Cache reuse: ON (always)")
    print(f"Shared dataset cache: {dataset_path}")
    print()

    few_shot_examples = load_mbpp_few_shot_examples()
    evaluate = create_evaluator(
        model_id=model_id,
        few_shot_examples=few_shot_examples,
        experiment_name="lcb_default_online",
    )
    config = PipelineConfig(
        model_id=model_id,
        template_id=template_id,
        strategy_id=strategy_id,
        sampling_id=sampling_id,
    )

    t0 = time.time()
    rows = []
    total_tokens = 0
    total_calls = 0
    total_compile_errors = 0
    total_gen_time = 0.0

    for i, problem in enumerate(problems, start=1):
        print(f"[{i}/{len(problems)}] {problem.problem_id}")
        result = evaluate(
            problem,
            config,
            n_samples_online,
        )
        pass_at_1, tokens, calls, gen_time, compile_errors = result[:5]
        n_total = max(1, int(n_samples_online))
        n_passed = infer_n_passed(pass_at_1, n_total)
        rows.append(
            {
                "problem_id": problem.problem_id,
                "pass_at_1": pass_at_1,
                "n_passed": n_passed,
                "n_total": n_total,
                "tokens": tokens,
                "calls": calls,
                "compile_errors": compile_errors,
            }
        )
        total_tokens += tokens
        total_calls += calls
        total_compile_errors += compile_errors
        total_gen_time += gen_time

    mean_pass, mean_pass5, mean_pass10, mean_avg8 = attach_protocol_v2_metrics(
        rows,
        default_n_total=max(1, int(n_samples_online)),
        deterministic_repeats=10,
    )

    out = {
        "method": "DefaultConfig",
        "config_id": config.config_id,
        "model_id": model_id,
        "hw_info": _collect_hw_info(),
        "template_id": template_id,
        "strategy_id": strategy_id,
        "sampling_id": sampling_id,
        "n_test": len(problems),
        "test_version": test_version,
        "n_samples_online": n_samples_online,
        "seed": seed,
        "mean_pass_at_1": mean_pass,
        "mean_pass_at_5": mean_pass5,
        "mean_pass_at_10": mean_pass10,
        "mean_avg_at_8": mean_avg8,
        "online_tokens": total_tokens,
        "online_calls": total_calls,
        "compile_errors": total_compile_errors,
        "online_time_s": total_gen_time,
        "test_results": rows,
    }

    out_path = os.path.join(output_dir, "default_config_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print()
    print("=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"Config: {config.config_id}")
    print(f"Mean pass@1: {mean_pass:.3f}")
    print(f"Mean pass@5: {mean_pass5:.3f}")
    print(f"Mean pass@10: {mean_pass10:.3f}")
    print(f"Mean avg@8: {mean_avg8:.3f}")
    print(f"Tokens: {total_tokens:,}")
    print(f"Calls: {total_calls}")
    print(f"Compile errors: {total_compile_errors}")
    print(f"Results saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="single-model LiveCodeBench default-config baseline")
    parser.add_argument("--model-id", type=str, default="deepseek-v4-flash")
    parser.add_argument("--template-id", type=str, default="zero_shot")
    parser.add_argument("--strategy-id", type=str, default="single_pass")
    parser.add_argument("--sampling-id", type=str, default="low_temperature_decoding")
    parser.add_argument("--dataset", type=str, default="livecodebench",
                        choices=["livecodebench"],
                        help="Benchmark dataset to evaluate on")
    parser.add_argument("--n-train", type=int, default=0,
                        help="Training split size, used only for random test splits")
    parser.add_argument("--n-test", type=int, default=10)
    parser.add_argument("--train-version", type=str, default="",
                        help="Training split, used only for random test splits")
    parser.add_argument("--test-version", type=str, default="v6")
    parser.add_argument("--n-samples-online", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="results/lcb_default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Deprecated: cache reuse is always on")
    parser.add_argument("--dataset-path", type=str, default="results/evaluation_dataset.jsonl")
    parser.add_argument("--problem-type", type=str, default="functional",
                        choices=["functional", "stdin", "all"],
                        help="Which LCB problem types to evaluate (default: functional)")
    parser.add_argument("--start-date", type=str, default="",
                        help="Filter problems on or after this date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="",
                        help="Filter problems on or before this date (YYYY-MM-DD)")
    args = parser.parse_args()

    run_default_config_eval(
        model_id=args.model_id,
        template_id=args.template_id,
        strategy_id=args.strategy_id,
        sampling_id=args.sampling_id,
        dataset=args.dataset,
        n_train=args.n_train,
        n_test=args.n_test,
        train_version=args.train_version,
        test_version=args.test_version,
        n_samples_online=args.n_samples_online,
        output_dir=args.output_dir,
        seed=args.seed,
        resume=args.resume,
        dataset_path=args.dataset_path,
        problem_type=args.problem_type,
        start_date=args.start_date,
        end_date=args.end_date,
    )
