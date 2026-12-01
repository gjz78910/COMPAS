"""Component-ablation entry point for COMPAS experiments.

Wraps the standard COMPAS workflow with a flexible ablation mechanism.
Add ``--phase2-ablate component1,component2`` to disable specific phase-2 components.

Supported ablation components:
  history-pack        Disable phase-2 history pack (phase-2 starts from zero_shot seed only)
  no-prompt-opt       Fix instruction; evolve sampling params only
  no-sampling-opt     Fix sampling params; evolve instruction only
  no-difficulty-grouping  Merge all difficulties into one group per type
  no-type-grouping    Merge all problem types into one group per difficulty
  no-model-selection  Skip Stage 1 model selection (multi-model pool only)
  gate                Disable acceptance gate (always accept new candidates)
  reflection-context  Remove history/leaderboard from reflection LLM context

Example:
    python -m scripts.run_lcb_ablation \\
        --model-id deepseek-v4-flash --model-pool deepseek-v4-flash \\
        --train-version release_v1 --test-version v2 \\
        --n-train 9999 --n-test 111 --problem-type all \\
        --max-tokens 1000000 \\
        --n-samples 1 --n-samples-online 10 \\
        --phase2-ablate history-pack \\
        --dataset-path results/evaluation_dataset.jsonl \\
        --output-dir results/ablation_no_history
"""
import sys
import argparse

from src.compas_ablation import parse_ablate_arg, build_runner_kwargs, VALID_COMPONENTS
from scripts.run_lcb_experiments import run_lcb_workflow


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser: same as run_lcb_experiments but without baselines + adds --phase2-ablate."""
    p = argparse.ArgumentParser(
        description="COMPAS component-ablation runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Dataset / split ──────────────────────────────────────────────────────
    p.add_argument("--n-train", type=int, default=9999)
    p.add_argument("--n-test", type=int, default=111)
    p.add_argument("--train-version", type=str, default="release_v1")
    p.add_argument("--test-version", type=str, default="v2")
    p.add_argument("--problem-type", type=str, default="all", choices=["all", "functional", "stdin"])
    p.add_argument("--dataset-path", type=str,
                   default="results/evaluation_dataset.jsonl")
    p.add_argument("--dataset", type=str, default="livecodebench",
                   choices=["livecodebench"],
                   help="Benchmark dataset (default: livecodebench)")

    # ── Model ────────────────────────────────────────────────────────────────
    p.add_argument("--model-id", type=str, default="deepseek-v4-flash")
    p.add_argument("--model-pool", type=str, default="deepseek-v4-flash",
                   help="Comma-separated model pool for COMPAS Stage 2")

    # ── Budget / experiment ───────────────────────────────────────────────────
    p.add_argument("--fixed-history-pack", action="store_true", help="Load the named training history directly")
    p.add_argument("--joint-model-search", action="store_true",
                   help="Initialize balanced model assignments and tune model, prompt and decoding together")
    p.add_argument("--raw-token-budget", action="store_true", help="Use raw input and output tokens")
    p.add_argument("--max-tokens", type=int, default=1000000)
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--n-samples-online", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="results/lcb_ablation")

    # ── Phase-2 tuning params ────────────────────────────────────────────────
    p.add_argument("--phase2-mini-batch-size", type=int, default=20)
    p.add_argument("--phase2-gate-batch-size", type=int, default=20)
    p.add_argument("--phase2-gate-min-extra-solved", type=int, default=1)
    p.add_argument("--phase2-avg-tokens-per-eval", type=int, default=8000)
    p.add_argument("--phase2-target-epochs", type=int, default=2)
    p.add_argument("--phase2-reflect-max-failures", type=int, default=10)
    p.add_argument("--phase2-reflect-max-successes", type=int, default=10)
    p.add_argument("--phase2-reflect-leaderboard-size", type=int, default=3)
    p.add_argument("--phase2-round-trace-dump", dest="phase2_round_trace_dump", action="store_true", default=True)
    p.add_argument("--phase2-round-trace-mode", type=str, default="compact")
    p.add_argument("--phase2-round-trace-full-on-error", dest="phase2_round_trace_full_on_error",
                   action="store_true", default=True)
    p.add_argument("--phase2-history-pack-path", type=str,
                   default="results/seed_history/phase2_history_pack.json")

    # ── COMPAS online replay overrides ───────────────────────────────────────
    p.add_argument("--compas-online-force-sampling-id", type=str, default="")
    p.add_argument("--compas-online-force-template-id", type=str, default="")
    p.add_argument("--compas-online-force-strategy-id", type=str, default="")
    p.add_argument("--compas-online-force-no-instruction-prefix", action="store_true", default=False)

    # ── Ablation ─────────────────────────────────────────────────────────────
    p.add_argument(
        "--phase2-ablate",
        type=str,
        default="",
        help=(
            "Comma-separated phase-2 ablation components to disable. "
            f"Supported: {', '.join(sorted(VALID_COMPONENTS))}"
        ),
    )

    # ── Skip all non-COMPAS baselines (always true for ablation runs) ────────
    # Kept as hidden flags so this script accepts the same CLI as run_lcb_experiments
    p.add_argument("--skip-random", action="store_true", default=True)
    p.add_argument("--skip-smac3", action="store_true", default=True)
    p.add_argument("--skip-flat-nsga2", action="store_true", default=True)
    p.add_argument("--skip-ecotune", action="store_true", default=True)
    p.add_argument("--skip-routellm", action="store_true", default=True)
    p.add_argument("--skip-compas", action="store_true", default=False)
    p.add_argument("--model-probe-budget-ratio", type=float, default=0.0)
    p.add_argument("--group-refinement-budget-ratio", type=float, default=0.0)
    p.add_argument("--model-expansion-budget-ratio", type=float, default=0.0)

    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()

    # Parse and apply ablation config
    ablation = parse_ablate_arg(args.phase2_ablate)
    if ablation.components:
        print(f"[ablation] Active components: {ablation}", flush=True)

    model_pool = [m.strip() for m in args.model_pool.split(",") if m.strip()] or None

    # Build base kwargs for run_lcb_workflow
    base_kwargs = dict(
        n_train=args.n_train,
        n_test=args.n_test,
        train_version=args.train_version,
        test_version=args.test_version,
        dataset=args.dataset,
        model_id=args.model_id,
        model_pool=model_pool,
        joint_model_search=args.joint_model_search,
        fixed_history_pack=args.fixed_history_pack,
        cost_normalization="none" if args.raw_token_budget else "auto",
        large_model_cost_multiplier=1.0 if args.raw_token_budget else 0.0,
        n_samples=args.n_samples,
        n_samples_online=args.n_samples_online,
        max_tokens=args.max_tokens,
        output_dir=args.output_dir,
        seed=args.seed,
        skip_compas=args.skip_compas,
        skip_promisetune=True,
        skip_ecotune=True,
        skip_routellm=True,
        use_reported_design=True,
        compas_version="v3",
        problem_type=args.problem_type,
        dataset_path=args.dataset_path,
        model_probe_budget_ratio=args.model_probe_budget_ratio,
        group_refinement_budget_ratio=args.group_refinement_budget_ratio,
        model_expansion_budget_ratio=args.model_expansion_budget_ratio,
        compas_online_force_sampling_id=args.compas_online_force_sampling_id,
        compas_online_force_template_id=args.compas_online_force_template_id,
        compas_online_force_strategy_id=args.compas_online_force_strategy_id,
        compas_online_force_no_instruction_prefix=args.compas_online_force_no_instruction_prefix,
        phase2_mini_batch_size=args.phase2_mini_batch_size,
        phase2_gate_batch_size=args.phase2_gate_batch_size,
        phase2_gate_min_extra_solved=args.phase2_gate_min_extra_solved,
        phase2_reflect_max_failures=args.phase2_reflect_max_failures,
        phase2_reflect_max_successes=args.phase2_reflect_max_successes,
        phase2_reflect_leaderboard_size=args.phase2_reflect_leaderboard_size,
        phase2_round_trace_dump=args.phase2_round_trace_dump,
        phase2_round_trace_mode=args.phase2_round_trace_mode,
        phase2_round_trace_full_on_error=args.phase2_round_trace_full_on_error,
        phase2_history_pack_path=args.phase2_history_pack_path,
        # ablation new params (default = no ablation)
        fix_instruction=False,
        fix_sampling=False,
        group_by_difficulty=True,
        group_by_type=True,
    )

    # Apply ablation overrides
    kwargs = build_runner_kwargs(ablation, base_kwargs)

    run_lcb_workflow(**kwargs)


if __name__ == "__main__":
    main()
