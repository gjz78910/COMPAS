"""Compute offline/online/input/output raw token accounting for every reported experiment.

Reproduces the token totals in supplementary.tex's "Raw token usage" tables:
offline (search) vs online (deployment) totals, and, where per-call
input:output accounting was recorded in the raw file, the measured input
and output split. Not every run recorded per-call tokens_in/tokens_out
(only COMPAS's LiveCodeBench runs and all SWE-bench runs did); everything
else reports the combined total only, exactly as the appendix states.

Each raw-result row's 'tokens' field is sometimes a multiple of its own
tokens_in+tokens_out (when a result was replayed across several samples
without a fresh per-sample token log), so this script scales tokens_in and
tokens_out by tokens / (tokens_in + tokens_out) per row before summing, to
keep the input:output split consistent with the row's own recorded total.

Usage:
    python -m scripts.compute_token_accounting --experiment lcb_v6_seed42
    python -m scripts.compute_token_accounting --all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/raw_results/manifest.json"

LCB_EXPERIMENTS = ["lcb_primary_raw_budget", "lcb_v6_seed42", "lcb_v6_seed7", "lcb_v6_seed123", "lcb_v6_seed2024", "lcb_v6_seed31337",
           "lcb_random_split_seed42", "lcb_devstral_seed42", "lcb_qwen_seed42", "lcb_component_ablation_seed42", "lcb_sensitivity_seed42"]


def load_node(path: str, key: str | None) -> dict:
    with open(ROOT / path, encoding="utf-8") as f:
        data = json.load(f)
    node = data
    if key:
        for part in key.split("."):
            node = node[part]
    return node


def reconcile_in_out(rows: list[dict], get_tok, get_in, get_out) -> tuple[int, int, int, bool]:
    """Scale each row's in/out split to match its own recorded token total, then sum."""
    total_in = total_out = total_tok = 0.0
    has_split = False
    for row in rows:
        tok = get_tok(row) or 0
        total_tok += tok
        tin, tout = get_in(row), get_out(row)
        if tin is None or tout is None:
            continue
        has_split = True
        denom = (tin or 0) + (tout or 0)
        if denom > 0:
            mult = tok / denom
            total_in += tin * mult
            total_out += tout * mult
    return round(total_in), round(total_out), round(total_tok), has_split


def compute_lcb_experiment(path: str, key: str | None) -> dict:
    node = load_node(path, key)
    rows = node["test_results"]
    offline_tokens = node.get("offline_tokens", 0) or 0
    online_in, online_out, online_tokens, has_split = reconcile_in_out(
        rows, lambda r: r.get("tokens", 0),
        lambda r: r.get("tokens_in"), lambda r: r.get("tokens_out"),
    )
    return {
        "offline_tokens": offline_tokens,
        "online_tokens_in": online_in,
        "online_tokens_out": online_out,
        "online_tokens": online_tokens,
        "total_tokens": offline_tokens + online_tokens,
        "has_input_output_split": has_split,
        "n_problems": len(rows),
    }


def compute_swebench_experiment(path: str, key: str | None) -> dict:
    node = load_node(path, key)
    offline_tokens = node.get("offline_tokens", 0) or 0
    rows = node["test_results"] if "test_results" in node else node
    online_in, online_out, online_tokens, has_split = reconcile_in_out(
        rows, lambda r: r.get("tokens", 0),
        lambda r: r.get("trace", {}).get("tokens_in", r.get("trace", {}).get("prompt_tokens")),
        lambda r: r.get("trace", {}).get("tokens_out", r.get("trace", {}).get("completion_tokens")),
    )
    return {
        "offline_tokens": offline_tokens,
        "online_tokens_in": online_in,
        "online_tokens_out": online_out,
        "online_tokens": online_tokens,
        "total_tokens": offline_tokens + online_tokens,
        "has_input_output_split": has_split,
        "n_problems": len(rows),
    }


def compute_all() -> dict:
    manifest = json.loads(MANIFEST.read_text())
    results = {}
    for experiment in LCB_EXPERIMENTS:
        for method, mspec in manifest[experiment]["methods"].items():
            results[f"{experiment}::{method}"] = compute_lcb_experiment(mspec["path"], mspec.get("key"))
    for method, mspec in manifest["swebench_verified_mini_seed123"]["methods"].items():
        results[f"swebench_verified_mini_seed123::{method}"] = compute_swebench_experiment(mspec["path"], mspec.get("key"))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=LCB_EXPERIMENTS + ["swebench_verified_mini_seed123"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    results = compute_all()
    if args.all:
        print(json.dumps(results, indent=2))
    elif args.experiment:
        subset = {k: v for k, v in results.items() if k.startswith(f"{args.experiment}::")}
        print(json.dumps(subset, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
