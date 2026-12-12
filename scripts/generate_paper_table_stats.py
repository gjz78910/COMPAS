"""Generate every value and statistical rank used by the paper tables."""
from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

import numpy as np

from scripts.analyze_search_controls import read_rows
from scripts.recompute_statistics import run_scott_knott
from src.config import MODEL_REGISTRY


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/raw_results/manifest.json"
DEFAULT_OUTPUT = ROOT / "data/paper_table_stats.json"
DEFAULT_RANK_OUTPUT = ROOT / "data/statistical_ranks.csv"
SEED_EXPERIMENTS = ["lcb_v6_seed42", "lcb_v6_seed7", "lcb_v6_seed123", "lcb_v6_seed2024", "lcb_v6_seed31337"]

# Measured on the evaluation caches and documented in the artifact
# result map. These fractions convert the stored combined token count into
# input and output tokens before applying the registered model prices.
INPUT_TOKEN_FRACTION = {
    "deepseek-v4-pro": 0.154,
    "deepseek-v4-flash": 0.097,
    "devstral-large": 0.736,
    "devstral-small": 0.597,
    "qwen3.5-plus": 0.269,
    "qwen3.5-flash": 0.106,
}


def _node(path: str, key: str | None) -> dict:
    data = json.loads((ROOT / path).read_text())
    node = data
    for part in (key or "").split("."):
        if part:
            node = node[part]
    # Older result files retain only normalized token units.  Keep the model
    # that defines those units with the selected result node, while newer
    # files can use their recorded input/output token counts directly.
    node = dict(node)
    node["_cost_base_model_id"] = (
        node.get("metadata", {}).get("base_model_id")
        or data.get("_meta", {}).get("small_model_id")
    )
    return node


def _model_id(row: dict) -> str:
    config_id = row.get("effective_config_id") or row.get("config_id")
    if not config_id:
        raise ValueError(f"row lacks a model-bearing config id: {row.get('problem_id')}")
    return config_id.split("__", 1)[0]


def _blended_rate(model_id: str) -> float:
    info = MODEL_REGISTRY[model_id]
    fraction = INPUT_TOKEN_FRACTION[model_id]
    return (
        fraction * float(info.api_input_price_per_1m)
        + (1.0 - fraction) * float(info.api_output_price_per_1m)
    ) / 1_000_000.0


def _cost_observations(
    node: dict, rate_override_model: str | None = None
) -> tuple[np.ndarray, float]:
    rows = node["test_results"]
    base_model_id = rate_override_model or node.get("_cost_base_model_id")
    if not base_model_id:
        raise ValueError("result lacks the base model required for cost accounting")

    online_costs = []
    for row in rows:
        # Newer records retain raw API input/output counts.  A deterministic
        # temperature-0 evaluation made one request but represents n_total
        # reported outputs, so charge it n_total times.  Non-deterministic
        # rows already made their recorded number of calls and need no repeat.
        if "tokens_in" in row and "tokens_out" in row:
            model_id = rate_override_model or _model_id(row)
            info = MODEL_REGISTRY[model_id]
            n_total = max(1, int(row.get("n_total", 1)))
            calls = max(1, int(row.get("calls", n_total)))
            repeat = n_total if calls < n_total else 1
            online_costs.append(
                repeat * (
                    float(row["tokens_in"]) * float(info.api_input_price_per_1m)
                    + float(row["tokens_out"]) * float(info.api_output_price_per_1m)
                ) / 1_000_000.0
            )
        else:
            # Legacy records contain standardized units, already including
            # the deterministic-repeat adjustment.  Price them once in the
            # base model's units.
            online_costs.append(float(row["tokens"]) * _blended_rate(base_model_id))

    online_costs = np.asarray(online_costs)
    if node.get("offline_cost_usd") is not None:
        offline_cost = float(node["offline_cost_usd"])
    else:
        offline_cost = float(node.get("offline_tokens") or 0.0) * _blended_rate(base_model_id)
    return online_costs, offline_cost


def _bootstrap_total_ci(values: np.ndarray, fixed: float = 0.0, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    totals = np.asarray([
        rng.choice(values, n, replace=True).sum() + fixed for _ in range(10_000)
    ])
    return [float(x) for x in np.percentile(totals, [2.5, 97.5])]


def _bootstrap_mean_ci(values: np.ndarray, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.asarray([rng.choice(values, n, replace=True).mean() for _ in range(10_000)])
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def _pass_ranks(nodes: dict[str, dict], ranking: dict | None) -> dict[str, int | None]:
    """Do not infer method ranks from one run's repeated task outcomes.

    Task outcomes are paired observations for confidence intervals and paired
    tests, not independent reruns of an algorithm. Scott--Knott ESD is used
    only by ``_five_seed`` below, where each observation is an independent
    complete run.
    """
    del ranking
    return {name: None for name in nodes}


def _metric_ranks(
    values: dict[str, np.ndarray], ranking: dict | None, lower_is_better: bool = False
) -> dict[str, int | None]:
    if not ranking:
        return {name: None for name in values}
    ranked_values = {
        name: -observations if lower_is_better else observations
        for name, observations in values.items()
    }
    rows = run_scott_knott(ranked_values)
    return {name: rank for name, rank, _ in rows}


def _single_seed(
    manifest: dict,
    experiment: str,
    rate_override_model: str | None = None,
    include_methods: set[str] | None = None,
) -> dict:
    nodes = {name: _node(spec["path"], spec.get("key"))
             for name, spec in manifest[experiment]["methods"].items()
             if include_methods is None or name in include_methods}
    pass_values = {
        name: np.asarray([float(row["pass_at_1"]) for row in node["test_results"]])
        for name, node in nodes.items()
    }
    cost_parts = {
        name: _cost_observations(node, rate_override_model) for name, node in nodes.items()
    }
    pass_ranks = _pass_ranks(nodes, manifest[experiment].get("ranking"))
    cost_ranks = {name: None for name in nodes}
    result = {}
    for name, node in nodes.items():
        online_costs, offline_cost = cost_parts[name]
        result[name] = {
            "pass_at_1": {
                "value": float(pass_values[name].mean()),
                "ci95": _bootstrap_mean_ci(pass_values[name]),
                "rank": pass_ranks[name],
                "n_problems": len(pass_values[name]),
                "samples_per_problem": int(node["test_results"][0].get("n_total", 1)),
            },
            "cost_usd": {
                "value": float(online_costs.sum() + offline_cost),
                "ci95": _bootstrap_total_ci(online_costs, fixed=offline_cost),
                "rank": cost_ranks[name],
            },
            "runtime_hours": {
                "value": float((node.get("offline_time_s", 0.0) + node.get("online_time_s", 0.0)) / 3600.0),
                "ci95": None,
                "rank": None,
            },
        }
    return result


def _swebench(manifest: dict) -> dict:
    nodes = {
        name: _node(spec["path"], spec.get("key"))
        for name, spec in manifest["swebench_verified_mini_seed123"]["methods"].items()
    }
    methods = {name: node["test_results"] for name, node in nodes.items()}
    difficulty_by_id = {}
    for row in methods["COMPAS"]:
        group_id = row.get("selected_group_id") or ""
        if not group_id.startswith("difficulty_"):
            raise ValueError(f"missing SWE-bench difficulty group for {row['problem_id']}")
        difficulty_by_id[row["problem_id"]] = group_id.split("__", 1)[0].split("_", 1)[1]
    expected_ids = set(difficulty_by_id)
    by_difficulty = {}
    for name, rows in methods.items():
        if {row["problem_id"] for row in rows} != expected_ids:
            raise ValueError(f"{name}: SWE-bench problem ids do not match COMPAS")
        by_difficulty[name] = {}
        for difficulty in ("Easy", "Medium", "Hard"):
            values = [
                float(row["pass_at_1"])
                for row in rows
                if difficulty_by_id[row["problem_id"]] == difficulty
            ]
            by_difficulty[name][difficulty] = {
                "resolved": int(sum(values)),
                "tasks": len(values),
                "resolve_rate": float(np.mean(values)),
            }
    for difficulty in ("Easy", "Medium", "Hard"):
        values = [row[difficulty]["resolve_rate"] for row in by_difficulty.values()]
        low, high = min(values), max(values)
        for row in by_difficulty.values():
            value = row[difficulty]["resolve_rate"]
            relative = (value - low) / (high - low) if high > low else 1.0
            row[difficulty]["shade_percent"] = round(5.0 + 20.0 * relative, 1)
    overall = {}
    for name, node in nodes.items():
        rows = methods[name]
        total_time = float(node.get("time_s") or sum(
            float(row.get("time_generation_s") or 0.0) for row in rows
        )) / 3600.0
        total_cost = float(node.get("cost_usd") or sum(
            float(row.get("cost_usd") or (row.get("trace") or {}).get("cost_usd") or 0.0)
            for row in rows
        ))
        overall[name] = {
            "pass_at_1": {"value": float(np.mean([float(row["pass_at_1"]) for row in rows])), "rank": None},
            "cost_usd": {"value": total_cost, "rank": None},
            "runtime_hours": {"value": total_time, "rank": None},
        }
    return {"overall": _add_normalized_shades(overall), "by_difficulty": by_difficulty}


def _reported_no_model_probe() -> dict:
    """Read the published Table 6 aggregates for the joint three-way search."""
    row, = (r for r in read_rows("reported_controls.csv") if r["control"] == "joint_no_probe_1m")
    low, score, high = (float(Decimal(row[k]) / 100) for k in ("ci95_low_pct", "pass_pct", "ci95_high_pct"))
    cost, hours = float(row["cost_usd"]), float(row["runtime_hours"])
    if not (0 <= low <= score <= high <= 1 and 0 < cost < np.inf and 0 < hours < np.inf):
        raise ValueError("Invalid No-Model-Probe summary")
    return {
        "source": "reported_controls.csv#joint_no_probe_1m",
        "pass_at_1": {"value": score, "ci95": [low, high], "rank": None},
        "cost_usd": {"value": cost, "ci95": None, "rank": None},
        "runtime_hours": {"value": hours, "ci95": None, "rank": None},
    }


def _add_normalized_shades(table: dict) -> dict:
    """Add 5--25% color intensity from each column's actual value range."""
    for metric in ("pass_at_1", "cost_usd", "runtime_hours"):
        values = [row[metric]["value"] for row in table.values()]
        low, high = min(values), max(values)
        for row in table.values():
            value = row[metric]["value"]
            relative = (value - low) / (high - low) if high > low else 1.0
            goodness = relative if metric == "pass_at_1" else 1.0 - relative
            row[metric]["shade_percent"] = round(5.0 + 20.0 * goodness, 1)
    return table


def _five_seed(manifest: dict) -> dict:
    by_metric: dict[str, dict[str, list[float]]] = {
        "pass_at_1": {}, "cost_usd": {}, "runtime_hours": {}
    }
    for experiment in SEED_EXPERIMENTS:
        single = _single_seed(manifest, experiment)
        for method, metrics in single.items():
            for metric in by_metric:
                by_metric[metric].setdefault(method, []).append(metrics[metric]["value"])
    rank_rows = run_scott_knott({
        name: np.asarray(values)
        for name, values in by_metric["pass_at_1"].items()
    })
    pass_ranks = {name: rank for name, rank, _ in rank_rows}
    cost_ranks = _metric_ranks(
        {name: -np.asarray(values) for name, values in by_metric["cost_usd"].items()},
        {"unit": "independent_seed"},
    )
    time_ranks = _metric_ranks(
        {name: -np.asarray(values) for name, values in by_metric["runtime_hours"].items()},
        {"unit": "independent_seed"},
    )
    result = {}
    for method in by_metric["pass_at_1"]:
        result[method] = {}
        for metric, methods in by_metric.items():
            values = np.asarray(methods[method])
            value = float(values.mean()) if metric == "pass_at_1" else float(values.sum())
            result[method][metric] = {
                "value": value,
                "mean_per_seed": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "rank": (
                    pass_ranks[method] if metric == "pass_at_1"
                    else cost_ranks[method] if metric == "cost_usd"
                    else time_ranks[method]
                ),
                "seed_values": [float(x) for x in values],
                "n_seeds": len(values),
            }
    return result


def build_paper_table_stats(manifest: dict) -> dict:
    """Return every derived value used by the paper's result tables."""
    return {
        "methodology": {
            "single_seed_pass_ci": "problem bootstrap, 10000 resamples",
            "single_seed_cost_ci": "problem bootstrap of online cost plus fixed offline cost, 10000 resamples",
            "single_seed_runtime_ci": "not reported because an interval requires repeated runtime observations",
            "five_seed_pass_uncertainty": "sample SD over five independent seed aggregates",
            "five_seed_resources": "total API cost and wall-clock time summed over five independent seed runs",
            "rank": "Parametric Scott-Knott ESD using R package ScottKnottESD 2.0.3 over five independently seeded v6-only runs; package groups are ordered by observed group mean so rank 1 is best; lower cost and time are negated before ranking",
            "input_token_fraction": INPUT_TOKEN_FRACTION,
        },
        "main_seed": {
            "v6_only_seed42": _add_normalized_shades(_single_seed(manifest, "lcb_primary_raw_budget")),
            "random30_seed42": _add_normalized_shades(_single_seed(manifest, "lcb_random_split_seed42")),
        },
        "five_seed_v6_only": _add_normalized_shades(_five_seed(manifest)),
        "cross_model_seed42": {
            "devstral": _add_normalized_shades(_single_seed(manifest, "lcb_devstral_seed42", "devstral-large")),
            "qwen3.5": _add_normalized_shades(_single_seed(
                manifest,
                "lcb_qwen_seed42",
                include_methods={"Default-plus", "COMPAS", "EcoTune", "PromiseTune", "RouteLLM"},
            )),
        },
        "swebench": _swebench(manifest),
        "ablation_seed42": _add_normalized_shades(_single_seed(
            manifest,
            "lcb_component_ablation_seed42",
            include_methods={
                "Full COMPAS", "No-Model-Selection", "No-Decoding-Search",
                "No-Prompt-Search", "No-History-Pack", "No-History-Compacting",
                "No-Task-Grouping",
            },
        ) | {"No-Model-Probe": _reported_no_model_probe()}),
        "sensitivity_seed42": _add_normalized_shades(_single_seed(manifest, "lcb_sensitivity_seed42")),
    }


def statistical_rank_rows(stats: dict) -> list[dict[str, str | int]]:
    """Flatten the only independent-run comparison into a rank table."""
    tables = [("LCB v6-only (five seeds)", stats["five_seed_v6_only"])]
    rows = []
    for comparison, methods in tables:
        for method, metrics in methods.items():
            rows.append({
                "comparison": comparison,
                "method": method,
                "pass_rank": metrics["pass_at_1"]["rank"] or "NA",
                "cost_rank": metrics["cost_usd"]["rank"] or "NA",
                "time_rank": metrics["runtime_hours"]["rank"] or "NA",
            })
    return rows


def write_statistical_ranks(path: Path, stats: dict) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["comparison", "method", "pass_rank", "cost_rank", "time_rank"],
        )
        writer.writeheader()
        writer.writerows(statistical_rank_rows(stats))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ranks-out", type=Path, default=DEFAULT_RANK_OUTPUT)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    output = build_paper_table_stats(manifest)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    write_statistical_ranks(args.ranks_out, output)
    print(args.out)
    print(args.ranks_out)


if __name__ == "__main__":
    main()
