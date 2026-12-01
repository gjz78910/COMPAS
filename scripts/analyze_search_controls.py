"""Recompute the supplementary search controls from task, validation and token records."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from src.config import MODEL_REGISTRY

DATA = Path(__file__).resolve().parents[1] / "data"


def read_rows(name):
    with (DATA / "search_controls" / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def analyze():
    decisions = json.loads((DATA / "router_analysis/xgboost_v6_decisions.json").read_text())["decisions"]
    groups = {r["problem_id"]: (r["reference_difficulty"], r["task_type"]) for r in decisions}
    outcomes = defaultdict(dict)
    for row in read_rows("task_outcomes.csv"):
        run = row["variant"], int(row["repeat"])
        task = row["task"]
        passed, outputs = int(row["passed"]), int(row["outputs"])
        if task in outcomes[run] or outputs != 10 or not 0 <= passed <= outputs:
            raise ValueError(f"Invalid or duplicate task outcome for {run}, {task}")
        outcomes[run][task] = passed / outputs
    work = {(r["variant"], int(r["repeat"])): int(r["search_tokens"]) for r in read_rows("search_work.csv")}
    if set(work) != set(outcomes) or len(work) != 13:
        raise ValueError("Search work and task records must cover the same 13 executions")
    runs = []
    for (variant, repeat), scores in sorted(outcomes.items()):
        if scores.keys() != groups.keys() or len(scores) != 175:
            raise ValueError(f"Incomplete held-out task set for {variant}, repeat {repeat}")
        runs.append(dict(variant=variant, repeat=repeat, pass_pct=100 * mean(scores.values()),
                         search_tokens=work[variant, repeat]))
    fixed = {}
    for label in ("fixed_flash", "fixed_pro"):
        by_group = defaultdict(list)
        for task, score in outcomes[label, 1].items():
            by_group["/".join(groups[task])].append(score)
        fixed[label] = {g: mean(v) for g, v in sorted(by_group.items())}
    gates = read_rows("validation_rounds.csv")
    compared = [r for r in gates if r["minibatch_result"].startswith("score_gain") and r["holdout_result"] != "not_evaluated"]
    rejected = [r for r in compared if r["accepted"] == "0" and r["holdout_candidate"] == r["holdout_parent"]]
    if len({(r["variant"], r["repeat"]) for r in gates}) != 6 or (len(compared), len(rejected)) != (12, 9):
        raise ValueError("Validation decisions differ from the supplementary comparison")
    route = json.loads((DATA / "raw_results/lcb_primary_raw_budget_routellm.json").read_text())
    costs, tokens = [], Counter()
    for row in read_rows("router_search.csv"):
        model = row["model"]
        rates = MODEL_REGISTRY[model]
        inputs, outputs = int(row["input_tokens"]), int(row["output_tokens"])
        tokens[model] += inputs + outputs
        costs.append((inputs * rates.api_input_price_per_1m + outputs * rates.api_output_price_per_1m) / 1e6)
    if sum(tokens.values()) != route["offline_tokens"] or not math.isclose(sum(costs), route["offline_cost_usd"], abs_tol=1e-8):
        raise ValueError("Raw router search ledger differs from its reported budget or cost")
    return dict(runs=runs, fixed_model_group_pass_rates=fixed,
                minibatch_improvements=len(compared), rejected_without_additional_solve=len(rejected),
                router_search_tokens=dict(tokens), router_search_usd=sum(costs))


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
