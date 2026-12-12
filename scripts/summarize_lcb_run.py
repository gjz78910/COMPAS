"""Recompute Table 6 metrics and Appendix E.2 validation counts for new runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.generate_paper_table_stats import _bootstrap_mean_ci, _cost_observations, _node


def metrics(path, key="compas"):
    node = _node(str(Path(path).resolve()), key)
    scores = np.array([float(row["pass_at_1"]) for row in node["test_results"]])
    if not scores.size or not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Expected task pass rates between zero and one")
    if node.get("offline_tokens") is None and node.get("offline_cost_usd") is None:
        raise ValueError("Missing search cost or token count")
    online, search = _cost_observations(node)
    low, high = _bootstrap_mean_ci(scores)
    return dict(tasks=len(scores), pass_pct=100 * scores.mean(),
                ci95_low_pct=100 * low, ci95_high_pct=100 * high,
                cost_usd=float(online.sum() + search),
                runtime_hours=(node["offline_time_s"] + node["online_time_s"]) / 3600)


def validation(directories):
    # Appendix E.2 counts decisions only when both candidates faced held-out tasks.
    gains = rejected = 0
    seen = set()
    for directory in directories:
        files = sorted(Path(directory).rglob("phase2_joint_rounds_*.jsonl"))
        if not files:
            raise ValueError("No Stage 2 round traces found")
        for path in files:
            if path.resolve() in seen:
                raise ValueError("Overlapping search directories")
            seen.add(path.resolve())
            with path.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    if row.get("stage") != "decision_after_eval" or not row["gate_problem_results"]:
                        continue
                    if row["mini_new_solved"] > row["mini_parent_solved"]:
                        gains += 1
                        if not row["accepted"] and row["gate_new_solved"] <= row["gate_parent_solved"]:
                            rejected += 1
    return dict(searches=len(directories), minibatch_gains=gains,
                rejected_without_additional_solve=rejected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="LiveCodeBench results JSON")
    parser.add_argument("--key", default="compas", help="Dotted method key")
    parser.add_argument("--traces", nargs="+", type=Path, help="One directory per search")
    args = parser.parse_args()
    report = metrics(args.results, args.key)
    if args.traces:
        report["validation"] = validation(args.traces)
    print(json.dumps(report, indent=2))
