"""Verify the appendix learned-router analysis without API calls."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.recompute_statistics import wilcoxon_signed


ROOT = Path(__file__).resolve().parents[1]
DECISIONS = ROOT / "data/router_analysis/xgboost_v6_decisions.json"
RELEASED_LABEL = ROOT / "data/raw_results/lcb_v6_seed42_compas.json"
XGBOOST = ROOT / "data/raw_results/lcb_sensitivity_seed42_router_xgboost.json"
KNN = ROOT / "data/raw_results/lcb_sensitivity_seed42_router_knn.json"


def _method_results(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text())["compas"]["test_results"]
    return {row["problem_id"]: row for row in payload}


def _a12(method: np.ndarray, reference: np.ndarray) -> float:
    """Vargha--Delaney A12: P(method > reference) + 0.5 P(tie)."""
    wins = sum(
        (method_value > reference_value)
        + 0.5 * (method_value == reference_value)
        for method_value in method
        for reference_value in reference
    )
    return wins / (len(method) * len(reference))


def _paired_test(
    method: np.ndarray, reference: np.ndarray
) -> dict[str, float | int | None]:
    differences = method - reference
    nonzero = differences[differences != 0]
    return {
        "delta": float(differences.mean()),
        "a12": _a12(method, reference),
        "nonzero_pairs": int(len(nonzero)),
        "wilcoxon_p": None
        if len(nonzero) == 0
        else wilcoxon_signed(nonzero, mode="conservative_tie_rounding"),
    }


def _add_holm_adjustment(tests: list[dict]) -> None:
    """Add Holm-adjusted p-values for one planned family of comparisons."""
    ordered = sorted(
        range(len(tests)),
        key=lambda index: 1.0
        if tests[index]["wilcoxon_p"] is None
        else tests[index]["wilcoxon_p"],
    )
    running_maximum = 0.0
    for rank, index in enumerate(ordered):
        raw_p = tests[index]["wilcoxon_p"]
        effective_p = 1.0 if raw_p is None else raw_p
        running_maximum = max(
            running_maximum,
            min(1.0, (len(tests) - rank) * effective_p),
        )
        tests[index]["holm_p"] = None if raw_p is None else running_maximum


def compute() -> dict:
    decisions = json.loads(DECISIONS.read_text())["decisions"]
    released_label = _method_results(RELEASED_LABEL)
    xgboost = _method_results(XGBOOST)
    knn = _method_results(KNN)
    ids = {r["problem_id"] for r in decisions}
    if (
        len(decisions) != 175
        or ids != set(released_label)
        or ids != set(xgboost)
        or ids != set(knn)
    ):
        raise ValueError("router decisions and all outcomes must cover the same 175 tasks")

    difficulties = ("Easy", "Medium", "Hard")
    task_types = ("functional", "stdin")
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in decisions:
        pid = row["problem_id"]
        if (row["n_passed"], row["n_total"]) != (xgboost[pid]["n_passed"], xgboost[pid]["n_total"]):
            raise ValueError(f"router record differs from raw XGBoost outcome: {pid}")
        groups[(row["reference_difficulty"], row["task_type"])].append(row)

    correct = sum(
        row["predicted_difficulty"] == row["reference_difficulty"]
        for row in decisions
    )
    ordered_ids = sorted(ids)
    pass_vectors = {
        "released_label": np.array(
            [released_label[pid]["pass_at_1"] for pid in ordered_ids], dtype=float
        ),
        "xgboost": np.array(
            [xgboost[pid]["pass_at_1"] for pid in ordered_ids], dtype=float
        ),
        "knn": np.array(
            [knn[pid]["pass_at_1"] for pid in ordered_ids], dtype=float
        ),
    }
    summary_groups = {}
    for difficulty in difficulties:
        for task_type in task_types:
            rows = groups[(difficulty, task_type)]
            group_correct = sum(
                row["predicted_difficulty"] == row["reference_difficulty"]
                for row in rows
            )
            summary_groups[f"{difficulty}/{task_type}"] = {
                "n_tasks": len(rows),
                "correct": group_correct,
                "accuracy": group_correct / len(rows),
                "pass_at_1": {
                    "released_label": sum(
                        released_label[row["problem_id"]]["pass_at_1"] for row in rows
                    ) / len(rows),
                    "xgboost": sum(
                        xgboost[row["problem_id"]]["pass_at_1"] for row in rows
                    ) / len(rows),
                    "knn": sum(
                        knn[row["problem_id"]]["pass_at_1"] for row in rows
                    ) / len(rows),
                },
                "paired_vs_released_label": {
                    "xgboost": _paired_test(
                        np.array(
                            [xgboost[row["problem_id"]]["pass_at_1"] for row in rows]
                        ),
                        np.array(
                            [released_label[row["problem_id"]]["pass_at_1"] for row in rows]
                        ),
                    ),
                    "knn": _paired_test(
                        np.array(
                            [knn[row["problem_id"]]["pass_at_1"] for row in rows]
                        ),
                        np.array(
                            [released_label[row["problem_id"]]["pass_at_1"] for row in rows]
                        ),
                    ),
                },
            }
    subgroup_tests = [
        summary_groups[group]["paired_vs_released_label"][method]
        for group in summary_groups
        for method in ("xgboost", "knn")
    ]
    _add_holm_adjustment(subgroup_tests)
    return {
        "n_tasks": len(decisions),
        "correct": correct,
        "accuracy": correct / len(decisions),
        "pass_at_1": {
            "released_label": sum(row["pass_at_1"] for row in released_label.values())
            / len(decisions),
            "xgboost": sum(row["pass_at_1"] for row in xgboost.values())
            / len(decisions),
            "knn": sum(row["pass_at_1"] for row in knn.values()) / len(decisions),
        },
        "paired_vs_released_label": {
            method: _paired_test(values, pass_vectors["released_label"])
            for method, values in pass_vectors.items()
            if method != "released_label"
        },
        "per_reference_group": summary_groups,
    }


def validate() -> dict:
    summary = compute()
    expected = {
        "n_tasks": 175,
        "correct": 118,
        "accuracy": 118 / 175,
        "pass_at_1": {
            "released_label": 0.528,
            "xgboost": 87 / 175,
            "knn": 79 / 175,
        },
        "paired_vs_released_label": {
            "xgboost": {
                "delta": -0.03085714285714286,
                "a12": 0.485665306122449,
                "wilcoxon_p": 0.47316575050354004,
            },
            "knn": {
                "delta": -0.07657142857142857,
                "a12": 0.46202448979591837,
                "wilcoxon_p": 0.01506437361240387,
            },
        },
        "per_reference_group": {
            "Easy/functional": (11 / 17, 1.0, 13 / 17, 6 / 17),
            "Easy/stdin": (22 / 26, 1.0, 1.0, 1.0),
            "Medium/functional": (22 / 26, 6.4 / 26, 1 / 26, 2 / 26),
            "Medium/stdin": (14 / 26, 18 / 26, 20 / 26, 21 / 26),
            "Hard/functional": (3 / 20, 1 / 20, 2 / 20, 2 / 20),
            "Hard/stdin": (46 / 60, 24 / 60, 25 / 60, 22 / 60),
        },
    }
    expected_groups = expected.pop("per_reference_group")
    expected_pass_at_1 = expected.pop("pass_at_1")
    expected_pairwise = expected.pop("paired_vs_released_label")
    expected_group_pairwise = {
        "Easy/functional": {
            "xgboost": (-23.5, 0.382, 1.0000),
            "knn": (-64.7, 0.176, 0.0117),
        },
        "Easy/stdin": {
            "xgboost": (0.0, 0.500, None),
            "knn": (0.0, 0.500, None),
        },
        "Medium/functional": {
            "xgboost": (-20.8, 0.351, 0.0859),
            "knn": (-16.9, 0.374, 0.5469),
        },
        "Medium/stdin": {
            "xgboost": (7.7, 0.538, 1.0000),
            "knn": (11.5, 0.558, 1.0000),
        },
        "Hard/functional": {
            "xgboost": (5.0, 0.525, 1.0000),
            "knn": (5.0, 0.525, 1.0000),
        },
        "Hard/stdin": {
            "xgboost": (1.7, 0.508, 1.0000),
            "knn": (-3.3, 0.483, 1.0000),
        },
    }
    for key, value in expected.items():
        if abs(summary[key] - value) > 1e-12:
            raise ValueError(f"unexpected router {key}: {summary[key]} != {value}")
    for method, value in expected_pass_at_1.items():
        observed = summary["pass_at_1"][method]
        if abs(observed - value) > 1e-12:
            raise ValueError(f"unexpected overall Pass@1 for {method}: {observed} != {value}")
    for method, metrics in expected_pairwise.items():
        for metric, value in metrics.items():
            observed = summary["paired_vs_released_label"][method][metric]
            if abs(observed - value) > 1e-12:
                raise ValueError(
                    f"unexpected {metric} for {method} vs released labels: "
                    f"{observed} != {value}"
                )
    for group, values in expected_groups.items():
        accuracy, released_pass, xgboost_pass, knn_pass = values
        observed = summary["per_reference_group"][group]["accuracy"]
        if abs(observed - accuracy) > 1e-12:
            raise ValueError(f"unexpected router accuracy for {group}: {observed} != {accuracy}")
        for method, value in {
            "released_label": released_pass,
            "xgboost": xgboost_pass,
            "knn": knn_pass,
        }.items():
            observed = summary["per_reference_group"][group]["pass_at_1"][method]
            if abs(observed - value) > 1e-12:
                raise ValueError(
                    f"unexpected Pass@1 for {group}/{method}: {observed} != {value}"
                )
        for method, (delta_pp, effect_size, holm_p) in expected_group_pairwise[group].items():
            test = summary["per_reference_group"][group][
                "paired_vs_released_label"
            ][method]
            observed = (
                round(100 * test["delta"], 1),
                round(test["a12"], 3),
                None if test["holm_p"] is None else round(test["holm_p"], 4),
            )
            expected_values = (delta_pp, effect_size, holm_p)
            if observed != expected_values:
                raise ValueError(
                    f"unexpected subgroup statistics for {group}/{method}: "
                    f"{observed} != {expected_values}"
                )
    return summary


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
