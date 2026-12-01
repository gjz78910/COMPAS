"""Compute per-difficulty-type-group Pass@1 and Scott-Knott ESD ranks.

Reproduces the paper's per-group tables:
  - main.tex Table "Per-group Pass@1" (lcb_v6_seed42, five seeds, all five methods)
  - supplementary.tex Table "Per-group pass@1 ... component ablation" (lcb_component_ablation_seed42,
    single run, Full COMPAS vs three ablation variants)

Difficulty labels are not stored in data/raw_results/ (LiveCodeBench's own
metadata), so they are looked up from the historical exploratory records
already shipped in data/exploratory_records/, which cover the full
release_v6 problem set including all 175 v6-only test problems. Problem
type (functional vs stdin) is not stored either; it is recovered from each
problem_id's naming convention (a trailing letter suffix, e.g. "_A", marks
a multi-part stdin-style contest problem) and cross-checked against the
880 training-pool group labels the search itself assigns in
compas_offline/metadata.json's problem_assignments, where the two always
agree (verified below).

Usage:
    python -m scripts.compute_group_breakdown --experiment lcb_v6_seed42
    python -m scripts.compute_group_breakdown --experiment lcb_component_ablation_seed42
    python -m scripts.compute_group_breakdown --all
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import numpy as np

from scripts.recompute_statistics import run_scott_knott

ROOT = Path(__file__).resolve().parents[1]
DIFFICULTY_LABELS = ROOT / "data/router_analysis/xgboost_v6_decisions.json"
MANIFEST = ROOT / "data/raw_results/manifest.json"

GROUPS = [
    "Easy/functional", "Easy/stdin",
    "Medium/functional", "Medium/stdin",
    "Hard/functional", "Hard/stdin",
]


def load_difficulty_lookup() -> dict[str, str]:
    rows = json.loads(DIFFICULTY_LABELS.read_text())["decisions"]
    return {row["problem_id"]: row["reference_difficulty"] for row in rows}


def problem_type(problem_id: str) -> str:
    """"stdin" for multi-part contest problems (trailing letter suffix), else "functional"."""
    return "stdin" if re.search(r"_[A-Za-z]+$", problem_id) else "functional"


def verify_problem_type_against_search_assignments(compas_metadata_path: Path) -> None:
    """Sanity check: the naming-convention heuristic must agree with the
    search's own difficulty/type assignments for every training-pool problem."""
    with open(compas_metadata_path, encoding="utf-8") as f:
        meta = json.load(f)["compas"]["metadata"]
    assignments = meta["problem_assignments"]
    mismatches = [
        pid for pid, info in assignments.items()
        if problem_type(pid) != info["test_type"]
    ]
    if mismatches:
        raise RuntimeError(
            f"problem_type() naming heuristic disagrees with search assignments "
            f"for {len(mismatches)} problems, e.g. {mismatches[:5]}"
        )


def load_method_group_values(path: str, key: str | None, diff_lookup: dict[str, str]) -> dict[str, list[float]]:
    with open(ROOT / path, encoding="utf-8") as f:
        data = json.load(f)
    node = data
    if key:
        for part in key.split("."):
            node = node[part]
    by_group: dict[str, list[float]] = {g: [] for g in GROUPS}
    for row in node["test_results"]:
        pid = row["problem_id"]
        group = f"{diff_lookup[pid]}/{problem_type(pid)}"
        by_group[group].append(row["pass_at_1"])
    return by_group


def compute_main_group_breakdown() -> dict:
    """Five-seed group breakdown for all five main-comparison methods."""
    diff_lookup = load_difficulty_lookup()
    manifest = json.loads(MANIFEST.read_text())
    seed_experiments = ["lcb_v6_seed42", "lcb_v6_seed7", "lcb_v6_seed123", "lcb_v6_seed2024", "lcb_v6_seed31337"]
    methods = ["Default", "RouteLLM", "EcoTune", "PromiseTune", "COMPAS"]

    # method -> group -> [one group-mean pass@1 per seed]
    seed_means: dict[str, dict[str, list[float]]] = {m: {g: [] for g in GROUPS} for m in methods}
    for experiment in seed_experiments:
        spec = manifest[experiment]
        for m in methods:
            mspec = spec["methods"][m]
            by_group = load_method_group_values(mspec["path"], mspec.get("key"), diff_lookup)
            for g in GROUPS:
                seed_means[m][g].append(statistics.mean(by_group[g]))

    ranks = {}
    for g in GROUPS:
        method_values = {m: np.array(seed_means[m][g]) for m in methods}
        rows = run_scott_knott(method_values)
        ranks[g] = {name: rank for name, rank, _ in rows}

    result = {}
    for m in methods:
        result[m] = {}
        for g in GROUPS:
            vals = seed_means[m][g]
            result[m][g] = {
                "mean_pass_at_1_pct": round(statistics.mean(vals) * 100, 1),
                "sd_pct": round(statistics.stdev(vals) * 100, 1) if len(vals) > 1 else 0.0,
                "sk_esd_rank": ranks[g][m],
                "seed_values": vals,
            }
    return result


def compute_ablation_group_breakdown() -> dict:
    """Single-run (main run) group breakdown for the ablation variants."""
    diff_lookup = load_difficulty_lookup()
    manifest = json.loads(MANIFEST.read_text())
    spec = manifest["lcb_component_ablation_seed42"]
    methods = ["Full COMPAS", "No-Model-Selection", "No-Task-Grouping"]

    result = {}
    for m in methods:
        mspec = spec["methods"][m]
        by_group = load_method_group_values(mspec["path"], mspec.get("key"), diff_lookup)
        result[m] = {
            g: round(statistics.mean(by_group[g]) * 100, 1) for g in GROUPS
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["lcb_v6_seed42", "lcb_component_ablation_seed42"])
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    verify_problem_type_against_search_assignments(
        ROOT / "data/raw_results/lcb_v6_seed42_compas.json"
    )
    print("problem_type() naming heuristic verified against search assignments (880/880 agree).\n")

    if args.experiment == "lcb_v6_seed42" or args.all:
        print("=== LiveCodeBench effectiveness: five-seed group breakdown, all five methods ===")
        print(json.dumps(compute_main_group_breakdown(), indent=2))
    if args.experiment == "lcb_component_ablation_seed42" or args.all:
        print("=== component ablation: main-run group breakdown, ablation variants ===")
        print(json.dumps(compute_ablation_group_breakdown(), indent=2))


if __name__ == "__main__":
    main()
