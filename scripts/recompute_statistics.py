"""Recompute the paper's reported-comparison statistics from the raw result files in data/raw_results/.

This script does not know any result file paths itself. It reads a small
JSON manifest (see --manifest, default data/raw_results/manifest.json) that
maps each experiment table to its methods and the raw result file each method's
numbers come from. This keeps the statistics code identical to what
produced the paper's tables while making it trivial to audit exactly which
raw file backs which reported number.

Usage:
    python -m scripts.recompute_statistics --manifest data/raw_results/manifest.json --experiment lcb_v6_seed42
    python -m scripts.recompute_statistics --manifest data/raw_results/manifest.json --all

Manifest shape (one entry per experiment table):
{
  "lcb_v6_seed42": {
    "baseline": "Default",
    "metric": "pass_at_1",
    "methods": {
      "Default":  {"path": "data/raw_results/lcb_v6_seed42_default.json", "key": null},
      "COMPAS":   {"path": "data/raw_results/lcb_v6_seed42_compas.json",  "key": "compas"},
      "EcoTune":  {"path": "data/raw_results/lcb_v6_seed42_compas.json",  "key": "ecotune"},
      ...
    }
  },
  "swebench_verified_mini_seed123": { ... }
}

Each method's raw file is one of:
  - a flat single-method file: {"test_results": [{"problem_id": ..., "pass_at_1": ..., "tokens": ...}, ...]}
    (key: null)
  - a flat multi-method file: {"<key>": {"test_results": [...]}, "<other_key>": {...}, ...}
    (key: "<key>", e.g. the shared lcb_results.json produced by run_lcb_experiments.py)
  - a nested multi-method file: {"methods": {"<key>": {"test_results": [...]}, ...}}
    (key: "methods.<key>", dotted path — e.g. the SWE-bench lcb_results.json
    produced by run_agent_compas.py)

Statistics computed per experiment table:
  1. Pairwise vs the experiment's baseline method: Vargha-Delaney A12 effect size,
     bootstrap 95% CI on the mean pass@1 difference, and paired Wilcoxon
     signed-rank test on pass@1.

Scott-Knott ESD is computed only in ``generate_paper_table_stats.py`` from
the five independent seed aggregates. This script never treats generations
or tasks from one completed run as independent algorithm runs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy import stats


# ── generic raw-result loading ──────────────────────────────────────────────

def load_method_results(path: str, key: str | None) -> dict[str, dict]:
    """Load one method's per-problem results, keyed by problem_id.

    `key` may be a dotted path (e.g. "methods.DefaultReplay") for files that
    nest per-method results under an intermediate object -- the SWE-bench
    SWE-bench Verified-mini files use `{"methods": {"DefaultReplay": {"test_results": [...]}}}`
    rather than the LiveCodeBench tables' flat `{"<key>": {"test_results": [...]}}`.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    node = data
    if key:
        for part in key.split("."):
            node = node[part]
    test_results = node["test_results"]
    problem_ids = [row["problem_id"] for row in test_results]
    if len(problem_ids) != len(set(problem_ids)):
        raise ValueError(f"{path}:{key or '<root>'}: duplicate problem_id")
    return {row["problem_id"]: row for row in test_results}


def load_manifest_experiment(manifest: dict, experiment: str) -> tuple[str, str, dict[str, dict]]:
    """Return (baseline_name, metric, {method_name: {problem_id: row}})."""
    spec = manifest[experiment]
    methods = {
        name: load_method_results(m["path"], m.get("key"))
        for name, m in spec["methods"].items()
    }
    return spec["baseline"], spec.get("metric", "pass_at_1"), methods


# ── statistics ──────────────────────────────────────────────────────────────

def a12(x: np.ndarray, y: np.ndarray) -> float:
    """Vargha-Delaney A12 effect size: P(X > Y) + 0.5*P(X == Y)."""
    m, n = len(x), len(y)
    wins = sum((xi > yi) + 0.5 * (xi == yi) for xi in x for yi in y)
    return wins / (m * n)


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42):
    """Bootstrap 95% CI for mean(a) - mean(b) and P(a > b)."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap requires equal-length vectors")
    rng = np.random.default_rng(seed)
    paired_differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diffs = np.array([
        rng.choice(paired_differences, len(paired_differences), replace=True).mean()
        for _ in range(n_boot)
    ])
    return np.percentile(diffs, [2.5, 97.5]), float((diffs > 0).mean())


def wilcoxon_signed(
    diff: np.ndarray,
    alt: str = "two-sided",
    mode: str = "legacy_exact",
) -> float | None:
    """Exact paired Wilcoxon p-value after dropping zero differences.

    ``method="exact"`` is explicit because SciPy's ``auto`` threshold changed
    across releases and otherwise produces different reported p-values.
    """
    nz = diff[diff != 0]
    if len(nz) < 1:
        return None
    if mode == "conservative_tie_rounding":
        if alt != "two-sided":
            raise ValueError("conservative tie rounding is defined only for two-sided tests")
        ranks = stats.rankdata(np.abs(nz), method="average")
        positive_rank_sum = float(ranks[nz > 0].sum())
        probabilities = np.array([1.0])
        for rank in range(1, len(nz) + 1):
            probabilities = (
                np.pad(probabilities, (0, rank))
                + np.pad(probabilities, (rank, 0))
            ) / 2
        lower = probabilities[: int(np.ceil(positive_rank_sum)) + 1].sum()
        upper = probabilities[int(np.floor(positive_rank_sum)) :].sum()
        return float(min(1.0, 2 * min(lower, upper)))
    if mode == "asymptotic":
        return float(
            stats.wilcoxon(
                nz,
                alternative=alt,
                method="approx",
                correction=False,
            ).pvalue
        )
    if mode != "legacy_exact":
        raise ValueError(f"unknown Wilcoxon mode: {mode}")
    return stats.wilcoxon(nz, alternative=alt, method="exact").pvalue


def run_scott_knott(
    method_values: dict[str, np.ndarray],
) -> list[tuple[str, int, float]]:
    """Rank methods with ``ScottKnottESD::sk_esd`` from R package version 2.0.3.

    Returns ``(method, rank, mean)`` with rank 1 assigned to the highest group.
    The package's group labels are normalized by group mean because the numeric
    label direction is not part of the statistical result. Exact duplicate
    vectors are submitted once and mapped back to one shared group because the
    R package otherwise fails on duplicate columns. Methods in the same
    Scott-Knott ESD group retain the same normalized rank.
    """
    if len(method_values) < 2:
        raise ValueError("Scott-Knott ranking requires at least two methods")
    lengths = {len(values) for values in method_values.values()}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("all methods must have the same non-zero replicate count")
    if any(not np.all(np.isfinite(values)) for values in method_values.values()):
        raise ValueError("Scott-Knott ranking values must all be finite")

    try:
        import rpy2.robjects as ro
        from rpy2.robjects import FloatVector
        from rpy2.robjects.packages import importr
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Scott-Knott ESD requires R, the R package ScottKnottESD, and rpy2; "
            "follow the README statistical-reproduction setup"
        ) from exc

    try:
        sk_package = importr("ScottKnottESD")
    except Exception as exc:
        raise RuntimeError(
            "R package ScottKnottESD is unavailable; follow the README "
            "statistical-reproduction setup"
        ) from exc

    package_version = str(ro.r["as.character"](ro.r["packageVersion"]("ScottKnottESD"))[0])
    if package_version != "2.0.3":
        raise RuntimeError(
            f"The published ranks require ScottKnottESD 2.0.3 (found {package_version})."
        )

    unique_values: dict[str, np.ndarray] = {}
    representative: dict[str, str] = {}
    for name, values in method_values.items():
        matching = next(
            (other for other, seen in unique_values.items() if np.array_equal(values, seen)),
            None,
        )
        representative[name] = matching or name
        if matching is None:
            unique_values[name] = values

    if len(unique_values) == 1:
        return sorted(
            [(name, 1, float(np.mean(values))) for name, values in method_values.items()],
            key=lambda row: -row[2],
        )

    safe_names = {f"M{index}": name for index, name in enumerate(unique_values)}
    r_frame = ro.DataFrame({
        safe_name: FloatVector(np.asarray(unique_values[name], dtype=float))
        for safe_name, name in safe_names.items()
    })
    result = sk_package.sk_esd(r_frame)
    group_vector = result.rx2("groups")
    raw_groups = [int(value) for value in group_vector]
    returned_names = [str(value) for value in group_vector.names]
    if set(returned_names) != set(safe_names) or len(raw_groups) != len(safe_names):
        raise RuntimeError("ScottKnottESD returned an unexpected method mapping")
    raw_group_by_representative = {
        safe_names[safe_name]: group
        for safe_name, group in zip(returned_names, raw_groups)
    }
    raw_group_by_method = {
        name: raw_group_by_representative[representative[name]]
        for name in method_values
    }
    means = {
        name: float(np.asarray(values, dtype=float).mean())
        for name, values in method_values.items()
    }
    group_means = {
        group: float(np.mean([
            means[name] for name, assigned_group in raw_group_by_method.items()
            if assigned_group == group
        ]))
        for group in set(raw_group_by_method.values())
    }
    normalized_group = {
        group: rank
        for rank, (group, _) in enumerate(
            sorted(group_means.items(), key=lambda item: item[1], reverse=True),
            start=1,
        )
    }
    rank_by_method = {
        name: normalized_group[group]
        for name, group in raw_group_by_method.items()
    }
    rows = [
        (name, rank_by_method[name], means[name]) for name in method_values
    ]
    return sorted(rows, key=lambda row: (row[1], -row[2]))


def print_sk_table(title: str, rows: list[tuple[str, int, float]], metric: str) -> None:
    print(f"\n{'=' * 62}\n  {title}\n{'=' * 62}")
    print(f"  {'Method':<30} {'Rank':>5}  {'Mean ' + metric:>16}")
    print(f"  {'-' * 55}")
    for name, rank, mean in rows:
        print(f"  {name:<30} {rank:>5}  {mean:>16.5f}")
    print("\n  Rank 1 = best group. Same rank = not statistically distinct")
    print('  (R package ScottKnottESD 2.0.3, parametric ESD).')


def pairwise_report(
    ids: list[str],
    a_name: str,
    a: dict,
    b_name: str,
    b: dict,
    metric: str,
    wilcoxon_mode: str = "legacy_exact",
) -> dict:
    va = np.array([a[i][metric] for i in ids])
    vb = np.array([b[i][metric] for i in ids])
    A = a12(va, vb)
    ci, prob = bootstrap_ci(va, vb)
    wp = wilcoxon_signed(va - vb, mode=wilcoxon_mode)
    sig = "significant" if wp is not None and wp < 0.05 else "not significant"
    print(f"\n  {a_name} vs {b_name}  [{metric}]")
    print(f"    mean {va.mean():.4f} vs {vb.mean():.4f}  diff={va.mean() - vb.mean():+.4f}")
    p_text = f"{wp:.4f}" if wp is not None else "n/a (identical outcomes)"
    print(f"    A12={A:.3f}  CI=[{ci[0]:+.4f},{ci[1]:+.4f}]  P({a_name}>{b_name})={prob:.2f}  "
          f"Wilcoxon-p={p_text}  ({sig})")
    return dict(
        method=a_name, baseline=b_name, metric=metric,
        mean_method=round(float(va.mean()), 4), mean_baseline=round(float(vb.mean()), 4),
        diff=round(float(va.mean() - vb.mean()), 4),
        a12=round(A, 3), ci_lo=round(float(ci[0]), 4), ci_hi=round(float(ci[1]), 4),
        prob_method_greater=round(prob, 2),
        wilcoxon_p=round(wp, 4) if wp is not None else None,
        significant=bool(wp is not None and wp < 0.05),
    )


# ── driver ───────────────────────────────────────────────────────────────────

def validate_experiment_inputs(manifest: dict, experiment: str, methods: dict[str, dict]) -> None:
    """Fail before statistics if an experiment mixes incompatible raw results."""
    spec = manifest[experiment]
    baseline = spec["baseline"]
    if baseline not in methods:
        raise ValueError(f"{experiment}: baseline {baseline!r} is not a method")
    id_sets = {name: set(rows) for name, rows in methods.items()}
    reference_name = next(iter(id_sets))
    reference_ids = id_sets[reference_name]
    for name, problem_ids in id_sets.items():
        if problem_ids != reference_ids:
            missing = len(reference_ids - problem_ids)
            extra = len(problem_ids - reference_ids)
            raise ValueError(
                f"{experiment}: {name} problem IDs differ from {reference_name} "
                f"(missing={missing}, extra={extra})"
            )
    expected = spec.get("expected_problem_count")
    if expected is not None and len(reference_ids) != int(expected):
        raise ValueError(
            f"{experiment}: expected {expected} problems, found {len(reference_ids)}"
        )
    metric = spec.get("metric", "pass_at_1")
    for name, rows in methods.items():
        for problem_id, row in rows.items():
            if metric not in row:
                raise ValueError(f"{experiment}:{name}:{problem_id}: missing {metric}")
            value = float(row[metric])
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{experiment}:{name}:{problem_id}: invalid {metric}={value}")
            if "n_passed" in row or "n_total" in row:
                n_total = int(row.get("n_total", 0))
                n_passed = int(row.get("n_passed", -1))
                if n_total < 1 or not 0 <= n_passed <= n_total:
                    raise ValueError(
                        f"{experiment}:{name}:{problem_id}: invalid sample counts "
                        f"{n_passed}/{n_total}"
                    )
                if metric == "pass_at_1" and not np.isclose(value, n_passed / n_total):
                    raise ValueError(
                        f"{experiment}:{name}:{problem_id}: pass_at_1 disagrees with sample counts"
                    )


def recompute_experiment(manifest: dict, experiment: str, skip_ranking: bool = False) -> list[dict]:
    baseline, metric, methods = load_manifest_experiment(manifest, experiment)
    validate_experiment_inputs(manifest, experiment, methods)
    ids = sorted(next(iter(methods.values())))

    del skip_ranking

    print(f"\n{'=' * 62}\n  {experiment.upper()} — pairwise vs {baseline}\n{'=' * 62}")
    reports = []
    for name, results in methods.items():
        if name == baseline:
            continue
        wilcoxon_mode = manifest[experiment]["methods"][name].get(
            "wilcoxon_mode", "legacy_exact"
        )
        reports.append(
            pairwise_report(
                ids,
                name,
                results,
                baseline,
                methods[baseline],
                metric,
                wilcoxon_mode,
            )
        )
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="data/raw_results/manifest.json",
                         help="Path to the experiment->method->raw-file manifest JSON")
    parser.add_argument("--experiment", default=None, help="Single experiment key to recompute (e.g. lcb_v6_seed42, lcb_random_split_seed42, swebench_verified_mini_seed123, lcb_component_ablation_seed42, lcb_sensitivity_seed42)")
    parser.add_argument("--all", action="store_true", help="Recompute every experiment table in the manifest")
    parser.add_argument("--out", default=None, help="Optional path to save pairwise reports as JSON")
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    experiment_keys = [k for k in manifest if not k.startswith("_")] if args.all else ([args.experiment] if args.experiment else None)
    if not experiment_keys:
        parser.error("pass --experiment <key> or --all")

    all_reports: dict[str, list[dict]] = {}
    for experiment in experiment_keys:
        if experiment not in manifest:
            parser.error(f"'{experiment}' not found in manifest (available: {list(manifest.keys())})")
        all_reports[experiment] = recompute_experiment(manifest, experiment)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(all_reports, f, indent=2)
        print(f"\nSaved pairwise reports to {args.out}")


if __name__ == "__main__":
    main()
