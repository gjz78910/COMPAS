"""Generate Figure 2 from non-test exploratory DeepSeek evaluation records.

The figure intentionally follows the three simple visual patterns in Figure 2:
joint versus one-dimension search, a model-specific before/after crossover,
and one global configuration versus group-specific configurations.

Example:
    python -m scripts.generate_exploratory_observations_figure \
      --records /path/to/eval_records_all_clean.jsonl \
      --output-dir /path/to/Figures \
      --metrics data/exploratory_records/figure2_metrics.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = ROOT / "data/exploratory_records/deepseek_non_test_records.jsonl"
DEFAULT_METRICS = ROOT / "data/exploratory_records/figure2_metrics.json"
PRIMARY_TEST_RESULTS = ROOT / "data/raw_results/lcb_v6_seed42_compas.json"
BLUE = "#4472C4"
ORANGE = "#ED7D31"
GREEN = "#9DC183"
GRAY = "#BFBFBF"
TEXT = "#303030"
PERCENT = 100.0
DATASET = "livecodebench"
V3 = "deepseek-v3"
V32 = "deepseek-v3.2"
GROUPS = ("Easy", "Medium", "Hard")
DEFAULT = ("zero_shot", "single_pass", 0.0, 0.75, 0.0)
BEFORE_CONFIG = ("gepa", "single_pass", 0.0, 0.55, 0.0)
JOINT_UPDATE = ("gepa", "single_pass", 0.0, 0.75, 0.0)


N_RESAMPLES = 5000
BOOTSTRAP_SEED = 42


def _bootstrap_ci(values: list[float], n_resamples: int = N_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of a single sample."""
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_resamples):
        means.append(fmean(values[rng.randrange(n)] for _ in range(n)))
    means.sort()
    lo = means[int(round(0.025 * (n_resamples - 1)))]
    hi = means[int(round(0.975 * (n_resamples - 1)))]
    return lo, hi


def _bootstrap_ci_grouped(
    group_values: dict[str, list[float]], n_resamples: int = N_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the equal-weight mean across groups.

    Each group is resampled independently (matching how the reported value
    itself is a mean of independent per-group means), then the three
    resampled group means are averaged, mirroring the reported statistic.
    """
    rng = random.Random(seed)
    groups = list(group_values)
    sizes = {group: len(group_values[group]) for group in groups}
    means = []
    for _ in range(n_resamples):
        group_means = [
            fmean(group_values[group][rng.randrange(sizes[group])] for _ in range(sizes[group]))
            for group in groups
        ]
        means.append(fmean(group_means))
    means.sort()
    lo = means[int(round(0.025 * (n_resamples - 1)))]
    hi = means[int(round(0.975 * (n_resamples - 1)))]
    return lo, hi


def _config(record: dict) -> tuple[str, str, float, float, float]:
    return (
        str(record["template_id"]),
        str(record["strategy_id"]),
        float(record["temperature"]),
        float(record["top_p"]),
        float(record.get("frequency_penalty", 0.0)),
    )


def _primary_test_ids() -> set[str]:
    """Return the primary v6-only test IDs used by the main LCB comparison."""
    result = json.loads(PRIMARY_TEST_RESULTS.read_text(encoding="utf-8"))
    return {row["problem_id"] for row in result["compas"]["test_results"]}


def _load(records_path: Path) -> dict[str, dict[str, list[dict]]]:
    """Load every non-test record for V3 and V3.2, merged across all release/split tags.

    LiveCodeBench releases are cumulative (release v1 problems are a subset of
    release v5, which is a subset of release v6, and so on), so partitioning
    records by a single split tag silently drops valid non-test records filed
    under a different tag for the same problem. The only exclusion that
    matters is the primary v6-only test split.
    """
    result: dict[str, dict[str, list[dict]]] = {model: defaultdict(list) for model in (V3, V32)}
    primary_test_ids = _primary_test_ids()
    with records_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("problem_id") in primary_test_ids:
                raise ValueError(
                    "Figure 2 records overlap the primary v6-only test set: "
                    f"{record['problem_id']}"
                )
            model = record.get("model_id")
            if (
                model in result
                and record.get("dataset") == DATASET
                and record.get("n_samples") == 1
            ):
                result[model][record["problem_id"]].append(record)
    if not all(result[model] for model in (V3, V32)):
        raise ValueError("DeepSeek-V3 and DeepSeek-V3.2 non-test records are required.")
    return result


def _is_default(record: dict) -> bool:
    return _config(record) == DEFAULT


def _resource_summary(records: list[dict]) -> dict[str, float | int]:
    """Return mean raw consumption for comparable single-sample records."""
    required = ("tokens_in_total", "tokens_out_total", "tokens_total", "time_generation_s")
    if not records or any(record.get(field) is None for record in records for field in required):
        raise ValueError("Figure 2 records require complete token and generation-time fields.")
    return {
        "n_evaluations": len(records),
        "mean_input_tokens": fmean(float(record["tokens_in_total"]) for record in records),
        "mean_output_tokens": fmean(float(record["tokens_out_total"]) for record in records),
        "mean_total_tokens": fmean(float(record["tokens_total"]) for record in records),
        "mean_time_s": fmean(float(record["time_generation_s"]) for record in records),
    }


def _o1_resources(records: dict[str, list[dict]]) -> list[dict[str, float | int]]:
    selected = [[] for _ in range(4)]
    for problem_records in records.values():
        default = [record for record in problem_records if _is_default(record)]
        prompt_only = [
            record for record in problem_records
            if record["template_id"] != "zero_shot" and _config(record)[1:] == DEFAULT[1:]
        ]
        decoding_only = [
            record for record in problem_records
            if record["template_id"] == "zero_shot" and not _is_default(record)
        ]
        joint = [
            record for record in problem_records
            if record["template_id"] != "zero_shot" and _config(record)[1:] != DEFAULT[1:]
        ]
        if default and prompt_only and decoding_only and joint:
            choices = (
                default[0],
                max(prompt_only, key=lambda record: record["pass_at_1"]),
                max(decoding_only, key=lambda record: record["pass_at_1"]),
                max(joint, key=lambda record: record["pass_at_1"]),
            )
            for bucket, record in zip(selected, choices):
                bucket.append(record)
    return [_resource_summary(rows) for rows in selected]


def _config_records(records: dict[str, list[dict]], config: tuple) -> dict[str, dict]:
    matched = {}
    for problem, problem_records in records.items():
        rows = [record for record in problem_records if _config(record) == config]
        if rows:
            matched[problem] = rows[-1]
    return matched


def _o2_resources(records: dict[str, dict[str, list[dict]]]) -> dict[str, dict[str, dict]]:
    selected = {
        model: {
            "before": _config_records(records[model], BEFORE_CONFIG),
            "after": _config_records(records[model], JOINT_UPDATE),
        }
        for model in (V3, V32)
    }
    shared = set.intersection(
        *(set(selected[model][stage]) for model in (V3, V32) for stage in ("before", "after"))
    )
    return {
        model: {
            stage: _resource_summary([selected[model][stage][problem] for problem in sorted(shared)])
            for stage in ("before", "after")
        }
        for model in (V3, V32)
    }


def _o3_resources(records: dict[str, list[dict]], result: dict) -> dict[str, dict]:
    configs = {
        "default": {group: tuple(result["default_config"]) for group in GROUPS},
        "global": {group: tuple(result["global_config"]) for group in GROUPS},
        "group_specific": {
            group: tuple(result["group_configs"][group]) for group in GROUPS
        },
    }
    resources = {}
    for name, by_group in configs.items():
        selected = [
            record
            for problem_records in records.values()
            for record in problem_records
            if record.get("difficulty") in by_group
            and _config(record) == by_group[record["difficulty"]]
        ]
        resources[name] = _resource_summary(selected)
    return resources


def _o1_values(records: dict[str, list[dict]]) -> tuple[list[float], list[tuple[float, float]], int]:
    """Return matched default, prompt-only, decoding-only, and joint outcomes.

    Also returns a bootstrap 95% CI of the mean for each condition, so the
    figure shows how precisely each mean is estimated rather than the raw
    spread of binary pass/fail outcomes (which is uninformatively wide).
    """
    rows = []
    for problem_records in records.values():
        default = [record for record in problem_records if _is_default(record)]
        prompt_only = [
            record for record in problem_records
            if record["template_id"] != "zero_shot" and _config(record)[1:] == DEFAULT[1:]
        ]
        decoding_only = [
            record for record in problem_records
            if record["template_id"] == "zero_shot" and not _is_default(record)
        ]
        joint = [
            record for record in problem_records
            if record["template_id"] != "zero_shot" and _config(record)[1:] != DEFAULT[1:]
        ]
        if default and prompt_only and decoding_only and joint:
            rows.append((
                default[0]["pass_at_1"],
                max(record["pass_at_1"] for record in prompt_only),
                max(record["pass_at_1"] for record in decoding_only),
                max(record["pass_at_1"] for record in joint),
            ))
    if not rows:
        raise ValueError("No matched DeepSeek-V3.2 records for Observation 1.")
    means = [fmean(row[index] for row in rows) for index in range(4)]
    cis = [_bootstrap_ci([row[index] for row in rows]) for index in range(4)]
    return means, cis, len(rows)


def _mean_absolute_contrast(contrasts: list[float], name: str) -> dict[str, float | int | str]:
    """Summarize nonadditivity with a standard two-factor contrast magnitude."""
    if not contrasts:
        raise ValueError(f"No complete two-factor contrasts for {name}.")
    return {
        "method": "mean absolute two-factor interaction contrast",
        "formula": "mean(abs((a1-b1)-(a0-b0)))",
        "value": fmean(abs(value) for value in contrasts),
        "n_contrasts": len(contrasts),
    }


def _o1_strength(records: dict[str, list[dict]]) -> dict[str, float | int | str]:
    """Prompt-by-decoder interaction over every complete within-task 2x2."""
    default_decoder = DEFAULT[1:]
    contrasts = []
    for problem_records in records.values():
        outcomes = {
            (record["template_id"], _config(record)[1:]): record["pass_at_1"]
            for record in problem_records
        }
        decoders = {decoder for _, decoder in outcomes}
        for decoder in decoders - {default_decoder}:
            cells = (
                ("zero_shot", default_decoder), ("gepa", default_decoder),
                ("zero_shot", decoder), ("gepa", decoder),
            )
            if all(cell in outcomes for cell in cells):
                contrasts.append(
                    (outcomes[("gepa", decoder)] - outcomes[("zero_shot", decoder)])
                    - (outcomes[("gepa", default_decoder)] - outcomes[("zero_shot", default_decoder)])
                )
    return _mean_absolute_contrast(contrasts, "Observation 1")


def _config_outcomes(records: dict[str, list[dict]], config: tuple) -> dict[str, float]:
    outcomes = {}
    for problem, problem_records in records.items():
        matches = [record["pass_at_1"] for record in problem_records if _config(record) == config]
        if matches:
            outcomes[problem] = matches[-1]
    return outcomes


def _o2_values(records: dict[str, dict[str, list[dict]]]) -> dict[str, dict[str, float | int]]:
    outcomes = {}
    for model in (V3, V32):
        before = _config_outcomes(records[model], BEFORE_CONFIG)
        after = _config_outcomes(records[model], JOINT_UPDATE)
        if not (set(before) & set(after)):
            raise ValueError(f"No matched {model} records for Observation 2.")
        outcomes[model] = {"before": before, "after": after}
    shared = set.intersection(
        *(set(outcomes[model][stage]) for model in (V3, V32) for stage in ("before", "after"))
    )
    if not shared:
        raise ValueError("No common matched records for Observation 2.")
    values = {}
    for model in (V3, V32):
        before = outcomes[model]["before"]
        after = outcomes[model]["after"]
        ordered_shared = sorted(shared)
        before_values = [before[problem] for problem in ordered_shared]
        after_values = [after[problem] for problem in ordered_shared]
        values[model] = {
            "before": fmean(before_values),
            "after": fmean(after_values),
            "before_ci": _bootstrap_ci(before_values),
            "after_ci": _bootstrap_ci(after_values),
            "n": len(shared),
        }
    return values


def _o2_strength(records: dict[str, dict[str, list[dict]]]) -> dict[str, float | int | str]:
    """Model-by-update interaction over shared problems with all four cells."""
    before_after = {
        model: {
            "before": _config_outcomes(records[model], BEFORE_CONFIG),
            "after": _config_outcomes(records[model], JOINT_UPDATE),
        }
        for model in (V3, V32)
    }
    shared = set.intersection(
        *(set(before_after[model][stage]) for model in (V3, V32) for stage in ("before", "after"))
    )
    contrasts = [
        (before_after[V3]["after"][problem] - before_after[V3]["before"][problem])
        - (before_after[V32]["after"][problem] - before_after[V32]["before"][problem])
        for problem in shared
    ]
    return _mean_absolute_contrast(contrasts, "Observation 2")


def _o3_values(records: dict[str, list[dict]]) -> dict:
    """Select one pooled and three group-specific historical configurations.

    Every candidate must have at least 50 observations in every group for the
    pooled choice, and at least 50 observations in the target group otherwise.
    Scores are an equal-weight mean over Easy, Medium, and Hard so the result
    does not merely reflect the largest group.
    """
    scores: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for problem_records in records.values():
        for record in problem_records:
            if record.get("difficulty") in GROUPS:
                scores[_config(record)][record["difficulty"]].append(record["pass_at_1"])

    def mean_by_group(config: tuple) -> dict[str, float]:
        return {group: fmean(scores[config][group]) for group in GROUPS}

    valid_global = [
        config for config, by_group in scores.items()
        if all(len(by_group[group]) >= 50 for group in GROUPS)
    ]
    global_config = max(
        valid_global,
        key=lambda config: fmean(value for group in GROUPS for value in scores[config][group]),
    )
    group_configs = {
        group: max(
            (config for config, by_group in scores.items() if len(by_group[group]) >= 50),
            key=lambda config: fmean(scores[config][group]),
        )
        for group in GROUPS
    }
    default_scores = mean_by_group(DEFAULT)
    global_scores = mean_by_group(global_config)
    group_scores = {group: fmean(scores[group_configs[group]][group]) for group in GROUPS}

    def group_ci(config_per_group: dict[str, tuple]) -> tuple[float, float]:
        return _bootstrap_ci_grouped({group: scores[config_per_group[group]][group] for group in GROUPS})

    default_config_per_group = {group: DEFAULT for group in GROUPS}
    global_config_per_group = {group: global_config for group in GROUPS}
    return {
        "values": {
            "default": fmean(default_scores.values()),
            "global": fmean(global_scores.values()),
            "group_specific": fmean(group_scores.values()),
        },
        "cis": {
            "default": group_ci(default_config_per_group),
            "global": group_ci(global_config_per_group),
            "group_specific": group_ci(group_configs),
        },
        "default_config": DEFAULT,
        "global_config": global_config,
        "group_configs": group_configs,
        "by_group": {
            "default": default_scores,
            "global": global_scores,
            "group_specific": group_scores,
        },
    }


def _o3_strength(records: dict[str, list[dict]]) -> dict[str, float | int | str]:
    """Group-by-configuration interaction over adequately observed grid cells."""
    scores: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for problem_records in records.values():
        for record in problem_records:
            if record.get("difficulty") in GROUPS:
                scores[_config(record)][record["difficulty"]].append(record["pass_at_1"])
    configs = [
        config for config, by_group in scores.items()
        if all(len(by_group[group]) >= 50 for group in GROUPS)
    ]
    means = {
        config: {group: fmean(scores[config][group]) for group in GROUPS}
        for config in configs
    }
    contrasts = [
        (means[first_config][first_group] - means[second_config][first_group])
        - (means[first_config][second_group] - means[second_config][second_group])
        for first_config, second_config in combinations(configs, 2)
        for first_group, second_group in combinations(GROUPS, 2)
    ]
    result = _mean_absolute_contrast(contrasts, "Observation 3")
    result["n_configurations"] = len(configs)
    result["minimum_records_per_configuration_group"] = 50
    return result


def compute(records_path: Path) -> dict:
    records = _load(records_path)
    o1, o1_cis, o1_n = _o1_values(records[V32])
    o2_records = {model: records[model] for model in (V3, V32)}
    o3_records = records[V32]
    o2 = _o2_values(o2_records)
    o2_resources = _o2_resources(o2_records)
    for model in (V3, V32):
        o2[model]["resources"] = o2_resources[model]
    o3 = _o3_values(o3_records)
    o3["resources"] = _o3_resources(o3_records, o3)
    return {
        "study": {
            "dataset": "LiveCodeBench",
            "note": "All non-test release/split tags merged; releases are cumulative.",
            "n_samples": 1,
            "n_problems": len({
                problem
                for model in (V3, V32)
                for problem in records[model]
            }),
            "excluded_primary_test_problems": len(_primary_test_ids()),
            "models": {
                model: sum(len(rows) for rows in records[model].values())
                for model in (V3, V32)
            },
        },
        "observation_1": {
            "values": o1,
            "cis": o1_cis,
            "n_matched_problems": o1_n,
            "resources": _o1_resources(records[V32]),
        },
        "observation_2": o2,
        "observation_3": o3,
        "quantitative_strengths": {
            "observation_1": _o1_strength(records[V32]),
            "observation_2": _o2_strength(o2_records),
            "observation_3": _o3_strength(o3_records),
        },
    }


def _style(axis) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.set_axisbelow(True)
    axis.yaxis.grid(True, color="#BFBFBF", linestyle=":", linewidth=0.65)


def _bar_labels(axis, bars, upper_errors: list[float] | None = None) -> None:
    if upper_errors is None:
        upper_errors = [0.0] * len(bars)
    for bar, upper_error in zip(bars, upper_errors):
        axis.annotate(
            f"{bar.get_height():.1f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height() + upper_error),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=TEXT,
        )


def _save(fig, output: Path) -> None:
    fig.tight_layout(pad=0.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def _ci_yerr(values: list[float], cis: list[tuple[float, float]]) -> list[list[float]]:
    """Convert (mean, (ci_lo, ci_hi)) pairs into matplotlib's [lower, upper] yerr format."""
    lower = [PERCENT * (value - ci[0]) for value, ci in zip(values, cis)]
    upper = [PERCENT * (ci[1] - value) for value, ci in zip(values, cis)]
    return [lower, upper]


def _plot_o1(metrics: dict, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(2.415, 1.65))
    _style(axis)
    raw_values = metrics["observation_1"]["values"]
    values = [PERCENT * value for value in raw_values]
    errors = _ci_yerr(raw_values, metrics["observation_1"]["cis"])
    labels = ["Default", "Prompt\nsearch", "Decoding\nsearch", "Joint\nsearch"]
    bars = axis.bar(
        range(4), values, yerr=errors, capsize=2.5,
        error_kw={"elinewidth": 0.9, "ecolor": TEXT},
        color=[GRAY, BLUE, ORANGE, GREEN], width=0.62,
    )
    axis.axhline(values[0], color="#666666", linewidth=0.9, linestyle="--")
    axis.set_ylabel("Pass@1 (\\%)")
    axis.set_xticks(range(4), labels, fontsize=6.2)
    axis.set_ylim(45, 84)
    _bar_labels(axis, bars, upper_errors=errors[1])
    _save(fig, output)


def _plot_o2(metrics: dict, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(2.15, 1.65))
    _style(axis)
    # Offset the first point so its two-line tick label remains inside the axis.
    base_x_values = [0.10, 1.0]
    # Dodge the two series apart horizontally so their CI whiskers sit
    # side-by-side instead of stacked on top of each other; the tick labels
    # stay centered on the undodged base positions.
    dodge = 0.045
    values = metrics["observation_2"]
    all_y_values = []
    # V3's label always sits above its own CI cap, V3.2's always below its own CI
    # cap, at both x-positions, so the two models' labels never collide even
    # when the lines themselves are close together.
    for color, marker, style, model, label, above, direction in (
        (BLUE, "o", "-", V3, "DeepSeek-V3", True, -1),
        (ORANGE, "s", "--", V32, "DeepSeek-V3.2", False, 1),
    ):
        x_values = [x + direction * dodge for x in base_x_values]
        y_values = [PERCENT * values[model]["before"], PERCENT * values[model]["after"]]
        raw_values = [values[model]["before"], values[model]["after"]]
        cis = [values[model]["before_ci"], values[model]["after_ci"]]
        yerr = _ci_yerr(raw_values, cis)
        all_y_values.extend(y_values)
        all_y_values.extend(PERCENT * ci[0] for ci in cis)
        all_y_values.extend(PERCENT * ci[1] for ci in cis)
        axis.errorbar(
            x_values, y_values, yerr=yerr, color=color, marker=marker, linestyle=style,
            linewidth=1.8, markersize=4.6, label=label, capsize=2.5, elinewidth=0.9,
        )
        for x_value, y_value, err_lo, err_hi in zip(x_values, y_values, yerr[0], yerr[1]):
            cap = y_value + err_hi if above else y_value - err_lo
            offset = (0, 4) if above else (0, -4)
            axis.annotate(
                f"{y_value:.1f}", (x_value, cap), xytext=offset, textcoords="offset points",
                ha="center", va="bottom" if above else "top", fontsize=6.7, fontweight="bold", color=color,
            )
    axis.set_ylabel("Pass@1 (\\%)")
    axis.set_xticks(base_x_values, ["Before\ntuning", "After\ntuning"], fontsize=6.5)
    axis.set_xlim(-0.05, 1.0 + dodge + 0.05)
    axis.set_ylim(63, 85)
    axis.legend(frameon=False, fontsize=5.7, loc="upper center")
    _save(fig, output)


def _plot_o3(metrics: dict, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(2.415, 1.65))
    _style(axis)
    values = metrics["observation_3"]["values"]
    cis = metrics["observation_3"]["cis"]
    keys = ("default", "global", "group_specific")
    raw_values = [values[key] for key in keys]
    ordered = [PERCENT * value for value in raw_values]
    errors = _ci_yerr(raw_values, [cis[key] for key in keys])
    labels = ["Default", "Tuned across\nall groups", "Tuned within\neach group"]
    bars = axis.bar(
        range(3), ordered, yerr=errors, capsize=2.5,
        error_kw={"elinewidth": 0.9, "ecolor": TEXT},
        color=[GRAY, ORANGE, BLUE], width=0.70,
    )
    axis.axhline(ordered[0], color="#666666", linewidth=0.9, linestyle="--")
    axis.set_ylabel("Mean group\nPass@1 (\\%)")
    axis.set_xticks(range(3), labels, fontsize=6.2)
    axis.set_ylim(40, 72)
    _bar_labels(axis, bars, upper_errors=errors[1])
    _save(fig, output)


def plot(metrics: dict, output_dir: Path) -> None:
    plt.rcParams.update({"font.size": 7.5})
    _plot_o1(metrics, output_dir / "property1.pdf")
    _plot_o2(metrics, output_dir / "property2.pdf")
    _plot_o3(metrics, output_dir / "property3.pdf")


def validate(records_path: Path = DEFAULT_RECORDS, metrics_path: Path = DEFAULT_METRICS) -> dict:
    """Fail if the shipped Figure 2 metrics do not match the shipped records."""
    computed = compute(records_path)
    committed = json.loads(metrics_path.read_text(encoding="utf-8"))
    if json.dumps(committed, sort_keys=True) != json.dumps(computed, sort_keys=True):
        raise ValueError(
            "Figure 2 metrics are stale; rerun scripts.generate_exploratory_observations_figure."
        )
    return computed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Figures")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--verify", action="store_true", help="verify the committed Figure 2 metrics without writing files")
    args = parser.parse_args()
    if args.verify:
        metrics = validate(args.records, args.metrics)
        for observation, result in metrics["quantitative_strengths"].items():
            print(f"{observation}: {result['value']:.6f} ({result['n_contrasts']} contrasts)")
        return
    metrics = compute(args.records)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    plot(metrics, args.output_dir)


if __name__ == "__main__":
    main()
