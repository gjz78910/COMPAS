"""Verify reported paired statistics against raw result files and the supplement."""
from __future__ import annotations

import contextlib
import io
import json
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from scripts.recompute_statistics import recompute_experiment


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/raw_results/manifest.json"
REPORTED = ROOT / "data/reported_pairwise_stats.json"


def _recompute() -> dict:
    manifest = json.loads(MANIFEST.read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        return {experiment: recompute_experiment(manifest, experiment) for experiment in manifest if not experiment.startswith("_")}


def verify_raw_statistics() -> dict:
    actual = _recompute()
    expected = json.loads(REPORTED.read_text())
    if actual != expected:
        raise ValueError(
            "reported_pairwise_stats.json is stale; run "
            "python -m scripts.recompute_statistics --manifest data/raw_results/manifest.json "
            "--all --out data/reported_pairwise_stats.json"
        )
    return expected


def _table_text(tex: str, label: str) -> str:
    marker = rf"\label{{{label}}}"
    for match in re.finditer(r"\\begin\{table\*\}.*?\\end\{table\*\}", tex, re.S):
        if marker in match.group():
            return match.group()
    raise ValueError(f"supplement is missing {label}")


def _matches_pvalue(cell: str, probability: float) -> bool:
    # Compare at the precision printed in the table, including threshold notation.
    match = re.search(r"(?P<bound><)?(?P<value>[01]\.(?:\d{4}|\d{2}))(?!\d)", cell)
    if not match:
        raise ValueError(f"no p-value in supplement cell: {cell}")
    displayed = Decimal(match["value"])
    reported = Decimal(str(probability))
    if match["bound"]:
        return displayed in (Decimal("0.0001"), Decimal("0.01")) and reported < displayed
    return reported.quantize(displayed, rounding=ROUND_HALF_UP) == displayed


def _table_rows(tex: str, label: str) -> list[str]:
    return [row for row in re.split(r"\\\\\s*", _table_text(tex, label)) if "&" in row]


def _statistics_cell(cell: str) -> float:
    # A cell can have a numeric shade argument before the displayed statistic.
    numbers = re.findall(r"[+-]?\d+\.\d+", cell)
    if len(numbers) != 1:
        raise ValueError(f"expected one displayed statistic in {cell}")
    return float(numbers[0])


def _verify_block(tex: str, label: str, width: int, blocks: list[list[dict]]) -> None:
    rows = [
        row.split("&") for row in _table_rows(tex, label)
        if len(row.split("&")) == width * len(blocks) and r"\qcell" in row
    ]
    for column, expected in enumerate(blocks):
        if len(rows) != len(expected):
            raise ValueError(f"{label} has {len(rows)} rows, expected {len(expected)}")
        start = (column + 1) * width - 3
        for row, record in zip(rows, expected):
            delta, effect, probability = row[start:start + 3]
            observed = (_statistics_cell(delta), _statistics_cell(effect))
            target = (round(100 * record["diff"], 1), record["a12"])
            if not _matches_pvalue(probability, record["wilcoxon_p"]):
                raise ValueError(f"{label} / {record['method']}: incorrect p-value {probability}")
            if observed != target:
                raise ValueError(f"{label} / {record['method']}: {observed} differs from {target}")


def verify_supplement(supplement: Path, stats: dict | None = None) -> None:
    if stats is None:
        stats = verify_raw_statistics()
    tex = supplement.read_text()
    _verify_block(tex, "tab:appendix-pairwise-main", 5, [
        stats["lcb_primary_raw_budget"], stats["lcb_random_split_seed42"],
    ])
    _verify_block(tex, "tab:appendix-pairwise-seeds", 5, [
        stats["lcb_v6_seed7"] + stats["lcb_v6_seed2024"],
        stats["lcb_v6_seed123"] + stats["lcb_v6_seed31337"],
    ])
    qwen = {row["method"]: row for row in stats["lcb_qwen_seed42"]}
    _verify_block(tex, "tab:appendix-pairwise-generalization", 4, [
        stats["swebench_verified_mini_seed123"], stats["lcb_devstral_seed42"],
        [qwen[name] for name in ("COMPAS", "EcoTune", "PromiseTune", "RouteLLM")],
    ])
    _verify_block(tex, "tab:appendix-pairwise-ablations", 4, [
        stats["lcb_component_ablation_seed42"] + stats["lcb_sensitivity_seed42"],
    ])


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path)
    args = parser.parse_args()
    statistics = verify_raw_statistics()
    if args.supplement:
        verify_supplement(args.supplement, statistics)
    print("reported pairwise statistics verified")


if __name__ == "__main__":
    main()
