"""Verify all paper-result provenance and derived statistics offline.

Usage:
    python -m scripts.verify_artifact

The command makes no API calls and does not modify the artifact. It fails if a
raw result changed, a manifest entry points to an incompatible problem set, a
sample count is invalid, or ``data/paper_table_stats.json`` is stale.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from scripts.generate_paper_table_stats import (
    DEFAULT_RANK_OUTPUT,
    build_paper_table_stats,
    write_statistical_ranks,
)
from scripts.recompute_statistics import (
    a12,
    load_manifest_experiment,
    validate_experiment_inputs,
    wilcoxon_signed,
)
from scripts.generate_exploratory_observations_figure import validate as validate_figure2
from scripts.verify_reported_pairwise_stats import verify_raw_statistics
from scripts.verify_prompt_materials import validate as validate_prompt_materials
from scripts.analyze_search_controls import analyze as analyze_search_controls
from scripts.verify_case_studies import validate as validate_case_studies
from scripts.verify_router_analysis import validate as validate_router_analysis


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data/raw_results/manifest.json"
DEFAULT_CHECKSUMS = ROOT / "data/raw_results/SHA256SUMS"
DEFAULT_DERIVED = ROOT / "data/paper_table_stats.json"
DEFAULT_RELEASE_CHECKSUMS = ROOT / "data/SHA256SUMS"


def _intentional_files() -> set[str]:
    excluded_parts = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git"}
    excluded_names = {".DS_Store"}
    return {
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.relative_to(ROOT).parts[0] not in {"results", "cache", ".venv", "Figures"}
        and path.name not in excluded_names
        and path != DEFAULT_RELEASE_CHECKSUMS
        and path.suffix != ".pyc"
        and not excluded_parts.intersection(path.relative_to(ROOT).parts)
    }


def _verify_release_checksums(path: Path) -> int:
    expected = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, relative = line.split(maxsplit=1)
        expected[relative.lstrip("*")] = digest
    intentional = _intentional_files()
    if set(expected) != intentional:
        missing = sorted(intentional - set(expected))
        extra = sorted(set(expected) - intentional)
        raise ValueError(
            f"release checksum coverage differs: missing={missing}, extra={extra}"
        )
    for relative, digest in expected.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"release checksum mismatch: {relative}")
    return len(expected)


def _verify_primary_headline(manifest: dict) -> None:
    """Check the main paper's COMPAS-versus-best-baseline contrast."""
    _, _, methods = load_manifest_experiment(manifest, "lcb_primary_raw_budget")
    ids = sorted(methods["COMPAS"])
    compas = np.array([methods["COMPAS"][key]["pass_at_1"] for key in ids])
    ecotune = np.array([methods["EcoTune"][key]["pass_at_1"] for key in ids])
    observed = (
        round(float(compas.mean()), 4),
        round(float(ecotune.mean()), 4),
        round(a12(compas, ecotune), 3),
        round(wilcoxon_signed(compas - ecotune, mode="asymptotic"), 4),
    )
    expected = (0.5280, 0.4589, 0.544, 0.0167)
    if observed != expected:
        raise ValueError(
            f"primary COMPAS-versus-EcoTune contrast differs: {observed} != {expected}"
        )


def _verify_checksums(path: Path) -> set[str]:
    checked = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        relative = relative.lstrip("*")
        target = ROOT / relative
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch: {relative}")
        checked.add(relative)
    return checked


def verify(
    manifest_path: Path,
    checksums_path: Path,
    derived_path: Path,
    ranks_path: Path = DEFAULT_RANK_OUTPUT,
    release_checksums_path: Path = DEFAULT_RELEASE_CHECKSUMS,
) -> tuple[int, int, int]:
    manifest = json.loads(manifest_path.read_text())
    comparison_count = 0
    for experiment in manifest:
        if experiment.startswith("_"):
            continue
        _, _, methods = load_manifest_experiment(manifest, experiment)
        validate_experiment_inputs(manifest, experiment, methods)
        comparison_count += 1

    for name, spec in manifest.get("_supporting_records", {}).items():
        if name == "figure2_exploratory_records":
            validate_figure2(ROOT / spec["path"])
        elif name == "xgboost_router_decisions":
            validate_router_analysis()
        else:
            raise ValueError(f"unknown supporting record: {name}")
    validate_prompt_materials()
    validate_case_studies()
    analyze_search_controls()
    verify_raw_statistics()
    _verify_primary_headline(manifest)
    checked_paths = _verify_checksums(checksums_path)
    manifest_paths = {
        method["path"]
        for experiment, spec in manifest.items()
        if not experiment.startswith("_")
        for method in spec["methods"].values()
    }
    manifest_paths.update(
        spec["path"] for spec in manifest.get("_supporting_records", {}).values()
    )
    if checked_paths != manifest_paths:
        missing = sorted(manifest_paths - checked_paths)
        extra = sorted(checked_paths - manifest_paths)
        raise ValueError(f"checksum coverage differs from manifest: missing={missing}, extra={extra}")
    expected = build_paper_table_stats(manifest)
    committed = json.loads(derived_path.read_text())
    if committed != expected:
        raise ValueError(
            "data/paper_table_stats.json is stale; run "
            "python -m scripts.generate_paper_table_stats"
        )
    with tempfile.TemporaryDirectory(prefix="compas-verify-") as temporary:
        temporary_ranks = Path(temporary) / "statistical_ranks.csv"
        write_statistical_ranks(temporary_ranks, expected)
        if ranks_path.read_text() != temporary_ranks.read_text():
            raise ValueError(
                "data/statistical_ranks.csv is stale; run "
                "python -m scripts.generate_paper_table_stats"
            )
    release_count = _verify_release_checksums(release_checksums_path)
    return comparison_count, len(checked_paths), release_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    parser.add_argument("--derived", type=Path, default=DEFAULT_DERIVED)
    parser.add_argument("--ranks", type=Path, default=DEFAULT_RANK_OUTPUT)
    parser.add_argument(
        "--release-checksums", type=Path, default=DEFAULT_RELEASE_CHECKSUMS
    )
    args = parser.parse_args()
    comparison_count, checksum_count, release_count = verify(
        args.manifest,
        args.checksums,
        args.derived,
        args.ranks,
        args.release_checksums,
    )
    print(
        f"verified {comparison_count} comparisons, {checksum_count} raw result files, "
        f"and {release_count} release files"
    )


if __name__ == "__main__":
    main()
