"""Offline regression tests for the paper's statistical pipeline."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.recompute_statistics import (
    a12,
    bootstrap_ci,
    load_manifest_experiment,
    recompute_experiment,
    run_scott_knott,
    validate_experiment_inputs,
    wilcoxon_signed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.smoke

try:
    import rpy2  # noqa: F401
    _HAS_RPY2 = True
except ImportError:
    _HAS_RPY2 = False

requires_rpy2 = pytest.mark.skipif(
    not _HAS_RPY2,
    reason="requires R, the R package ScottKnottESD, and rpy2 — only needed "
    "for the no-API-cost statistical-reproduction path, see README",
)


def _write_result_file(path, test_results, key=None):
    payload = {"test_results": test_results} if key is None else {key: {"test_results": test_results}}
    path.write_text(json.dumps(payload))


def test_load_manifest_experiment_handles_flat_and_nested_shapes(tmp_path):
    default_path = tmp_path / "default.json"
    compas_path = tmp_path / "compas.json"
    _write_result_file(default_path, [{"problem_id": "p0", "pass_at_1": 0.4}])
    _write_result_file(compas_path, [{"problem_id": "p0", "pass_at_1": 0.6}], key="compas")

    manifest = {
        "example_experiment": {
            "baseline": "Default",
            "metric": "pass_at_1",
            "methods": {
                "Default": {"path": str(default_path), "key": None},
                "COMPAS": {"path": str(compas_path), "key": "compas"},
            },
        }
    }
    baseline, metric, methods = load_manifest_experiment(manifest, "example_experiment")
    assert baseline == "Default"
    assert metric == "pass_at_1"
    assert methods["Default"]["p0"]["pass_at_1"] == 0.4
    assert methods["COMPAS"]["p0"]["pass_at_1"] == 0.6


def test_a12_and_wilcoxon_agree_on_a_clear_win():
    better = np.array([0.9] * 20)
    worse = np.array([0.1] * 20)
    assert a12(better, worse) == 1.0
    assert wilcoxon_signed(better - worse) < 0.05
    ci, prob = bootstrap_ci(better, worse)
    assert prob == 1.0
    assert ci[0] > 0


@requires_rpy2
def test_real_scott_knott_esd_rank_1_is_best_and_ties_are_preserved():
    methods = {
        "High": np.array([0.86, 0.91, 0.88, 0.93, 0.89, 0.92, 0.87, 0.94, 0.90, 0.88]),
        "MediumA": np.array([0.46, 0.51, 0.48, 0.53, 0.49, 0.52, 0.47, 0.54, 0.50, 0.48]),
        "MediumB": np.array([0.46, 0.51, 0.48, 0.53, 0.49, 0.52, 0.47, 0.54, 0.50, 0.48]),
        "Low": np.array([0.06, 0.11, 0.08, 0.13, 0.09, 0.12, 0.07, 0.14, 0.10, 0.08]),
    }
    rows = run_scott_knott(methods)
    ranks = {name: rank for name, rank, _ in rows}
    assert ranks == {"High": 1, "MediumA": 2, "MediumB": 2, "Low": 3}


@requires_rpy2
def test_real_scott_knott_esd_handles_identical_method_vectors():
    methods = {
        "High": np.array([0.8, 0.9, 0.85, 0.9, 0.8]),
        "SameA": np.array([0.4, 0.4, 0.4, 0.4, 0.4]),
        "SameB": np.array([0.4, 0.4, 0.4, 0.4, 0.4]),
        "Low": np.array([0.1, 0.1, 0.1, 0.1, 0.1]),
    }
    ranks = {name: rank for name, rank, _ in run_scott_knott(methods)}
    assert ranks["High"] < ranks["SameA"]
    assert ranks["SameA"] == ranks["SameB"]
    assert ranks["SameA"] < ranks["Low"]


def test_manifest_validation_rejects_mixed_problem_sets():
    manifest = {
        "experiment": {
            "baseline": "A",
            "metric": "pass_at_1",
            "expected_problem_count": 2,
        }
    }
    methods = {
        "A": {"p0": {"pass_at_1": 0.0}, "p1": {"pass_at_1": 1.0}},
        "B": {"p0": {"pass_at_1": 0.0}, "other": {"pass_at_1": 1.0}},
    }
    with pytest.raises(ValueError, match="problem IDs differ"):
        validate_experiment_inputs(manifest, "experiment", methods)


_REAL_MANIFEST_PATH = REPO_ROOT / "data" / "raw_results" / "manifest.json"
_REAL_MANIFEST_EXPERIMENT_KEYS = (
    sorted(k for k in json.loads(_REAL_MANIFEST_PATH.read_text()).keys() if not k.startswith("_"))
    if _REAL_MANIFEST_PATH.exists()
    else []
)


@pytest.mark.skipif(not _REAL_MANIFEST_EXPERIMENT_KEYS, reason="requires the committed raw_results data")
@pytest.mark.parametrize("experiment", _REAL_MANIFEST_EXPERIMENT_KEYS)
def test_recompute_experiment_runs_end_to_end_against_real_manifest_data(experiment):
    """Run every experiment table's paired statistics against committed raw data."""
    manifest = json.loads(_REAL_MANIFEST_PATH.read_text())
    cwd = Path.cwd()
    import os

    os.chdir(REPO_ROOT)
    try:
        reports = recompute_experiment(manifest, experiment)
    finally:
        os.chdir(cwd)
    assert reports, f"{experiment}: expected at least one pairwise report"
