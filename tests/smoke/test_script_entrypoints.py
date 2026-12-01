"""Every documented command-line script must import and expose working help."""
from __future__ import annotations

import subprocess
import sys

import pytest


MODULES = (
    "build_compas_phase2_history_pack",
    "build_swebench_history_pack",
    "evaluate_swebench_official_image",
    "generate_paper_table_stats",
    "generate_exploratory_observations_figure",
    "recompute_statistics",
    "run_agent_compas",
    "run_lcb_ablation",
    "run_lcb_default",
    "run_lcb_experiments",
    "update_swebench_history_pack",
    "verify_artifact",
    "verify_prompt_materials",
    "verify_reported_pairwise_stats",
)


@pytest.mark.parametrize("module", MODULES)
def test_script_help(module):
    result = subprocess.run(
        [sys.executable, "-m", f"scripts.{module}", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
