import json

import pytest

from scripts.generate_paper_table_stats import (
    DEFAULT_MANIFEST,
    _add_normalized_shades,
    build_paper_table_stats,
    _five_seed,
    _swebench,
    _single_seed,
)
from scripts.verify_artifact import DEFAULT_CHECKSUMS, DEFAULT_DERIVED, verify
from scripts.generate_exploratory_observations_figure import validate as validate_figure2
from scripts.verify_prompt_materials import validate as validate_prompt_materials


@pytest.fixture(scope="module")
def manifest():
    return json.loads(DEFAULT_MANIFEST.read_text())


def test_main_seed_reproduces_reported_values(manifest):
    rows = _single_seed(manifest, "lcb_primary_raw_budget")
    assert rows["COMPAS"]["pass_at_1"]["value"] == pytest.approx(0.528)
    assert rows["COMPAS"]["cost_usd"]["value"] == pytest.approx(4.92, abs=0.01)
    assert rows["Default"]["cost_usd"]["value"] == pytest.approx(14.67, abs=0.01)
    assert rows["RouteLLM"]["cost_usd"]["value"] == pytest.approx(4.90, abs=0.01)
    assert all(row["pass_at_1"]["rank"] is None for row in rows.values())


def test_promisetune_manifest_uses_its_own_result_key(manifest):
    for experiment, spec in manifest.items():
        if experiment.startswith("_") or "PromiseTune" not in spec["methods"]:
            continue
        key = spec["methods"]["PromiseTune"].get("key")
        assert key in {"promisetune", "methods.PromiseTune"}


def test_random30_near_equal_costs_remain_near_equal(manifest):
    rows = _add_normalized_shades(_single_seed(manifest, "lcb_random_split_seed42"))
    route = rows["RouteLLM"]["cost_usd"]["value"]
    compas = rows["COMPAS"]["cost_usd"]["value"]
    assert route == pytest.approx(2.19, abs=0.01)
    assert compas == pytest.approx(1.09, abs=0.01)
    assert route - compas > 1.0
    route_shade = rows["RouteLLM"]["cost_usd"]["shade_percent"]
    compas_shade = rows["COMPAS"]["cost_usd"]["shade_percent"]
    assert compas_shade > route_shade
    assert all(row["pass_at_1"]["rank"] is None for row in rows.values())


def test_five_seed_summary_uses_five_independent_values(manifest):
    rows = _five_seed(manifest)
    for method in rows.values():
        for metric in method.values():
            assert metric["n_seeds"] == 5
            assert len(metric["seed_values"]) == 5
            assert metric["sd"] >= 0.0
    assert {name: row["pass_at_1"]["rank"] for name, row in rows.items()} == {
        "Default": 4,
        "COMPAS": 1,
        "EcoTune": 5,
        "PromiseTune": 3,
        "RouteLLM": 2,
    }


def test_swebench_difficulty_breakdown_covers_all_tasks(manifest):
    table = _swebench(manifest)
    rows = table["by_difficulty"]
    assert rows["COMPAS"]["Easy"]["resolved"] == 17
    assert rows["COMPAS"]["Medium"]["resolved"] == 19
    assert rows["COMPAS"]["Hard"]["resolved"] == 2
    for method in rows.values():
        assert sum(method[level]["tasks"] for level in ("Easy", "Medium", "Hard")) == 50
    assert table["overall"]["COMPAS"]["pass_at_1"]["value"] == pytest.approx(0.76)
    assert table["overall"]["COMPAS"]["cost_usd"]["value"] == pytest.approx(37.37, abs=0.01)
    assert table["overall"]["COMPAS"]["runtime_hours"]["value"] == pytest.approx(6.83, abs=0.01)


def test_cross_model_tables_reproduce_all_reported_metrics(manifest):
    devstral = _single_seed(manifest, "lcb_devstral_seed42", "devstral-large")
    qwen = _single_seed(
        manifest,
        "lcb_qwen_seed42",
        include_methods={"Default-plus", "COMPAS", "EcoTune", "PromiseTune", "RouteLLM"},
    )
    assert devstral["COMPAS"]["pass_at_1"]["value"] == pytest.approx(0.2714285714)
    assert devstral["COMPAS"]["cost_usd"]["value"] == pytest.approx(1.38, abs=0.01)
    assert devstral["COMPAS"]["runtime_hours"]["value"] == pytest.approx(7.33, abs=0.01)
    assert qwen["COMPAS"]["pass_at_1"]["value"] == pytest.approx(0.4057142857)
    assert qwen["COMPAS"]["cost_usd"]["value"] == pytest.approx(1.01, abs=0.01)
    assert qwen["COMPAS"]["runtime_hours"]["value"] == pytest.approx(15.26, abs=0.01)
    assert qwen["EcoTune"]["runtime_hours"]["value"] == pytest.approx(59.82, abs=0.01)


def test_ablation_includes_no_model_selection(manifest):
    rows = _single_seed(manifest, "lcb_component_ablation_seed42")
    result = rows["No-Model-Selection"]
    assert result["pass_at_1"]["value"] == pytest.approx(0.44)
    assert result["cost_usd"]["value"] == pytest.approx(4.71, abs=0.01)
    assert result["runtime_hours"]["value"] == pytest.approx(6.30, abs=0.01)


def test_time_uses_actual_elapsed_calls_not_cost_standardization(manifest):
    rows = _single_seed(manifest, "lcb_component_ablation_seed42")
    result = rows["No-History-Compacting"]
    assert result["cost_usd"]["value"] == pytest.approx(4.81, abs=0.01)
    assert result["runtime_hours"]["value"] == pytest.approx(7.27, abs=0.01)


def test_committed_artifact_is_self_consistent():
    comparisons, raw_files, release_files = verify(DEFAULT_MANIFEST, DEFAULT_CHECKSUMS, DEFAULT_DERIVED)
    assert (comparisons, raw_files) == (12, 64)
    assert release_files > raw_files


def test_figure2_reproduces_its_plotted_values():
    result = validate_figure2()
    assert result["observation_1"]["values"] == pytest.approx([0.527, 0.643, 0.649, 0.722], abs=0.001)
    assert result["study"]["n_problems"] == 880
    assert result["study"]["excluded_primary_test_problems"] == 175
    assert result["observation_2"]["deepseek-v3"]["after"] == pytest.approx(0.772, abs=0.001)
    assert result["observation_2"]["deepseek-v3.2"]["after"] == pytest.approx(0.721, abs=0.001)
    assert result["observation_3"]["values"]["group_specific"] == pytest.approx(0.624, abs=0.001)
    strengths = result["quantitative_strengths"]
    assert strengths["observation_1"]["value"] == pytest.approx(0.159005, abs=1e-6)
    assert strengths["observation_1"]["n_contrasts"] == 1327
    assert strengths["observation_2"]["value"] == pytest.approx(0.191781, abs=1e-6)
    assert strengths["observation_2"]["n_contrasts"] == 219
    assert strengths["observation_3"]["value"] == pytest.approx(0.086281, abs=1e-6)
    assert strengths["observation_3"]["n_contrasts"] == 2223


def test_primary_prompt_materials_match_the_online_result():
    assert validate_prompt_materials() == (4, 4)


def test_every_displayed_result_cell_is_locked_to_raw_data(manifest):
    stats = build_paper_table_stats(manifest)
    expected = {
        ("main_seed", "v6_only_seed42"): {
            "Default": (0.406, 14.67, 6.9), "RouteLLM": (0.417, 4.90, 12.9),
            "EcoTune": (0.459, 36.57, 149.1), "PromiseTune": (0.417, 15.40, 11.4),
            "COMPAS": (0.528, 4.92, 9.9),
        },
        ("main_seed", "random30_seed42"): {
            "Default": (0.556, 5.04, 2.7), "RouteLLM": (0.556, 2.19, 5.4),
            "EcoTune": (0.511, 11.86, 8.2), "PromiseTune": (0.596, 12.94, 57.4),
            "COMPAS": (0.622, 1.09, 5.5),
        },
        ("five_seed_v6_only",): {
            "Default": (0.414, 71.82, 37.6), "RouteLLM": (0.448, 39.09, 192.0),
            "EcoTune": (0.408, 164.25, 598.4), "PromiseTune": (0.418, 110.54, 454.9),
            "COMPAS": (0.516, 11.84, 48.9),
        },
        ("swebench", "overall"): {
            "Default": (0.680, 31.09, 10.3), "RouteLLM": (0.700, 8.82, 10.6),
            "EcoTune": (0.640, 29.80, 7.0), "PromiseTune": (0.700, 25.90, 6.2),
            "COMPAS": (0.760, 37.37, 6.8),
        },
        ("cross_model_seed42", "devstral"): {
            "Default": (0.206, 0.11, 0.1), "RouteLLM": (0.206, 2.21, 1.5),
            "EcoTune": (0.293, 3.82, 11.1), "PromiseTune": (0.259, 3.54, 7.7),
            "COMPAS": (0.271, 1.38, 7.3),
        },
        ("cross_model_seed42", "qwen3.5"): {
            "Default-plus": (0.331, 6.29, 3.3), "RouteLLM": (0.257, 3.52, 4.2),
            "EcoTune": (0.350, 20.25, 59.8), "PromiseTune": (0.269, 7.08, 6.7),
            "COMPAS": (0.406, 1.01, 15.3),
        },
        ("ablation_seed42",): {
            "No-Decoding-Search": (0.463, 15.33, 11.4),
            "No-Prompt-Search": (0.417, 15.36, 12.4),
            "No-History-Pack": (0.411, 15.01, 12.2),
            "No-History-Compacting": (0.503, 4.81, 7.3),
            "No-Task-Grouping": (0.394, 15.81, 12.3),
            "No-Model-Selection": (0.440, 4.71, 6.3),
            "No-Model-Probe": (0.403, 7.07, 19.9),
            "Full COMPAS": (0.528, 4.92, 9.9),
        },
        ("sensitivity_seed42",): {
            "Difficulty-Only Grouping": (0.469, 1.69, 9.8),
            "XGBoost Difficulty Predictor": (0.497, 4.73, 8.2),
            "k-NN Difficulty Predictor": (0.451, 1.72, 9.2),
            "Half Search Budget (0.5M Tokens)": (0.417, 14.64, 10.5),
            "Double Search Budget (2M Tokens)": (0.466, 14.95, 18.8),
            "Short Context": (0.440, 1.73, 9.3),
            "Flash Reflect": (0.503, 4.64, 6.7),
            "Max-Pass Pareto": (0.509, 4.61, 10.9),
            "Min-Cost Pareto": (0.503, 4.68, 10.9),
            "Full COMPAS": (0.528, 4.92, 9.9),
        },
    }
    probe = stats["ablation_seed42"]["No-Model-Probe"]
    assert probe["pass_at_1"]["ci95"] == [0.331, 0.477]
    assert probe["source"] == "reported_controls.csv#joint_no_probe_1m"
    for path, rows in expected.items():
        table = stats
        for part in path:
            table = table[part]
        assert set(rows) == set(table)
        for method, values in rows.items():
            actual = table[method]
            assert actual["pass_at_1"]["value"] == pytest.approx(values[0], abs=0.0005)
            assert actual["cost_usd"]["value"] == pytest.approx(values[1], abs=0.005)
            assert actual["runtime_hours"]["value"] == pytest.approx(values[2], abs=0.05)
