from src.metrics import (
    attach_protocol_v2_metrics,
    infer_n_passed,
    normalize_row_counts,
    pass_at_k_from_counts,
)


def test_infer_n_passed_clamps_bounds():
    assert infer_n_passed(1.0, 10) == 10
    assert infer_n_passed(0.0, 10) == 0
    assert infer_n_passed(0.51, 10) == 5
    assert infer_n_passed(0.49, 10) == 5


def test_temp0_single_sample_is_normalized_to_repeat_policy():
    row = {
        "config_id": "qwen3.5-9b__zero_shot__single_pass__t0.0_p0.75_f0.0",
        "pass_at_1": 1.0,
        "n_total": 1,
    }
    normalize_row_counts(row, default_n_total=10, deterministic_repeats=10)
    assert row["n_total"] == 10
    assert row["n_passed"] == 10
    assert row["pass_at_1"] == 1.0


def test_attach_protocol_v2_metrics_adds_row_fields_and_means():
    rows = [
        {"pass_at_1": 1.0, "n_total": 10, "n_passed": 10},
        {"pass_at_1": 0.0, "n_total": 10, "n_passed": 0},
    ]
    mean1, mean5, mean10, mean_avg8 = attach_protocol_v2_metrics(rows, default_n_total=10)
    assert mean1 == 0.5
    assert mean_avg8 == 0.5
    assert mean5 == 0.5
    assert mean10 == 0.5
    for row in rows:
        assert "pass_at_5" in row
        assert "pass_at_10" in row
        assert "avg_at_8" in row


def test_pass_at_k_matches_expected_edges():
    assert pass_at_k_from_counts(10, 0, 5) == 0.0
    assert pass_at_k_from_counts(10, 10, 5) == 1.0
    assert pass_at_k_from_counts(10, 1, 1) > 0.0
