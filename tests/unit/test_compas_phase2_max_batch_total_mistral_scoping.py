"""Regression test for the Mistral-scoped phase-2 batch-size widening."""

from __future__ import annotations

from src.compas_offline_runner import _default_phase2_max_batch_total


def test_default_batch_total_widened_for_mistral_pool():
    assert _default_phase2_max_batch_total(["devstral-small", "devstral-large"]) == 10
    assert _default_phase2_max_batch_total(["devstral-large"]) == 10


def test_default_batch_total_unchanged_for_other_families():
    assert _default_phase2_max_batch_total(["deepseek-v4-pro"]) == 8
    assert _default_phase2_max_batch_total(["deepseek-v4-flash", "deepseek-v4-pro"]) == 8
    assert _default_phase2_max_batch_total(["qwen3.5-plus"]) == 8
    assert _default_phase2_max_batch_total(["qwen3.5-flash", "qwen3.5-plus"]) == 8


def test_default_batch_total_widened_for_mixed_pool_including_mistral():
    # A pool mixing a Mistral model with anything else should still widen --
    # the Mistral member is the one that needed more evidence per group.
    assert _default_phase2_max_batch_total(["deepseek-v4-pro", "devstral-large"]) == 10
