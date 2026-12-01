"""Regression test for the best_seen_candidate clobbering bug."""

from __future__ import annotations

from src.compas_phase2 import _should_update_best_seen


def test_cold_start_always_initializes():
    assert _should_update_best_seen(
        had_prior_best_seen=False,
        recheck_performed=False,
        mini_new_pass=0.0,
        best_seen_score_current_batch=float("-inf"),
    )


def test_recheck_confirmed_new_beats_current_batch_updates():
    assert _should_update_best_seen(
        had_prior_best_seen=True,
        recheck_performed=True,
        mini_new_pass=0.8,
        best_seen_score_current_batch=0.556,
    )


def test_recheck_confirmed_new_does_not_beat_current_batch_no_update():
    assert not _should_update_best_seen(
        had_prior_best_seen=True,
        recheck_performed=True,
        mini_new_pass=0.5,
        best_seen_score_current_batch=0.556,
    )


def test_recheck_skipped_never_clobbers_resumed_best_seen():
    # The exact live failure: new (0.250) didn't beat the resumed historical
    # score (0.556), so the recheck was skipped and current_batch is -inf.
    # 0.250 > -inf is trivially true -- a naive `mini_new_pass > current_batch`
    # check (the first, broken fix attempt) would wrongly update here.
    assert not _should_update_best_seen(
        had_prior_best_seen=True,
        recheck_performed=False,
        mini_new_pass=0.250,
        best_seen_score_current_batch=float("-inf"),
    )


def test_recheck_skipped_with_zero_score_never_clobbers_resumed_best_seen():
    assert not _should_update_best_seen(
        had_prior_best_seen=True,
        recheck_performed=False,
        mini_new_pass=0.0,
        best_seen_score_current_batch=float("-inf"),
    )
