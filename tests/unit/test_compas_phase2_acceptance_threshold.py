from src.compas_phase2 import _score_cost_decision


def test_threshold_uses_max_abs_and_ten_percent():
    # Below the extra-solved threshold, but cost also got WORSE -- the
    # score-gain-cost-not-worse relief only applies when cost is not worse,
    # so this must still reject.
    accepted, reason = _score_cost_decision(
        5.0,
        6.0,
        90.0,
        100.0,
        extra_solved=1,
        batch_size=20,
        min_extra_solved=1,
    )
    assert not accepted
    assert "insufficient_extra_solved" in reason

    accepted, reason = _score_cost_decision(
        5.0,
        6.0,
        100.0,
        90.0,
        extra_solved=2,
        batch_size=20,
        min_extra_solved=1,
    )
    assert accepted
    assert reason == "score_gain"


def test_accept_score_gain_below_extra_solved_threshold_when_cost_not_worse():
    accepted, reason = _score_cost_decision(
        3.0,
        4.0,
        100.0,
        80.0,
        extra_solved=0,
        batch_size=10,
        min_extra_solved=1,
    )
    assert accepted
    assert reason == "score_gain_cost_not_worse"


def test_reject_score_gain_below_extra_solved_threshold_when_cost_worse():
    accepted, reason = _score_cost_decision(
        3.0,
        4.0,
        80.0,
        100.0,
        extra_solved=0,
        batch_size=10,
        min_extra_solved=1,
    )
    assert not accepted
    assert "insufficient_extra_solved" in reason


def test_reject_when_extra_solved_below_threshold_even_with_tie_lower_cost():
    accepted, reason = _score_cost_decision(
        3.0,
        3.0,
        100.0,
        80.0,
        extra_solved=0,
        batch_size=10,
        min_extra_solved=1,
    )
    assert not accepted
    assert "insufficient_extra_solved" in reason
