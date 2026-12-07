"""Regression test for the history-pack auto-refresh glob bug."""

from __future__ import annotations

import json

from scripts.run_lcb_experiments import _auto_refresh_phase2_history_pack
from src.compas_phase2 import _successful_historical_candidates


def test_auto_refresh_finds_setup_prefixed_dataset_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    experiment_dir = tmp_path / "results" / "some_experiment"
    experiment_dir.mkdir(parents=True)

    # Real production caches are named "{setup}_eval_dataset.jsonl", never
    # the bare "eval_dataset.jsonl" the old glob required.
    dataset_file = experiment_dir / "v6_eval_dataset.jsonl"
    rows = [
        {
            "problem_id": "lcb_demo_1",
            "model_id": "deepseek-v4-pro",
            "config_id": "deepseek-v4-pro__zero_shot__single_pass__t0.3_p0.75_f0.0",
            "pass_at_1": 1.0,
            "tokens_total": 1000,
        },
        {
            "problem_id": "lcb_demo_2",
            "model_id": "deepseek-v4-pro",
            "config_id": "deepseek-v4-pro__zero_shot__single_pass__t0.3_p0.75_f0.0",
            "pass_at_1": 0.0,
            "tokens_total": 900,
        },
    ]
    with open(dataset_file, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    train_problem_meta = {
        "lcb_demo_1": {"difficulty": "Easy", "test_type": "functional"},
        "lcb_demo_2": {"difficulty": "Easy", "test_type": "functional"},
    }

    _, summary = _auto_refresh_phase2_history_pack(
        model_id="deepseek-v4-pro",
        test_version="v6",
        train_problem_meta=train_problem_meta,
    )

    assert summary is not None
    assert not summary.get("auto_refresh_empty_rows"), (
        "auto-refresh fell back to the generic seeded pack -- the default "
        "dataset_glob no longer matches setup-prefixed cache filenames "
        "like 'v6_eval_dataset.jsonl'."
    )
    assert int(summary.get("total_rows", 0)) > 0


def test_successful_historical_candidates_reads_representative_problem_ids():
    """Regression test for a second bug found the same day: build_phase2_history_pack.py's
    LCB-style aggregated rows carry real per-problem evidence under
    "representative_problem_ids" (a list), not a singular "problem_id".
    `_successful_historical_candidates` only ever read "problem_id", so every
    row sourced from the (now-fixed) auto-refreshed pack looked
    aggregate-only and never seeded the search, even with real concrete
    evidence sitting right there under a different key.
    """
    rows = [
        {
            "instruction": "some evolved instruction text",
            "temperature": 0.3,
            "top_p": 0.75,
            "frequency_penalty": 0.0,
            "pass_rate_unique_problem": 1.0,
            "pass_at_1": 1.0,
            "representative_problem_ids": ["lcb_demo_1", "lcb_demo_2"],
        }
    ]

    out = _successful_historical_candidates(
        rows, allowed_problem_ids={"lcb_demo_1", "lcb_demo_2", "lcb_demo_3"}
    )

    assert out, "expected a candidate to be found"
    assert out[0]["problem_ids"] != ["(group-aggregate evidence)"], (
        "candidate with real representative_problem_ids was treated as "
        "aggregate-only; representative_problem_ids must be read as "
        "concrete evidence."
    )
    assert set(out[0]["problem_ids"]) == {"lcb_demo_1", "lcb_demo_2"}


def test_successful_historical_candidates_filters_by_model():
    """Regression test for a third bug found the same day: multi-model COMPAS
    routes each difficulty x type group to a possibly different model (Phase
    1 selection), but the history pack was only ever built for the pool's
    first model, and even after merging both models' packs together,
    `_successful_historical_candidates` had no way to avoid seeding a group
    from a candidate that only ran on the *other* model in the pool.
    `required_model_id` must restrict results to the group's own model.
    """
    rows = [
        {
            "instruction": "pro instruction",
            "temperature": 0.3,
            "top_p": 0.75,
            "frequency_penalty": 0.0,
            "pass_at_1": 1.0,
            "model_id": "deepseek-v4-pro",
            "representative_problem_ids": ["lcb_demo_1"],
        },
        {
            "instruction": "flash instruction",
            "temperature": 0.6,
            "top_p": 0.95,
            "frequency_penalty": 0.1,
            "pass_at_1": 1.0,
            "model_id": "deepseek-v4-flash",
            "representative_problem_ids": ["lcb_demo_2"],
        },
    ]
    allowed = {"lcb_demo_1", "lcb_demo_2"}

    pro_only = _successful_historical_candidates(
        rows, allowed_problem_ids=allowed, required_model_id="deepseek-v4-pro"
    )
    flash_only = _successful_historical_candidates(
        rows, allowed_problem_ids=allowed, required_model_id="deepseek-v4-flash"
    )
    unfiltered = _successful_historical_candidates(rows, allowed_problem_ids=allowed)

    assert len(pro_only) == 1 and pro_only[0]["candidate"]["instruction"] == "pro instruction"
    assert len(flash_only) == 1 and flash_only[0]["candidate"]["instruction"] == "flash instruction"
    assert len(unfiltered) == 2, "with no model filter, both models' candidates should be visible"


def test_successful_historical_candidates_relaxes_near_miss_for_hard():
    """The strict min_pass=0.999 bar discarded every real near-miss
    historical candidate for Hard-difficulty groups (e.g. 5/6 solved),
    even though Hard/stdin only rarely produces a literal 1.0.
    A candidate that missed at
    most 1 problem (known via group_size/n_unique_problems) should now be
    admitted for Hard specifically -- still just added to the candidate
    pool, not deployed without going through the existing confirmation
    gate elsewhere.
    """
    near_miss_row = {
        "instruction": "near-miss instruction",
        "temperature": 0.0,
        "top_p": 0.75,
        "frequency_penalty": 0.0,
        "test_pass_ratio": 5.0 / 6.0,
        "group_size": 6,
        "representative_problem_ids": ["lcb_1", "lcb_2", "lcb_3", "lcb_4", "lcb_5"],
    }
    allowed = {f"lcb_{i}" for i in range(1, 7)}

    hard_result = _successful_historical_candidates(
        [near_miss_row], allowed_problem_ids=allowed, difficulty="Hard"
    )
    assert hard_result, "a 5/6 near-miss should be admitted for Hard"
    assert hard_result[0]["candidate"]["instruction"] == "near-miss instruction"

    medium_result = _successful_historical_candidates(
        [near_miss_row], allowed_problem_ids=allowed, difficulty="Medium"
    )
    assert not medium_result, (
        "the relaxed near-miss bar must not apply to Medium/Easy -- those "
        "groups routinely produce real 1.0 candidates and don't need it"
    )

    default_result = _successful_historical_candidates(
        [near_miss_row], allowed_problem_ids=allowed
    )
    assert not default_result, (
        "with no difficulty passed at all, behavior must stay exactly as "
        "before (strict 0.999 bar)"
    )

    # A row with no known group-size denominator can't safely apply the
    # relaxed rule even under difficulty="Hard" -- falls back to strict.
    no_denom_row = dict(near_miss_row)
    del no_denom_row["group_size"]
    no_denom_result = _successful_historical_candidates(
        [no_denom_row], allowed_problem_ids=allowed, difficulty="Hard"
    )
    assert not no_denom_result, (
        "without a known group size, the relaxed bar must not apply -- "
        "can't judge 'missed at most 1' without knowing the total"
    )
