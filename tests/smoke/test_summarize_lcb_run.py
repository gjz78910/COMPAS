import json

import pytest

from scripts.summarize_lcb_run import metrics, validation


def test_validation_counts_only_real_held_out_comparisons(tmp_path):
    row = dict(stage="decision_after_eval", gate_problem_results=[{}],
               mini_new_solved=2, mini_parent_solved=1, gate_new_solved=1,
               gate_parent_solved=1, accepted=False)
    rows = [row, dict(row, accepted=True), dict(row, gate_problem_results=[]),
            dict(row, mini_new_solved=1), dict(row, gate_new_solved=2), {"stage": "proposal"}]
    (tmp_path / "phase2_joint_rounds_easy.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    assert validation([tmp_path]) == dict(searches=1, minibatch_gains=3,
                                         rejected_without_additional_solve=1)
    with pytest.raises(ValueError, match="Overlapping"):
        validation([tmp_path, tmp_path])


def test_control_metrics(tmp_path):
    path = tmp_path / "lcb_results.json"
    node = dict(metadata=dict(base_model_id="deepseek-v4-flash"),
                offline_cost_usd=2, online_time_s=1800, offline_time_s=1800,
                test_results=[dict(pass_at_1=0.5, tokens=0)])
    path.write_text(json.dumps(dict(compas=node)))
    assert metrics(path) == dict(tasks=1, pass_pct=50, ci95_low_pct=50,
                                 ci95_high_pct=50, cost_usd=2, runtime_hours=1)


def test_public_settings_match_all_manifest_records():
    import csv
    from scripts.list_settings import configurations, DEFAULT_MANIFEST
    with (DEFAULT_MANIFEST.parents[1] / "final_settings.csv").open() as handle:
        rows = csv.reader(handle)
        next(rows)
        assert list(rows) == [list(map(str, row)) for row in configurations()]


def test_repository_examples_match_runner_and_router_pool():
    import shlex
    from pathlib import Path
    from scripts.run_agent_compas import build_parser
    commands = (Path(__file__).resolve().parents[2] / "README.md").read_text().replace("\\\n", " ")
    parsed = [build_parser().parse_args(shlex.split(line)[3:])
              for line in commands.splitlines() if line.startswith("python -m scripts.run_agent_compas ")]
    assert len(parsed) == 6
    assert all(args.default_sampling_id == "t1.0_p1.0_f0.0" for args in parsed)
    assert [args.model_pool for args in parsed if args.run == "routellm"] == [
        "deepseek-v4-flash,deepseek-v4-pro"]
