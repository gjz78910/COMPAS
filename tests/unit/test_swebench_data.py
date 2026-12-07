from src.swebench_data import (
    _normalize_swebench_difficulty,
    load_swebench_problem_pool,
    load_swebench_tasks,
)


def test_normalize_swebench_verified_difficulty_labels():
    assert _normalize_swebench_difficulty("<15 min fix") == "Easy"
    assert _normalize_swebench_difficulty("15 min - 1 hour") == "Medium"
    assert _normalize_swebench_difficulty("1-4 hours") == "Hard"
    assert _normalize_swebench_difficulty(">4 hours") == "Hard"


def test_missing_swebench_difficulty_defaults_to_medium():
    assert _normalize_swebench_difficulty(None) == "Medium"


def test_load_swebench_problem_pool_excludes_held_out_ids(monkeypatch):
    rows = [
        {"instance_id": "p1", "problem_statement": "a", "repo": "r", "base_commit": "c"},
        {"instance_id": "p2", "problem_statement": "bb", "repo": "r", "base_commit": "c"},
        {"instance_id": "p3", "problem_statement": "ccc", "repo": "r", "base_commit": "c"},
    ]

    def fake_load_dataset(dataset_name, split):
        assert dataset_name == "ds"
        assert split == "test"
        return rows

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)

    pool = load_swebench_problem_pool(
        "ds",
        "test",
        n=2,
        sample_mode="easy",
        exclude_ids=["p1"],
    )

    assert [problem.problem_id for problem in pool] == ["p2", "p3"]


def test_verified_mini_loads_difficulty_from_full_verified(monkeypatch):
    calls = []

    def fake_load_dataset(dataset_name, split):
        calls.append((dataset_name, split))
        if dataset_name == "MariusHobbhahn/swe-bench-verified-mini":
            return [
                {"instance_id": "p1", "problem_statement": "a", "repo": "r", "base_commit": "c"},
                {"instance_id": "p2", "problem_statement": "bb", "repo": "r", "base_commit": "c"},
            ]
        if dataset_name == "princeton-nlp/SWE-bench_Verified":
            return [
                {"instance_id": "p1", "difficulty": "<15 min fix"},
                {"instance_id": "p2", "difficulty": "1-4 hours"},
            ]
        raise AssertionError(dataset_name)

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)

    train, test = load_swebench_tasks(
        "MariusHobbhahn/swe-bench-verified-mini",
        "test",
        n_train=1,
        n_test=1,
        sample_mode="easy",
    )

    assert train[0].difficulty == "Easy"
    assert test[0].difficulty == "Hard"
    assert calls == [
        ("MariusHobbhahn/swe-bench-verified-mini", "test"),
        ("princeton-nlp/SWE-bench_Verified", "test"),
    ]
