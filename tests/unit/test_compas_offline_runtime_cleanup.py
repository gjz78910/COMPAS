from src.data import CodeProblem
from src.compas_offline_core import (
    GroupSpec,
    allocate_weighted_tokens,
    build_model_probe_groups,
)


def test_allocate_weighted_tokens_preserves_sum_and_bias():
    groups = [
        GroupSpec(group_id="difficulty_Easy", difficulty="Easy", problems=[]),
        GroupSpec(group_id="difficulty_Medium", difficulty="Medium", problems=[]),
        GroupSpec(group_id="difficulty_Hard", difficulty="Hard", problems=[]),
    ]
    out = allocate_weighted_tokens(60, groups)
    assert sum(out.values()) == 60
    assert out["difficulty_Hard"] >= out["difficulty_Medium"] >= out["difficulty_Easy"]


def test_build_model_probe_groups_returns_easy_medium_hard():
    problems = [
        CodeProblem("p1", "livecodebench", "v5", "q", "sig", "f", "t", difficulty="Easy"),
        CodeProblem("p2", "livecodebench", "v5", "q", "sig", "f", "t", difficulty="Hard"),
        CodeProblem("p3", "livecodebench", "v5", "q", "sig", "f", "t", difficulty="Medium"),
    ]
    groups = build_model_probe_groups(problems)
    assert [g.difficulty for g in groups] == ["Easy", "Medium", "Hard"]
    assert sum(len(g.problems) for g in groups) == 3
