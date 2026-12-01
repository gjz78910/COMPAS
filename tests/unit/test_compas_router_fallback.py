import numpy as np

from src.compas_router import COMPASRouter


def test_route_uses_global_fallback_when_group_and_difficulty_fronts_empty():
    # allow_global_cross_group_fallback now defaults to False and isn't a
    # constructor param — it was deliberately hardcoded off (see the comment
    # in COMPASRouter.__init__): cross-group borrowing regressed badly (e.g.
    # an Easy-tuned config applied to Hard problems) and silently made COMPAS
    # lose to Default. Opt in directly, as the class docstring instructs, to
    # test that the mechanism itself still works when explicitly enabled.
    router = COMPASRouter(k=1, tau=0.3)
    router.allow_global_cross_group_fallback = True
    train_embeddings = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float)
    train_groups = ["g1", "g2"]
    train_difficulties = ["Easy", "Easy"]
    pareto_fronts = {
        "g1": [],
        "g2": [{"config_id": "c1", "pass_at_1": 0.5, "cost": 100.0}],
    }
    router.fit(train_embeddings, train_groups, train_difficulties, pareto_fronts)

    decision = router.route(np.array([0.0, 0.0], dtype=float))

    assert decision.method == "global_fallback"
    assert decision.selected_group_id == "global_fallback"
    assert decision.selected_config_id == "c1"


def test_route_with_selection_pass_and_cost():
    router = COMPASRouter(k=1, tau=0.0)
    train_embeddings = np.array([[0.0, 0.0]], dtype=float)
    train_groups = ["cluster_0_difficulty_Easy"]
    train_difficulties = ["Easy"]
    pareto_fronts = {
        "cluster_0_difficulty_Easy": [
            {"config_id": "c_high_pass", "pass_at_1": 0.8, "cost": 1000.0},
            {"config_id": "c_low_cost", "pass_at_1": 0.6, "cost": 100.0},
        ]
    }
    router.fit(train_embeddings, train_groups, train_difficulties, pareto_fronts)

    d_pass = router.route_with_selection(np.array([0.0, 0.0], dtype=float), selection="pass")
    d_cost = router.route_with_selection(np.array([0.0, 0.0], dtype=float), selection="cost")

    assert d_pass.selected_config_id == "c_high_pass"
    assert d_cost.selected_config_id == "c_low_cost"


def test_route_restricts_neighbors_by_known_test_type():
    router = COMPASRouter(k=3, tau=0.0)
    train_embeddings = np.array([[0.0, 0.0], [0.01, 0.0], [10.0, 0.0]], dtype=float)
    train_groups = [
        "difficulty_Easy__type_stdin",
        "difficulty_Easy__type_functional",
        "difficulty_Easy__type_functional",
    ]
    train_difficulties = ["Easy", "Easy", "Easy"]
    train_test_types = ["stdin", "functional", "functional"]
    pareto_fronts = {
        "difficulty_Easy__type_stdin": [
            {"config_id": "stdin_cfg", "pass_at_1": 0.4, "cost": 50.0},
        ],
        "difficulty_Easy__type_functional": [
            {"config_id": "func_cfg", "pass_at_1": 0.7, "cost": 80.0},
        ],
    }
    router.fit(
        train_embeddings,
        train_groups,
        train_difficulties,
        pareto_fronts,
        train_test_types=train_test_types,
    )

    decision = router.route_with_selection(
        np.array([0.0, 0.0], dtype=float),
        selection="pass",
        known_test_type="functional",
    )

    assert decision.selected_config_id == "func_cfg"
    assert decision.selected_group_id == "difficulty_Easy__type_functional"


def test_route_uses_typed_fallback_front_when_confidence_is_low():
    router = COMPASRouter(k=2, tau=0.9)
    train_embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=float)
    train_groups = [
        "group_a_difficulty_Easy__type_functional",
        "group_b_difficulty_Easy__type_functional",
    ]
    train_difficulties = ["Easy", "Easy"]
    train_test_types = ["functional", "functional"]
    pareto_fronts = {
        "group_a_difficulty_Easy__type_functional": [],
        "group_b_difficulty_Easy__type_functional": [
            {"config_id": "func_cfg", "pass_at_1": 0.7, "cost": 100.0},
        ],
    }
    router.fit(
        train_embeddings,
        train_groups,
        train_difficulties,
        pareto_fronts,
        train_test_types=train_test_types,
    )

    decision = router.route_with_selection(
        np.array([1.0, 1.0], dtype=float),
        selection="pass",
        known_test_type="functional",
    )

    assert decision.method == "difficulty_fallback"
    assert decision.selected_group_id == "difficulty_Easy__type_functional"
    assert decision.selected_config_id == "func_cfg"
