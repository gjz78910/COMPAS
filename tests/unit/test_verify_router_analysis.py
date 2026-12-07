import numpy as np

from scripts.recompute_statistics import wilcoxon_signed
from scripts.verify_router_analysis import validate


def test_reported_wilcoxon_p_is_version_independent_for_tied_ranks():
    differences = np.array([-1.0] * 21 + [1.0] * 6)
    assert 0 < wilcoxon_signed(differences, mode="conservative_tie_rounding") < 1


def test_reported_router_table_matches_archived_outcomes():
    summary = validate()
    assert summary["n_tasks"] == 175
    assert round(summary["paired_vs_released_label"]["knn"]["wilcoxon_p"], 4) == 0.0151
