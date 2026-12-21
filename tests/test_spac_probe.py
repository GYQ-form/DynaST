import numpy as np
from scipy import sparse as sp

from dynast.cli.spac_probe import (
    assign_quantile_shells,
    classify_three_point_shape,
    quadratic_vertex,
    score_programs,
)


def test_classify_three_point_shape_covers_probe_categories():
    assert classify_three_point_shape([1.0, 2.0, 1.5]) == "nonmonotonic_peak"
    assert classify_three_point_shape([2.0, 1.0, 1.5]) == "nonmonotonic_valley"
    assert classify_three_point_shape([1.0, 1.5, 2.0]) == "monotonic_increase"
    assert classify_three_point_shape([2.0, 1.5, 1.0]) == "monotonic_decrease"
    assert classify_three_point_shape([1.0, 1.02, 0.99]) == "flat"
    assert classify_three_point_shape([1.0, np.nan, 2.0]) == "insufficient"


def test_quadratic_vertex_recovers_peak_day():
    days = np.array([4.0, 7.0, 10.0])
    values = -(days - 6.5) ** 2 + 10.0
    assert np.isclose(quadratic_vertex(days, values), 6.5)
    assert np.isnan(quadratic_vertex(days, [1.0, 2.0, 3.0]))


def test_quantile_shells_are_equal_count_and_depth_ordered():
    depth = np.array([0.8, 0.1, 0.4, 0.9, 0.3, 0.7])
    shell = assign_quantile_shells(depth, 3)
    assert np.bincount(shell).tolist() == [2, 2, 2]
    assert max(depth[shell == 0]) <= min(depth[shell == 1])
    assert max(depth[shell == 1]) <= min(depth[shell == 2])


def test_program_scores_use_slice_local_library_normalisation():
    # Rows have the same composition at 10x different depth, hence the same
    # score after normalize_total.  The missing marker is reported but ignored.
    counts = sp.csr_matrix([[10, 10, 0], [100, 100, 0]], dtype=float)
    programs = {"p": {"g1": 1.0, "g2": 1.0, "missing": 1.0}}
    scores, found = score_programs(counts, ["g1", "g2", "g3"], programs)
    assert np.isclose(scores["p"][0], scores["p"][1])
    assert found == {"p": ["g1", "g2"]}
