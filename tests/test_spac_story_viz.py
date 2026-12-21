import numpy as np
import pandas as pd

from dynast.scripts.spac_story_viz import PROGRAM_ORDER, build_order_matrix, normalize_series


def test_story_figure_b_covers_all_six_programs():
    assert len(PROGRAM_ORDER) == 6
    assert PROGRAM_ORDER[:3] == [
        "IFN_signaling", "ROS_oxidative_stress", "antigen_presentation"
    ]


def test_normalize_series_handles_range_constant_and_nan():
    assert np.allclose(normalize_series([2, 4, 6]), [0, 0.5, 1])
    assert np.allclose(normalize_series([3, 3]), [0.5, 0.5])
    out = normalize_series([1, np.nan, 3])
    assert np.allclose(out[[0, 2]], [0, 1]) and np.isnan(out[1])


def test_build_order_matrix_adds_reverse_probabilities():
    table = pd.DataFrame({
        "program_a": ["a", "a", "b"],
        "program_b": ["b", "c", "c"],
        "a_before_b_frequency": [0.8, 0.3, 0.6],
    })
    matrix = build_order_matrix(table, programs=["a", "b", "c"])
    assert np.allclose(np.diag(matrix), 0.5)
    assert np.isclose(matrix[0, 1], 0.8)
    assert np.isclose(matrix[1, 0], 0.2)
    assert np.allclose(matrix + matrix.T, 1.0)
