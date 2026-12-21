import numpy as np

from dynast.contrib.spac_seq import (
    earliest_global_max,
    threshold_activation_intervals,
    threshold_activation_summary,
)


def test_earliest_global_max_uses_earliest_exact_tie():
    peak, tied = earliest_global_max([4, 5, 6], [1, 3, 3])
    assert peak == 5
    assert tied == 2


def test_earliest_global_max_ignores_nonfinite_pairs_and_sorts_time():
    peak, tied = earliest_global_max([6, np.nan, 4, 5], [7, 9, np.nan, 7])
    assert peak == 5
    assert tied == 2


def test_earliest_global_max_does_not_promote_near_maximum_to_tie():
    peak, tied = earliest_global_max([4, 5], [1 - 1e-12, 1])
    assert peak == 5
    assert tied == 1


def test_earliest_global_max_handles_all_missing_values():
    peak, tied = earliest_global_max([4, 5], [np.nan, np.inf])
    assert np.isnan(peak)
    assert tied == 0


def test_threshold_activation_intervals_interpolates_crossings():
    intervals = threshold_activation_intervals([0, 1, 2, 3], [0, 2, 0, 2], 1)
    assert intervals == [(0.5, 1.5), (2.5, 3.0)]


def test_threshold_activation_summary_merges_adjacent_pieces_and_marks_boundaries():
    summary = threshold_activation_summary([0, 1, 2], [2, 2, 0], 1)
    assert summary["active_duration_day"] == 1.5
    assert summary["n_active_segments"] == 1
    assert summary["longest_segment_day"] == 1.5
    assert summary["first_active_day"] == 0.0
    assert summary["last_active_day"] == 1.5
    assert summary["active_at_start"] is True
    assert summary["active_at_end"] is False


def test_threshold_activation_summary_handles_nan_and_no_active_interval():
    summary = threshold_activation_summary([0, 1, 2], [np.nan, 0, 0], 1)
    assert summary["active_duration_day"] == 0.0
    assert summary["n_active_segments"] == 0
    assert np.isnan(summary["first_active_day"])
    assert threshold_activation_intervals([0, 1, 2], [2, np.nan, 2], 1) == []
