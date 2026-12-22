"""Exact linear-crossing interval solver for half-amplitude active persistence clocks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PRIMARY_CELL_RUN = "cell_niche10_zinb_s20260810"


def earliest_global_max(time: np.ndarray, values: np.ndarray) -> tuple[float, int]:
    """Return the earliest timestamp attaining the global trajectory maximum and its tie count.

    Parameters
    ----------
    time : numpy.ndarray
        1D array of developmental timestamps (e.g., days post T-cell transfer).
    values : numpy.ndarray
        1D array of trajectory scores evaluated at ``time``.

    Returns
    -------
    peak_time : float
        Earliest timestamp achieving ``max(values)`` (``NaN`` if no finite entries exist).
    tie_count : int
        Number of grid points tied at the global maximum.
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(time) & np.isfinite(values)
    time, values = time[valid], values[valid]
    if not len(values):
        return np.nan, 0
    order = np.argsort(time)
    time, values = time[order], values[order]
    maximum = float(np.max(values))
    tied = np.flatnonzero(values == maximum)
    return float(time[tied[0]]), int(len(tied))


def threshold_activation_intervals(
    time: np.ndarray, values: np.ndarray, threshold: float
) -> list[tuple[float, float]]:
    """Compute exact contiguous time intervals where a 1D curve equals or exceeds ``threshold``.

    Uses linear interpolation at threshold crossings so active persistence durations vary
    continuously rather than snapping to discrete grid steps.

    Parameters
    ----------
    time : Sequence[float] or numpy.ndarray
        Strictly increasing 1D array of evaluation timestamps of shape ``(T,)``.
    values : Sequence[float] or numpy.ndarray
        1D trajectory values evaluated at ``time`` of shape ``(T,)``.
    threshold : float
        Activation threshold above which the trajectory is considered active (typically ``0.5``).

    Returns
    -------
    list[tuple[float, float]]
        Ordered list of ``(t_start, t_end)`` active persistence intervals.
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    valid_time = np.isfinite(time)
    time, values = time[valid_time], values[valid_time]
    if len(time) < 2 or not np.isfinite(threshold):
        return []
    order = np.argsort(time)
    time, values = time[order], values[order]
    pieces: list[tuple[float, float]] = []
    for left_t, right_t, left_v, right_v in zip(
        time[:-1], time[1:], values[:-1], values[1:]
    ):
        if right_t <= left_t or not (np.isfinite(left_v) and np.isfinite(right_v)):
            continue
        left_active = left_v >= threshold
        right_active = right_v >= threshold
        if left_active and right_active:
            pieces.append((float(left_t), float(right_t)))
        elif left_active != right_active and right_v != left_v:
            crossing = left_t + (threshold - left_v) * (right_t - left_t) / (right_v - left_v)
            if left_active:
                pieces.append((float(left_t), float(crossing)))
            else:
                pieces.append((float(crossing), float(right_t)))

    intervals: list[tuple[float, float]] = []
    for start, end in pieces:
        if end - start <= 1e-12:
            continue
        if intervals and start <= intervals[-1][1] + 1e-12:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
        else:
            intervals.append((start, end))
    return intervals


def threshold_activation_summary(
    time: np.ndarray, values: np.ndarray, threshold: float
) -> dict[str, float | int | bool]:
    """Summarize contiguous threshold-activation intervals, total active duration, and onset/offset times.

    Parameters
    ----------
    time : Sequence[float] or numpy.ndarray
        Strictly increasing 1D array of evaluation timestamps of shape ``(T,)``.
    values : Sequence[float] or numpy.ndarray
        1D trajectory values evaluated at ``time`` of shape ``(T,)``.
    threshold : float
        Activation threshold defining active persistence windows.

    Returns
    -------
    dict[str, Any]
        Dictionary summarizing active intervals, total active duration, number of
        active bouts, first onset timestamp, and final offset timestamp.
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    finite_pairs = np.isfinite(time) & np.isfinite(values)
    if not finite_pairs.any() or not np.isfinite(threshold):
        return {
            "active_duration_day": 0.0,
            "n_active_segments": 0,
            "longest_segment_day": 0.0,
            "first_active_day": np.nan,
            "last_active_day": np.nan,
            "active_at_start": False,
            "active_at_end": False,
        }
    finite_time = time[finite_pairs]
    finite_values = values[finite_pairs]
    finite_order = np.argsort(finite_time)
    finite_time, finite_values = finite_time[finite_order], finite_values[finite_order]
    intervals = threshold_activation_intervals(time, values, threshold)
    lengths = [end - start for start, end in intervals]
    return {
        "active_duration_day": float(sum(lengths)),
        "n_active_segments": int(len(intervals)),
        "longest_segment_day": float(max(lengths, default=0.0)),
        "first_active_day": float(intervals[0][0]) if intervals else np.nan,
        "last_active_day": float(intervals[-1][1]) if intervals else np.nan,
        "active_at_start": bool(finite_values[0] >= threshold),
        "active_at_end": bool(finite_values[-1] >= threshold),
    }


def load_primary_cell_curves(base: Path) -> pd.DataFrame:
    """Load the main post-aggregate cell checkpoint's per-niche dense curves."""
    path = (base / "dense_screen" / "runs" / PRIMARY_CELL_RUN /
            "dense_domain_program_scores.csv")
    frame = pd.read_csv(path)
    frame = frame[frame.domain.between(0, 11)].copy()
    if set(frame.state_mode.astype(str)) != {"cell"}:
        raise ValueError(f"Expected state_mode=cell in {path}")
    frame["day"] = 4.0 + 6.0 * frame.time.astype(float)
    return frame.sort_values(["domain", "program", "day"])


__all__ = [
    "PRIMARY_CELL_RUN",
    "earliest_global_max",
    "load_primary_cell_curves",
    "threshold_activation_intervals",
    "threshold_activation_summary",
]
