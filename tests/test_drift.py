"""PSI drift tests. Synthetic frames only; no project CSV files."""

import numpy as np
import pandas as pd

from src.drift import (
    build_drift_report,
    calculate_psi,
    find_most_drifted_feature,
)


def test_psi_is_near_zero_when_distributions_match():
    rng = np.random.default_rng(0)
    reference = rng.normal(loc=25.0, scale=5.0, size=600)
    psi = calculate_psi(reference, reference.copy(), num_bins=10)
    assert psi < 0.01


def test_psi_rises_when_the_distribution_shifts():
    rng = np.random.default_rng(1)
    reference = rng.normal(loc=25.0, scale=3.0, size=800)
    shifted = rng.normal(loc=40.0, scale=3.0, size=800)
    same = calculate_psi(reference, reference.copy(), num_bins=10)
    moved = calculate_psi(reference, shifted, num_bins=10)
    assert moved > same


def test_empty_series_returns_zero():
    assert calculate_psi(np.array([]), np.array([1.0, 2.0])) == 0.0


def test_find_most_drifted_feature_picks_the_largest_psi():
    feature, value = find_most_drifted_feature(
        {"pm25_today": 0.03, "temp_c": 3.6, "wind_kmph": 0.02}
    )
    assert feature == "temp_c"
    assert value == 3.6


def test_find_most_drifted_feature_on_empty_input():
    feature, value = find_most_drifted_feature({})
    assert feature == "none"
    assert value == 0.0


def test_build_drift_report_names_the_shifted_column():
    rng = np.random.default_rng(2)
    train_df = pd.DataFrame(
        {
            "pm25_today": rng.normal(40, 5, 400),
            "temp_c": rng.normal(30, 1, 400),
        }
    )
    later_df = pd.DataFrame(
        {
            "pm25_today": rng.normal(40, 5, 400),
            "temp_c": rng.normal(55, 1, 400),
        }
    )
    report = build_drift_report(
        train_df, later_df, ["pm25_today", "temp_c"], num_bins=10
    )
    assert report["most_drifted_feature"] == "temp_c"
    assert report["psi"]["temp_c"] > report["psi"]["pm25_today"]
