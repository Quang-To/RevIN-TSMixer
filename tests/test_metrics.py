import numpy as np

from src.utils.metrics import calibration_coverage


def test_calibration_coverage_reports_quantiles_intervals_and_mean_widths():
    quantiles = np.array([
        [0, 1, 2, 3, 4, 5, 6],
        [0, 1, 2, 3, 4, 5, 6],
        [0, 1, 2, 3, 4, 5, 6],
    ], dtype=float)
    actual = np.array([2, 3, 6], dtype=float)

    metrics = calibration_coverage(quantiles, actual)

    assert metrics["coverage_P25"] == 1 / 3
    assert metrics["interval_coverage_P5_P95"] == 1.0
    assert metrics["interval_coverage_P10_P90"] == 2 / 3
    assert metrics["interval_coverage_P25_P75"] == 2 / 3
    assert metrics["mean_interval_width_P5_P95"] == 6.0
    assert metrics["mean_interval_width_P10_P90"] == 4.0
    assert metrics["mean_interval_width_P25_P75"] == 2.0


def test_interval_coverage_includes_observations_on_both_bounds():
    quantiles = np.array([[0, 1, 2, 3, 4, 5, 6]], dtype=float)
    actual = np.array([2], dtype=float)

    metrics = calibration_coverage(quantiles, actual)

    assert metrics["interval_coverage_P25_P75"] == 1.0
