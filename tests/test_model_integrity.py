"""Checks behave as intended on simulated data with known properties."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from validation import IntegrityError, assert_deployable, run_integrity_checks
from validation.model_integrity import (check_duplicate_timestamps, check_naive_baseline,
                                        check_single_feature_dominance, check_target_bounds,
                                        check_temporal_split)
from validation.nyse_data import next_day_frame


def random_walk_prices(n=1500, seed=0):
    """Daily OHLC prices following a random walk: tomorrow is unpredictable from today."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    open_ = close + rng.normal(0, 0.5, n)
    high = np.maximum(open_, close) + rng.uniform(0, 1, n)
    low = np.minimum(open_, close) - rng.uniform(0, 1, n)
    return pd.DataFrame({"symbol": "SIM", "date": pd.bdate_range("2010-01-01", periods=n),
                         "open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.integers(1_000, 10_000, n).astype(float)})


@pytest.fixture
def prices():
    return random_walk_prices()


def test_same_day_setup_is_flagged(prices):
    X, y = prices[["open", "low", "high", "volume"]], prices["close"].to_numpy()
    report = run_integrity_checks(LinearRegression(), X, y, prices["date"].to_numpy())
    assert "target bounds" in {r.name for r in report.failed()}
    assert "single-feature dominance" in {r.name for r in report.warnings()}
    with pytest.raises(IntegrityError):
        assert_deployable(report)


def test_bounds_check_names_high_and_low(prices):
    result = check_target_bounds(prices[["open", "low", "high", "volume"]], prices["close"])
    assert not result.passed
    assert list(result.values["pairs"]) == ["low / high"]  # volume is on another scale: not flagged


def test_duplicate_timestamps_flagged(prices):
    # mimic joining one row of fundamentals per year onto every price row
    dup = pd.concat([prices] * 4, ignore_index=True)
    assert not check_duplicate_timestamps(dup["date"]).passed
    assert check_duplicate_timestamps(prices["date"]).passed


def test_random_walk_cannot_beat_persistence(prices):
    X, y, order, base = next_day_frame(prices, "SIM")
    result = check_naive_baseline(LinearRegression(), X, y, order, base)
    assert not result.passed  # no real skill exists, so the model must not be passed
    assert abs(result.values["skill"]) < 0.05


def test_genuine_signal_passes():
    rng = np.random.default_rng(1)
    n = 2000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    y = 2 * X["a"] - X["b"] + 0.5 * X["c"] + rng.normal(0, 1, n)
    report = run_integrity_checks(LinearRegression(), X, y.to_numpy(), np.arange(n))
    assert report.passed, str(report)
    assert_deployable(report)


def test_single_feature_dominance_passes_with_noise():
    rng = np.random.default_rng(2)
    x = rng.normal(size=500)
    assert check_single_feature_dominance(pd.DataFrame({"x": x}), x + rng.normal(0, 1, 500)).passed


def test_temporal_split_flags_interpolation():
    # a trending series with a level feature: random split interpolates, chronological must extrapolate
    rng = np.random.default_rng(3)
    t = np.arange(2000)
    X = pd.DataFrame({"t_sq": (t / 100.0) ** 2})
    y = np.sin(t / 50.0) * 10 + t / 10 + rng.normal(0, 0.1, len(t))
    from sklearn.ensemble import RandomForestRegressor
    assert not check_temporal_split(RandomForestRegressor(n_estimators=50, random_state=0), X, y, t).passed


def test_rising_prices_not_mistaken_for_poor_generalisation():
    # a random walk whose daily moves scale with the price level (as real shares do)
    rng = np.random.default_rng(4)
    close = 20 * np.exp(np.cumsum(rng.normal(0.0008, 0.015, 1500)))
    prices = pd.DataFrame({"symbol": "SIM", "date": pd.bdate_range("2010-01-01", periods=1500),
                           "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                           "volume": np.full(1500, 1e7)})
    from validation.model_integrity import check_generalisation_gap
    X, y, order, base = next_day_frame(prices, "SIM")
    assert not check_generalisation_gap(LinearRegression(), X, y, order).passed   # dollar MAE drifts
    assert check_generalisation_gap(LinearRegression(), X, y, order, baseline=base).passed  # relative does not
