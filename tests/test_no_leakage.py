"""Tests that guard against the most common mistakes in financial ML:
look-ahead bias in features, overlapping train/test periods, and
misaligned backtest returns."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stockml.backtest import equal_weights, performance, ranking_weights, run_backtest  # noqa: E402
from stockml.data import load_prices  # noqa: E402
from stockml.features import FEATURES, build_panel, time_split  # noqa: E402
from stockml.models import date_folds  # noqa: E402

TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "KO", "NEE"]


@pytest.fixture(scope="module")
def prices():
    return load_prices(TICKERS, "2015-01-01", "2018-12-31", source="synthetic")


@pytest.fixture(scope="module")
def panel(prices):
    return build_panel(prices, horizon=5, vol_horizon=20)


def test_features_do_not_use_future_prices(prices, panel):
    cutoff = pd.Timestamp("2017-06-30")
    changed = prices.copy()
    future = changed.index.get_level_values("date") > cutoff
    # Make the future wildly different.
    changed.loc[future, ["open", "high", "low", "close"]] *= 3.0
    changed.loc[future, "volume"] *= 10.0

    changed_panel = build_panel(changed, horizon=5, vol_horizon=20)
    past = panel.index.get_level_values("date") <= cutoff
    original = panel.loc[past, FEATURES]
    after = changed_panel.loc[original.index, FEATURES]
    pd.testing.assert_frame_equal(original, after)


def test_targets_look_forward(prices, panel):
    close = prices["close"].xs("AAPL", level="ticker")
    rows = panel.xs("AAPL", level="ticker")
    date = rows.index[100]
    position = close.index.get_loc(date)
    expected = close.iloc[position + 5] / close.iloc[position] - 1
    assert rows.loc[date, "fwd_ret"] == pytest.approx(expected)
    assert rows.loc[date, "target_up"] == float(expected > 0)


def test_outperform_target_is_relative_to_same_day(panel):
    labelled = panel.dropna(subset=["target_outperform"])
    # Each day, the label splits stocks around that day's median forward return.
    for _, day in list(labelled.groupby(level="date"))[:50]:
        median = day["fwd_ret"].median()
        expected = (day["fwd_ret"] > median).astype(float)
        pd.testing.assert_series_equal(day["target_outperform"], expected,
                                       check_names=False)
    assert labelled["target_outperform"].mean() == pytest.approx(0.5, abs=0.05)


def test_time_split_is_ordered_with_embargo(panel):
    embargo = 20
    train, val, test = time_split(panel, "2016-12-31", "2017-12-31", embargo=embargo)
    all_dates = pd.DatetimeIndex(panel.index.get_level_values("date").unique()).sort_values()

    def dates(frame):
        return frame.index.get_level_values("date")

    assert dates(train).max() < dates(val).min()
    assert dates(val).max() < dates(test).min()
    gap = all_dates.get_loc(dates(val).min()) - all_dates.get_loc(dates(train).max()) - 1
    assert gap >= embargo


def test_date_folds_train_before_validation(panel):
    dates = panel.index.get_level_values("date")
    for train_idx, val_idx in date_folds(panel.index, n_splits=4, gap_days=20):
        assert dates[train_idx].max() < dates[val_idx].min()


def test_backtest_uses_next_day_returns(panel):
    # A perfect-foresight score must beat the benchmark; if returns were
    # misaligned by a day, the advantage would disappear.
    scores = panel["next_ret"].dropna()
    rows = panel.loc[scores.index]
    oracle = run_backtest(ranking_weights(scores, 0.3, 1), rows["next_ret"], cost_bps=0)
    bench = run_backtest(equal_weights(scores, 1), rows["next_ret"], cost_bps=0)
    assert performance(oracle)["CAGR"] > performance(bench)["CAGR"] + 0.5


def test_costs_reduce_returns(panel):
    scores = pd.Series(np.random.default_rng(0).random(len(panel)), index=panel.index)
    weights = ranking_weights(scores, 0.3, 5)
    free = run_backtest(weights, panel["next_ret"], cost_bps=0)
    costly = run_backtest(weights, panel["next_ret"], cost_bps=10)
    assert costly["net"].sum() < free["net"].sum()
