"""Feature engineering and chronological splitting.

Rule: a feature on date t may only use information available at the close
of day t. Targets look forward and are therefore never used as features.
"""

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "vol_20", "vol_60", "vol_ratio",
    "ma_gap_20", "ma_gap_50", "rsi_14",
    "range_20", "volume_z_20",
    "rel_ret_20", "mkt_ret_20", "mkt_vol_20",
]


def _rsi(close, window=14):
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def _ticker_features(prices, horizon, vol_horizon):
    close = prices["close"]
    log_ret = np.log(close).diff()
    out = pd.DataFrame(index=prices.index)

    for window in (1, 5, 20, 60):
        out[f"ret_{window}"] = close.pct_change(window)
    out["vol_20"] = log_ret.rolling(20).std() * np.sqrt(252)
    out["vol_60"] = log_ret.rolling(60).std() * np.sqrt(252)
    out["vol_ratio"] = out["vol_20"] / out["vol_60"]
    out["ma_gap_20"] = close / close.rolling(20).mean() - 1
    out["ma_gap_50"] = close / close.rolling(50).mean() - 1
    out["rsi_14"] = _rsi(close)
    out["range_20"] = ((prices["high"] - prices["low"]) / close).rolling(20).mean()
    log_volume = np.log(prices["volume"].replace(0, np.nan))
    out["volume_z_20"] = (
        (log_volume - log_volume.rolling(20).mean()) / log_volume.rolling(20).std()
    )
    out["log_ret_1"] = log_ret  # helper for the market features below

    # Targets (forward-looking).
    out["fwd_ret"] = close.shift(-horizon) / close - 1
    out["target_up"] = (out["fwd_ret"] > 0).astype(float)
    out.loc[out["fwd_ret"].isna(), "target_up"] = np.nan
    # Realised volatility over days t+1 ... t+vol_horizon.
    future_vol = log_ret.rolling(vol_horizon).std().shift(-vol_horizon)
    out["fwd_vol"] = future_vol * np.sqrt(252)
    # Next-day return, used only by the backtest.
    out["next_ret"] = close.shift(-1) / close - 1
    return out


def build_panel(prices, horizon=5, vol_horizon=20):
    """Return a (date, ticker) panel with features and targets."""
    panel = prices.groupby(level="ticker", group_keys=False).apply(
        lambda frame: _ticker_features(frame, horizon, vol_horizon)
    )
    panel = panel.sort_index()

    # Cross-sectional market features use only stocks on the same date.
    by_date = panel.groupby(level="date")
    panel["mkt_ret_20"] = by_date["ret_20"].transform("mean")
    panel["rel_ret_20"] = panel["ret_20"] - panel["mkt_ret_20"]
    market_daily = by_date["log_ret_1"].mean()
    market_vol = market_daily.rolling(20).std() * np.sqrt(252)
    panel["mkt_vol_20"] = market_vol.reindex(
        panel.index.get_level_values("date")
    ).to_numpy()

    # Cross-sectional target: does the stock beat the median stock over the
    # next `horizon` days? Market-wide moves cancel out, so a model must
    # learn differences between stocks rather than the market's direction.
    median_fwd = by_date["fwd_ret"].transform("median")
    panel["target_outperform"] = (panel["fwd_ret"] > median_fwd).astype(float)
    panel.loc[panel["fwd_ret"].isna(), "target_outperform"] = np.nan

    panel = panel.drop(columns="log_ret_1")
    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel.dropna(subset=FEATURES)


def time_split(panel, train_end, val_end, embargo=5):
    """Split the panel by date into train / validation / test.

    The last `embargo` trading days of train and validation are removed,
    because their forward-looking targets overlap the next period.
    """
    dates = panel.index.get_level_values("date")
    unique = pd.DatetimeIndex(dates.unique()).sort_values()
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)

    train_dates = unique[unique <= train_end]
    val_dates = unique[(unique > train_end) & (unique <= val_end)]
    test_dates = unique[unique > val_end]
    if embargo:
        train_dates = train_dates[:-embargo]
        val_dates = val_dates[:-embargo]

    return (
        panel[dates.isin(train_dates)],
        panel[dates.isin(val_dates)],
        panel[dates.isin(test_dates)],
    )
