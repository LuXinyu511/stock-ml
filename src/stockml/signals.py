"""Fit the final models once and produce per-ticker signals for the app."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression

from .features import FEATURES, time_split
from .models import vol_design


def fit_signal_models(panel, train_end, val_end, embargo=20, random_state=42):
    """Fit on train + validation; the test period stays out of sample."""
    train, val, _ = time_split(panel, train_end, val_end, embargo=embargo)
    fit_data = pd.concat([train, val])

    # The ranking model (target: beat the median stock over 5 days).
    labelled = fit_data.dropna(subset=["target_outperform"])
    direction = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=500,
        l2_regularization=1.0, random_state=random_state,
    ).fit(labelled[FEATURES], labelled["target_outperform"].astype(int))

    vol_rows = fit_data.dropna(subset=["fwd_vol"])
    volatility = LinearRegression().fit(
        vol_design(vol_rows), np.log(vol_rows["fwd_vol"].clip(lower=1e-6))
    )
    return direction, volatility


def ticker_signals(panel, ticker, direction, volatility):
    rows = panel.xs(ticker, level="ticker")
    return pd.DataFrame({
        "P(beat median, next 5 days)": direction.predict_proba(rows[FEATURES])[:, 1],
        "Predicted 20-day vol": np.exp(volatility.predict(vol_design(rows))),
        "Current 20-day vol": rows["vol_20"],
        "Realised next 20-day vol": rows["fwd_vol"],
    }, index=rows.index)
