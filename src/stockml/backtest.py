"""A simple, transparent long-only backtest.

Every `rebalance_every` trading days, the strategy buys the `top_frac` of
stocks with the highest predicted probability of rising, equally weighted,
and holds them until the next rebalance. Weights decided at the close of
day t earn the return from t to t+1, so no future information is used.
Transaction costs are charged on turnover.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ranking_weights(scores, top_frac=0.3, rebalance_every=5):
    """scores: Series indexed by (date, ticker). Returns a date x ticker
    weight matrix."""
    table = scores.unstack("ticker")
    dates = table.index
    rebalance_dates = dates[::rebalance_every]

    weights = pd.DataFrame(np.nan, index=dates, columns=table.columns)
    for date in rebalance_dates:
        row = table.loc[date].dropna()
        if row.empty:
            continue
        n_pick = max(1, int(round(top_frac * len(row))))
        picks = row.nlargest(n_pick).index
        weights.loc[date] = 0.0
        weights.loc[date, picks] = 1.0 / n_pick
    return weights.ffill().fillna(0.0)


def equal_weights(scores, rebalance_every=5):
    table = scores.unstack("ticker").notna().astype(float)
    weights = table.div(table.sum(axis=1), axis=0)
    rebalance = pd.Series(False, index=weights.index)
    rebalance.iloc[::rebalance_every] = True
    weights[~rebalance.to_numpy()] = np.nan
    return weights.ffill().fillna(0.0)


def run_backtest(weights, next_returns, cost_bps=10.0):
    """Return daily net returns, gross returns and turnover."""
    next_ret = next_returns.unstack("ticker").reindex_like(weights).fillna(0.0)
    gross = (weights * next_ret).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum()
    cost = turnover * cost_bps / 10_000
    return pd.DataFrame({"gross": gross, "net": gross - cost, "turnover": turnover})


def performance(daily, column="net"):
    """Summary statistics. Sharpe uses a zero risk-free rate."""
    returns = daily[column]
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)
    drawdown = equity / equity.cummax() - 1
    return {
        "Total return": equity.iloc[-1] - 1,
        "CAGR": equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan,
        "Annual volatility": ann_vol,
        "Sharpe (rf = 0)": returns.mean() * TRADING_DAYS / ann_vol if ann_vol > 0 else np.nan,
        "Max drawdown": drawdown.min(),
        "Annual turnover": daily["turnover"].sum() / years if years > 0 else np.nan,
    }


def compare_strategies(test_panel, model_scores, cost_bps=10.0, top_frac=0.3,
                       rebalance_every=5, random_state=42):
    """Model strategies vs an equal-weight benchmark vs a random ranking.

    model_scores: {strategy name: Series of scores indexed by (date, ticker)}.
    The random ranking is a sanity check: it should not beat the
    benchmark. If it does, the backtest has a bug.
    """
    next_ret = test_panel["next_ret"]
    index = next(iter(model_scores.values())).index
    rng = np.random.default_rng(random_state)
    random_scores = pd.Series(rng.random(len(index)), index=index)

    runs = {name: ranking_weights(scores, top_frac, rebalance_every)
            for name, scores in model_scores.items()}
    runs["Equal-weight benchmark"] = equal_weights(random_scores, rebalance_every)
    runs[f"Random top {top_frac:.0%} (sanity check)"] = ranking_weights(
        random_scores, top_frac, rebalance_every
    )
    daily = {name: run_backtest(w, next_ret, cost_bps) for name, w in runs.items()}
    table = pd.DataFrame({name: performance(d) for name, d in daily.items()}).T
    table.index.name = "Strategy"
    equity = pd.DataFrame({name: (1 + d["net"]).cumprod() for name, d in daily.items()})
    return table, equity
