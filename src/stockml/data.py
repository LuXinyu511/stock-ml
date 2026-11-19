"""Download, cache and clean daily price data.

All functions return a "long" DataFrame indexed by (date, ticker) with
columns open, high, low, close, volume. Prices are split- and
dividend-adjusted, so returns computed from `close` are total returns.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import UNIVERSE

PRICE_COLS = ["open", "high", "low", "close", "volume"]


def load_prices(tickers, start, end, source="yfinance", cache_dir="data",
                refresh=False):
    """Load prices for `tickers` between `start` and `end`.

    source="yfinance"  downloads from Yahoo Finance and caches each ticker as CSV.
    source="synthetic" generates simulated prices (offline demo and tests).
    """
    if source == "synthetic":
        return clean_prices(synthetic_prices(tickers, start, end))
    if source != "yfinance":
        raise ValueError("source must be 'yfinance' or 'synthetic'")

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    frames, missing = [], []
    for ticker in tickers:
        path = cache / f"{ticker}.csv"
        if path.exists() and not refresh:
            frames.append(pd.read_csv(path, parse_dates=["date"]))
        else:
            missing.append(ticker)

    if missing:
        downloaded = _download_yfinance(missing, start, end)
        for ticker, frame in downloaded.items():
            frame.to_csv(cache / f"{ticker}.csv", index=False)
            frames.append(frame)

    if not frames:
        raise RuntimeError("No price data could be loaded.")

    prices = pd.concat(frames, ignore_index=True)
    prices = prices[(prices["date"] >= start) & (prices["date"] <= end)]
    return clean_prices(prices.set_index(["date", "ticker"]))


def _download_yfinance(tickers, start, end, pause=0.5, retries=3):
    """Download one ticker at a time, with a short pause and retries, so
    that Yahoo Finance is less likely to rate-limit large universes."""
    import time

    try:
        import yfinance as yf
    except ImportError as error:
        raise ImportError(
            "yfinance is not installed. Run `pip install yfinance`, "
            "or use --source synthetic for an offline demo."
        ) from error

    result = {}
    for number, ticker in enumerate(tickers, start=1):
        frame = None
        for attempt in range(retries):
            try:
                frame = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
                break
            except Exception as error:
                wait = 10 * (attempt + 1)
                print(f"[data] {ticker}: {error}; retrying in {wait}s")
                time.sleep(wait)
        if frame is None or frame.empty:
            print(f"[data] {number}/{len(tickers)} {ticker}: no data, skipped")
            continue
        frame = frame.rename(columns=str.lower)[PRICE_COLS]
        frame.index = pd.to_datetime(frame.index).tz_localize(None)
        frame.index.name = "date"
        frame = frame.reset_index()
        frame["ticker"] = ticker
        result[ticker] = frame[["date", "ticker"] + PRICE_COLS]
        print(f"[data] {number}/{len(tickers)} {ticker}: {len(frame)} rows")
        time.sleep(pause)
    return result


def clean_prices(prices):
    """Drop incomplete rows, non-positive prices and duplicate dates."""
    prices = prices[PRICE_COLS].astype(float)
    prices = prices.dropna(subset=["open", "high", "low", "close"])
    prices = prices[(prices[["open", "high", "low", "close"]] > 0).all(axis=1)]
    prices = prices[~prices.index.duplicated(keep="last")]
    return prices.sort_index()


def synthetic_prices(tickers, start, end, seed=0):
    """Simulate prices with a market factor, sector factors and
    volatility clustering (GARCH(1,1)).

    Returns are designed to be close to unpredictable in direction, while
    volatility is persistent. A correct pipeline should therefore find
    roughly 50% direction accuracy but a useful volatility forecast.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    sectors = sorted({UNIVERSE.get(t, "Other") for t in tickers})

    def garch_path(omega, alpha, beta):
        shocks = rng.standard_normal(n)
        var = np.empty(n)
        eps = np.empty(n)
        var[0] = omega / (1 - alpha - beta)
        for i in range(n):
            if i > 0:
                var[i] = omega + alpha * eps[i - 1] ** 2 + beta * var[i - 1]
            eps[i] = np.sqrt(var[i]) * shocks[i]
        return eps

    market = garch_path(2e-6, 0.08, 0.90)
    sector_shocks = {s: garch_path(1.5e-6, 0.07, 0.90) for s in sectors}

    frames = []
    for ticker in tickers:
        sector = UNIVERSE.get(ticker, "Other")
        beta = rng.uniform(0.7, 1.3)
        idio = garch_path(rng.uniform(1e-6, 4e-6), 0.06, 0.91)
        ret = 0.0003 + beta * market + 1.2 * sector_shocks[sector] + idio
        close = 100 * np.exp(np.cumsum(ret))
        prev = np.r_[close[0], close[:-1]]
        gap = rng.normal(0, 0.002, n)
        open_ = prev * np.exp(gap)
        spread = np.abs(rng.normal(0, 0.006, n)) + np.abs(ret)
        high = np.maximum(open_, close) * (1 + spread / 2)
        low = np.minimum(open_, close) * (1 - spread / 2)
        volume = rng.lognormal(15, 0.3, n) * (1 + 30 * np.abs(ret))
        frames.append(pd.DataFrame({
            "date": dates, "ticker": ticker, "open": open_, "high": high,
            "low": low, "close": close, "volume": volume,
        }))
    return pd.concat(frames).set_index(["date", "ticker"]).sort_index()
