"""Stock universes: the default 36 stocks, or the current S&P 500.

The S&P 500 list is today's constituents, so a backtest on it has
survivorship bias: companies that left the index are missing.
"""

from io import StringIO
from pathlib import Path

import pandas as pd

from .config import UNIVERSE

SP500_CSV = ("https://raw.githubusercontent.com/datasets/"
             "s-and-p-500-companies/main/data/constituents.csv")
SP500_WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def load_universe(name="core36", cache_dir="data"):
    """Return {ticker: sector}."""
    if name == "core36":
        return dict(UNIVERSE)
    if name != "sp500":
        raise ValueError("universe must be 'core36' or 'sp500'")

    path = Path(cache_dir) / "sp500_constituents.csv"
    if path.exists():
        table = pd.read_csv(path)
    else:
        table = _download_sp500()
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)

    sector_column = next(c for c in table.columns if "sector" in c.lower())
    # Yahoo writes share classes with a dash: BRK.B -> BRK-B.
    tickers = table["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    return dict(zip(tickers, table[sector_column]))


def _download_sp500():
    try:
        return pd.read_csv(SP500_CSV)
    except Exception as error:
        print(f"[universe] GitHub list unavailable ({error}); trying Wikipedia ...")

    import requests  # installed together with yfinance

    response = requests.get(SP500_WIKI, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    return pd.read_html(StringIO(response.text))[0]
