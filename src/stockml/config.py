"""Project-wide settings. Change the universe or dates here."""

from dataclasses import dataclass, field

# A small, sector-diverse universe of large US stocks.
# The sector labels are used only to evaluate clustering, never as model inputs.
UNIVERSE = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "ORCL": "Technology", "ADBE": "Technology", "CSCO": "Technology",
    "JPM": "Financials", "BAC": "Financials", "WFC": "Financials",
    "GS": "Financials", "MS": "Financials", "C": "Financials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy",
    "SLB": "Energy", "EOG": "Energy", "OXY": "Energy",
    "JNJ": "Health Care", "PFE": "Health Care", "MRK": "Health Care",
    "ABT": "Health Care", "UNH": "Health Care", "LLY": "Health Care",
    "KO": "Consumer Staples", "PEP": "Consumer Staples", "PG": "Consumer Staples",
    "WMT": "Consumer Staples", "COST": "Consumer Staples", "CL": "Consumer Staples",
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities",
    "D": "Utilities", "AEP": "Utilities", "EXC": "Utilities",
}


@dataclass
class Config:
    tickers: list = field(default_factory=lambda: list(UNIVERSE))
    start: str = "2012-01-01"
    end: str = "2025-12-31"

    # Chronological split. Training data ends before validation starts,
    # and validation ends before test starts.
    train_end: str = "2019-12-31"
    val_end: str = "2021-12-31"

    horizon: int = 5          # classification target: up/down over next 5 days
    vol_horizon: int = 20     # regression target: realised volatility over next 20 days
    cost_bps: float = 10.0    # one-way transaction cost in basis points
    random_state: int = 42

    cache_dir: str = "data"
    report_dir: str = "reports"
