"""Stock Master web app.

Run with:  streamlit run app.py
Run `python run.py` first so that the backtest results exist.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from stockml.config import UNIVERSE, Config  # noqa: E402
from stockml.data import load_prices  # noqa: E402
from stockml.features import build_panel  # noqa: E402
from stockml.signals import fit_signal_models, ticker_signals  # noqa: E402

st.set_page_config(page_title="Stock Master", layout="wide")
config = Config()

st.sidebar.title("Stock Master")
source = st.sidebar.radio("Data source", ["yfinance", "synthetic"],
                          help="Synthetic data works offline.")
ticker = st.sidebar.selectbox("Stock", sorted(UNIVERSE), index=sorted(UNIVERSE).index("AAPL"))
ma_windows = st.sidebar.multiselect("Moving averages (days)", [10, 20, 50, 100, 200],
                                    default=[20, 50])


@st.cache_data(show_spinner="Loading prices ...")
def get_prices(source):
    return load_prices(config.tickers, config.start, config.end, source=source,
                       cache_dir=str(ROOT / config.cache_dir))


@st.cache_resource(show_spinner="Training models on data up to the end of validation ...")
def get_models(source):
    prices = get_prices(source)
    panel = build_panel(prices, config.horizon, config.vol_horizon)
    embargo = max(config.horizon, config.vol_horizon)
    direction, volatility = fit_signal_models(panel, config.train_end, config.val_end,
                                              embargo, config.random_state)
    return panel, direction, volatility


prices = get_prices(source)
panel, direction, volatility = get_models(source)
one = prices.xs(ticker, level="ticker")

price_tab, signal_tab, backtest_tab = st.tabs(["Price chart", "Model signals", "Backtest"])

with price_tab:
    start, end = st.slider(
        "Date range", min_value=one.index.min().to_pydatetime(),
        max_value=one.index.max().to_pydatetime(),
        value=(one.index.max().to_pydatetime() - pd.Timedelta(days=365),
               one.index.max().to_pydatetime()),
    )
    view = one.loc[start:end]
    try:
        import mplfinance as mpf

        options = {"mav": tuple(ma_windows)} if ma_windows else {}
        fig, _ = mpf.plot(view.rename(columns=str.capitalize), type="candle",
                          volume=True, style="yahoo", returnfig=True,
                          figsize=(11, 6), **options)
    except ImportError:
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                          gridspec_kw={"height_ratios": [3, 1]})
        top.plot(view.index, view["close"], label="Close", color="#2F5D7C")
        for window in ma_windows:
            top.plot(view.index, one["close"].rolling(window).mean().loc[start:end],
                     label=f"MA {window}", linewidth=1)
        top.legend()
        bottom.bar(view.index, view["volume"], color="#9DB4C0")
        st.caption("Install mplfinance for candlestick charts.")
    st.pyplot(fig)

with signal_tab:
    signals = ticker_signals(panel, ticker, direction, volatility)
    test_signals = signals.loc[config.val_end:]
    latest = signals.iloc[-1]
    left, middle, right = st.columns(3)
    left.metric("Latest P(beat median stock, next 5 days)",
                f"{latest['P(beat median, next 5 days)']:.1%}")
    middle.metric("Predicted 20-day volatility", f"{latest['Predicted 20-day vol']:.1%}")
    right.metric("Current 20-day volatility", f"{latest['Current 20-day vol']:.1%}")
    st.caption(f"Models were fitted on data up to {config.val_end}; "
               "the dates after that are out of sample.")
    st.subheader("Volatility forecast vs realised (out of sample)")
    st.line_chart(test_signals[["Predicted 20-day vol", "Realised next 20-day vol"]])
    st.subheader("Predicted probability of beating the median stock (out of sample)")
    st.line_chart(test_signals[["P(beat median, next 5 days)"]])
    st.caption("The test-period IC of this signal is not statistically significant; "
               "see reports/results.md. Treat it as a demonstration, not a trading signal.")

with backtest_tab:
    report = ROOT / config.report_dir
    if (report / "backtest.csv").exists():
        st.dataframe(pd.read_csv(report / "backtest.csv", index_col=0).style.format("{:.3f}"))
        equity = pd.read_csv(report / "equity_curves.csv", index_col=0, parse_dates=True)
        st.line_chart(equity)
        st.caption("Results come from the last `python run.py`, which may use a "
                   "different data source from the one selected here.")
    else:
        st.info("Run `python run.py` to create the backtest results.")
