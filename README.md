# Stock Master: What Can Price Data Predict?

Machine learning on 14 years of daily US stock prices (2012–2025), tested
with a leakage-safe chronological split on 36 large stocks and again on the
S&P 500 (499 stocks).

**Full write-up: [REPORT.md](REPORT.md)**

## Key findings

| Question | Answer | Evidence (test period 2022–2025) |
|---|---|---|
| Can we forecast a stock's volatility over the next 20 days? | **Yes** | Linear regression lifts R² from 0.10 (persistence baseline) to 0.44; error falls about 20%. Holds on the S&P 500 (0.11 → 0.46). |
| Can prices alone reveal a stock's industry? | **Yes, once the market is removed** | Clustering market-adjusted returns matches the 6 sectors exactly (ARI 1.00); S&P 500 agreement roughly doubles (0.25 → 0.47). |
| Can technical features pick stocks over 5 days? | **No** | Rank IC t-statistic 0.59 in both universes. An apparently market-beating backtest turns out to be a volatility tilt. |

**Interactive dashboard:** [Tableau Public](https://public.tableau.com/app/profile/xinyu.lu5574/viz/StockMaster/StockMaster)

![Volatility forecast](reports/figures/volatility_forecast.png)

![Clusters](reports/figures/clusters.png)

## How the evaluation guards against false results

- **Chronological split:** train 2012–2019, validate 2020–2021, test
  2022–2025, with a 20-trading-day embargo because targets look ahead.
- **No look-ahead:** a test changes every future price and checks that no
  earlier feature moves.
- **One look at the test set:** models and features are chosen on
  validation data, then scored once.
- **Baselines everywhere:** persistence, always-up, equal-weight and random
  rankings.
- **Honest significance:** t-statistics on non-overlapping dates, because
  5-day returns on consecutive days overlap.
- **Costs and a sanity check:** 10 bps per unit of turnover, and a random
  strategy whose shortfall matches its trading costs.

## Methods

| Task | Models |
|---|---|
| Classification: will a stock rise? Will it beat the median stock? | Logistic regression, decision tree, random forest, gradient boosting |
| Regression: next-20-day realised volatility | Linear regression with forward feature selection, gradient boosting |
| Clustering: which stocks move together? | K-Means and DBSCAN on correlations of market-adjusted returns |
| Backtest | Top 30% by model score, rebalanced every 5 days, after costs |

15 features: momentum, trend (moving averages, RSI), volatility, volume and
market-wide indicators. Details are in [REPORT.md](REPORT.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                        # 7 tests: leakage, splits, backtest alignment
python run.py                    # 36 stocks → reports/ (about 1 minute)
python run.py --universe sp500   # S&P 500 → reports_sp500/ (first download 10–20 min)
streamlit run app.py             # interactive charts and signals
```

Full results with every table and figure: [`reports/results.md`](reports/results.md)
and [`reports_sp500/results.md`](reports_sp500/results.md).

## Project structure

```
├── REPORT.md                # technical report
├── run.py                   # full pipeline
├── app.py                   # Streamlit app
├── src/stockml/
│   ├── config.py            # 36-stock universe, dates, costs
│   ├── universe.py          # S&P 500 constituents and sectors
│   ├── data.py              # Yahoo Finance download and cache
│   ├── features.py          # features, targets, chronological split
│   ├── models.py            # classification, rank IC, volatility, clustering
│   ├── backtest.py          # portfolio construction and metrics
│   ├── signals.py, plots.py, pipeline.py
├── experiments/             # feature variants tried on validation data only
├── tests/                   # leakage and backtest tests
├── reports/                 # results for 36 stocks
├── reports_sp500/           # results for the S&P 500
└── reports_demo_synthetic/  # same report on simulated prices (format demo)
```

## Limitations

Today's index members are used throughout, so results carry survivorship
bias. Yahoo Finance data is not institutional quality, and the backtest
ignores market impact and taxes. See [REPORT.md](REPORT.md#7-limitations-and-future-work).

## Background

This project grew out of university Python coursework on a command-line
stock tool and on classification, regression and clustering with a housing
dataset. It applies those methods to financial time series with
leakage-safe evaluation, significance testing, backtesting and tests.

## License

MIT
