# Stock Master: Machine Learning for Equity Direction, Volatility and Clustering

An end-to-end Python project that downloads daily prices for US stocks
(2012–2025), engineers features without look-ahead bias, and applies three
kinds of machine learning. Everything runs on a core universe of 36 large
stocks in six sectors, and again on the current S&P 500 (499 stocks) as a
robustness check.

| Task | Question | Methods |
|---|---|---|
| Classification | A: Will a stock rise over the next 5 days? B: Will it beat the median stock? | Logistic regression, decision tree, random forest, gradient boosting, plus a constant baseline |
| Regression | What will its realised volatility be over the next 20 days? | Linear regression with forward feature selection, gradient boosting, plus a persistence baseline |
| Clustering | Which stocks move together, and do the groups match sectors? | K-Means and DBSCAN on correlations of market-adjusted returns |

Both classifiers drive a long-only strategy that is backtested after
transaction costs, against an equal-weight benchmark and a random ranking.
A Streamlit app shows candlestick charts, model signals and the backtest.

## Results (test period 2022-01-03 to 2025-12-30)

Full tables and figures: [`reports/results.md`](reports/results.md) (36 stocks)
and [`reports_sp500/results.md`](reports_sp500/results.md) (S&P 500).
No test-period result was used to choose a model or a feature.

### Volatility forecasting works, and holds up on the S&P 500

| Model | R², 36 stocks | R², S&P 500 | RMSE, 36 stocks | RMSE, S&P 500 |
|---|---|---|---|---|
| Persistence: next volatility = current 20-day volatility | 0.10 | 0.11 | 0.119 | 0.160 |
| Linear regression, features from forward selection | **0.44** | **0.46** | 0.095 | 0.129 |
| Linear regression, all 15 features | 0.46 | 0.49 | 0.092 | 0.125 |
| Gradient boosting | 0.40 | 0.44 | 0.100 | 0.134 |

R² is measured on log volatility. A simple linear model reduces forecast
error by about 20% against the persistence baseline, and does better than
gradient boosting, on both universes. Forward selection picks the average
daily high-low range and 60-day volatility first in both cases; the
remaining picks differ (abnormal volume and the market's 20-day return for
36 stocks; distance from the 20-day average, relative return and abnormal
volume for the S&P 500).

![Volatility forecast](reports/figures/volatility_forecast.png)

### Clustering recovers sectors once the market is removed

Each stock is described by its correlations with every other stock over the
training period (2012–2019). Sector labels are never used for fitting, only
to score the result with the adjusted Rand index (ARI: 1 = clusters match
sectors exactly, 0 = chance).

With raw returns, every correlation is dominated by the market. On the
S&P 500 this sorted stocks by beta, not by industry. So each stock's market
exposure is removed first (residual return r − β × market):

| Input | 36 stocks, k = 6 | S&P 500, k = 11 |
|---|---|---|
| Raw returns | 0.93 | 0.25 |
| **Market-adjusted returns** | **1.00** | **0.47** |

(k = the number of sectors, to test directly whether the clusters recover them.)

- **36 stocks:** the clusters match the six sectors exactly. With k chosen
  by silhouette score (k = 8, ARI 0.91), every cluster still contains a
  single sector. The two extra groups split the retailers COST and WMT from
  the other consumer staples, and the insurer UNH from the drug makers.
- **S&P 500:** several clusters are pure (all 47 stocks in one cluster are
  health care; others are 100% utilities, real estate or financials), and
  hardware stocks form their own cluster (19 of its 38 members make chips or
  chip equipment; most of the rest are storage, networking and electronics
  makers). Left to choose k
  itself, the silhouette score picks k = 2: rate-sensitive defensive stocks
  (utilities, real estate and most consumer staples) against everything
  else. That is the strongest structure in the data, but it is not the
  sector map.

![Clusters](reports/figures/clusters.png)

### Predicting returns: an honest negative result

**A. Direction (will it rise?).** The best model on validation, a depth-3
decision tree, reaches a test AUC of 0.514 and 53.2% accuracy, slightly
below the 53.7% from always predicting "up". Permutation importance shows
it relies almost entirely on market-wide features (`mkt_ret_20`,
`mkt_vol_20`), which are identical for every stock on a given day. The
model is trying to time the market, which is useless for choosing *between*
stocks. Its backtest therefore does no better than a random ranking.

**B. Relative performance (will it beat the median stock?).** This target
removes market moves, so a model has to learn differences between stocks,
which is what a ranking strategy needs. The model was chosen on validation
using the mean daily rank information coefficient (IC).

| Strategy (after 10 bps costs) | CAGR | Sharpe | Max drawdown | Annual turnover |
|---|---|---|---|---|
| Model A: top 30% by P(up) | 4.0% | 0.32 | −23.2% | 18× |
| **Model B: top 30% by P(beat median)** | **16.0%** | 0.93 | −16.6% | 54× |
| Equal-weight benchmark | 13.5% | 0.95 | −14.5% | 0.3× |
| Random top 30% (sanity check) | 4.1% | 0.34 | −18.7% | 72× |

![Backtest](reports/figures/backtest_equity.png)

Model B's higher return is **not evidence of a real signal**:

- Its validation IC was negative (−0.018). The test IC is +0.013, with a
  t-statistic of **0.59** on non-overlapping dates. It cannot be told apart
  from noise.
- IC falls each year: +0.033 in 2022, +0.035 in 2023, +0.003 in 2024 and
  −0.021 in 2025, the year it trailed the benchmark.
- Its risk-adjusted return only matches the benchmark (Sharpe 0.93 vs
  0.95), and the largest single contributor to its extra return is holding
  NVDA during the 2023–2024 AI rally.

Before touching the test set, I also tried within-day rank features and
12-1 month momentum
([`experiments/relative_target_variants.py`](experiments/relative_target_variants.py)).
Every variant had a validation IC between −0.04 and +0.003, so I stopped
rather than keep searching until something happened to work.

**On the S&P 500 (499 stocks)** the signal is more stable but still not
reliable:

| Strategy (after 10 bps costs) | CAGR | Sharpe | Annual volatility | Max drawdown |
|---|---|---|---|---|
| Model A: top 30% by P(up) | 3.0% | 0.26 | 16.8% | −23.3% |
| Model B: top 30% by P(beat median) | 11.0% | 0.54 | 24.9% | −29.6% |
| Equal-weight benchmark | 12.1% | 0.73 | 17.8% | −20.5% |
| Random top 30% (sanity check) | 5.5% | 0.39 | 17.9% | −20.8% |

- The chosen model (logistic regression) has a positive IC in validation
  (+0.019), in the test period (+0.014) and in every test year, but the
  t-statistic is again only **0.59**.
- More stocks did not make the IC less noisy. On non-overlapping dates its
  standard deviation is about 0.2 for both 36 and 499 stocks, because daily
  IC is driven by common factors (for example, whether high-volatility
  stocks have a good week), not by the number of stocks.
- The model relies mainly on 60-day volatility and distance from the 50-day
  average, and its portfolio is far more volatile than the benchmark (24.9%
  vs 17.8%). It is mostly a high-volatility tilt, which shows up as risk,
  not as risk-adjusted return.

Conclusion: price-based technical features carry no reliable 5-day
stock-picking signal, in either universe. Getting the evaluation right is
what shows this.

## Why the evaluation is designed this way

- **Splits by date.** Train 2012–2019, validation 2020–2021, test 2022
  onwards. A 20-trading-day embargo is removed at each boundary because the
  targets look up to 20 days ahead.
- **Uses only past data in features.** Every feature on day *t* uses data
  up to the close of day *t*. A test changes all prices after a cutoff date
  and checks that no earlier feature changes. A deliberately leaky feature
  makes this test fail.
- **Chooses models and features on validation data only.** The chosen model
  is refitted on train + validation and scored once on the test set.
  Volatility features are chosen by expanding-window cross-validation, with
  folds split by date.
- **Compares against baselines.** "Always up" for direction, persistence for
  volatility, and an equal-weight portfolio and a random ranking for the
  strategy.
- **Tests significance properly.** Daily ICs of 5-day returns overlap, which
  overstates significance, so the t-statistic uses every 5th day only.
- **Checks the backtest.** Weights set at the close of day *t* earn the
  return from *t* to *t+1*. A perfect-foresight test confirms this
  alignment, and trading costs are charged on turnover.

## Features

| Group | Features |
|---|---|
| Momentum | 1, 5, 20 and 60-day returns; 20-day return relative to the market |
| Trend | Distance from 20 and 50-day moving averages; 14-day RSI |
| Risk | 20 and 60-day realised volatility and their ratio; average 20-day high-low range |
| Activity | 20-day z-score of log volume |
| Market | Equal-weight market 20-day return and volatility |

## Project structure

```
stock-ml/
├── run.py                   # run the full pipeline
├── app.py                   # Streamlit app
├── src/stockml/
│   ├── config.py            # default 36-stock universe, dates, costs
│   ├── universe.py          # S&P 500 constituents and GICS sectors
│   ├── data.py              # Yahoo Finance download, CSV cache, cleaning, synthetic data
│   ├── features.py          # features, targets, chronological split
│   ├── models.py            # classification, rank IC, volatility regression, clustering
│   ├── backtest.py          # portfolio construction and performance metrics
│   ├── signals.py           # final models for the app
│   ├── plots.py             # report figures
│   └── pipeline.py          # orchestration and Markdown report
├── experiments/
│   └── relative_target_variants.py   # feature variants, validation only
├── tests/test_no_leakage.py
├── reports/                 # results.md, CSV tables and figures (36 stocks, real data)
├── reports_sp500/           # the same report for the S&P 500 (after --universe sp500)
└── reports_demo_synthetic/  # the same report on simulated prices (format demo only)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                        # leakage and backtest tests
python run.py                    # 36 stocks; about 1 minute after the first download
python run.py --universe sp500   # ~500 stocks; first download 10-20 min, then ~5 min
streamlit run app.py             # interactive app
python experiments/relative_target_variants.py

python run.py --source synthetic --report-dir reports_demo_synthetic   # offline demo
```

Prices are cached in `data/`. Use `python run.py --refresh` to download them
again. Yahoo Finance data is revised from time to time, so a fresh download
can change the numbers slightly.

## Limitations and next steps

- The universe is today's large companies, which introduces **survivorship
  bias**. A point-in-time constituent list would fix this.
- The S&P 500 run uses today's members, so its survivorship bias is larger
  than for the 36 core stocks. Four recent listings have no usable history.
- Yahoo Finance data is convenient but not institutional quality.
- The strategy ignores market impact, borrowing and taxes.
- Next steps: compare the volatility forecast with GARCH and HAR models;
  walk-forward retraining each year; fundamental or sentiment features and
  longer horizons for stock ranking; control the ranking model for known
  factors such as volatility and momentum.

## Background

This project extends a series of university Python assignments: a
command-line stock lookup and charting tool, followed by separate exercises
on classification, regression and clustering using a housing dataset. It
applies those methods to financial time series and adds leakage-safe
evaluation, significance testing, backtesting, tests and an app.
