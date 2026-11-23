# What Can Price Data Predict? Volatility, Sector Structure and Stock Selection in US Equities

**Lu Xinyu** · Technical report for the [stock-ml](README.md) project · November 2026

## Abstract

This project asks three questions of 14 years of daily prices for US
stocks: can machine learning forecast a stock's volatility, discover its
industry, and pick which stocks will outperform? Every question is tested
with a chronological train/validation/test split, a 20-day embargo between
periods, baselines and, where relevant, significance tests. Each is run on a
core universe of 36 large stocks and again on the S&P 500 (499 stocks).

The results differ sharply by question. **Volatility is predictable:** a
linear model with five or fewer features raises out-of-sample R² from 0.10–0.11 for a
persistence baseline to 0.44–0.46, cutting forecast error by about 20% in
both universes. **Industry structure is recoverable** from prices alone,
but only after removing each stock's exposure to the market: clusters then
match the six sectors of the core universe exactly (adjusted Rand index
1.00) and roughly double their agreement with the 11 S&P 500 sectors
(0.25 → 0.47). **Stock selection fails:** neither predicting direction nor
predicting relative performance produces a statistically reliable signal
(rank-IC t-statistic 0.59 in both universes), and a backtest that seems to
beat its benchmark turns out to be a volatility tilt. The report explains
how each conclusion was reached and why the evaluation was designed to
make false positives hard to produce.

## 1. Questions

1. **Volatility forecasting.** Given information up to today, what will a
   stock's realised volatility be over the next 20 trading days?
   Volatility forecasts are used for position sizing, option pricing and
   risk limits.
2. **Clustering.** Using only the co-movement of returns, which stocks
   behave alike, and do the groups correspond to official sectors?
3. **Stock selection.** Can technical features predict (A) whether a stock
   will rise over the next 5 days, or (B) whether it will beat the median
   stock over that period? If so, does a long-only strategy built on the
   prediction beat an equal-weight portfolio after costs?

## 2. Data

**Prices.** Daily open, high, low, close and volume from Yahoo Finance via
`yfinance`, adjusted for splits and dividends, 2012-01-03 to 2025-12-30.
Rows with missing or non-positive prices and duplicate dates are removed.

**Universes.**

| Universe | Stocks | Purpose |
|---|---|---|
| Core 36 | Six stocks in each of six sectors: technology, financials, energy, health care, consumer staples, utilities | Main analysis; small enough to inspect every result |
| S&P 500 | 499 of the 503 current members (4 recent listings have no usable history) | Robustness check on a broad cross-section |

Sector labels come from the GICS classification in the constituent list.
They are used only to evaluate clustering, never as model inputs.

**Survivorship bias.** Both universes are chosen from companies that exist
and are large today. Firms that shrank, were acquired or went bankrupt
during 2012–2025 are missing, which flatters any backtest. The bias is
larger for the S&P 500 list. A point-in-time constituent history would
remove it.

## 3. Features and targets

Fifteen features are computed for every stock on every day, using only data
up to that day's close:

| Group | Features |
|---|---|
| Momentum | 1, 5, 20 and 60-day returns; 20-day return minus the market's |
| Trend | Distance of price from its 20 and 50-day moving averages; 14-day RSI |
| Risk | 20 and 60-day realised volatility (annualised) and their ratio; average 20-day high-low range |
| Activity | 20-day z-score of log volume |
| Market | Equal-weight market 20-day return and 20-day volatility |

The two market features are identical for every stock on a given day. This
matters in Section 6.

**Targets** (forward-looking, never used as features):

| Target | Definition | Used for |
|---|---|---|
| `target_up` | 1 if the 5-day forward return is positive | Classification A |
| `target_outperform` | 1 if the 5-day forward return beats that day's median across stocks | Classification B |
| `fwd_vol` | Annualised standard deviation of daily log returns over days t+1 to t+20 | Regression |

Volatility is right-skewed, so the regression models log volatility, with
volatility-type inputs also in logs.

## 4. Evaluation design

The design choices below follow from one concern: in financial data it is
easy to produce results that look good and are not real.

**Chronological split with an embargo.** Train 2012–2019, validation
2020–2021, test 2022–2025. Because the targets look up to 20 trading days
ahead, the last 20 trading days of the training and validation periods are
dropped. Otherwise their labels would overlap the next period. A random
split, as used in the coursework this project grew from, would leak future
information into training.

| Period | Rows (36 stocks) | Rows (S&P 500) | Dates |
|---|---|---|---|
| Train | 69,552 | 884,333 | 2012-03-29 to 2019-12-02 |
| Validation | 17,460 | 235,132 | 2020-01-02 to 2021-12-02 |
| Test | 36,072 | 495,622 | 2022-01-03 to 2025-12-30 |

**One look at the test set.** Models and features are chosen on validation
data only. The chosen configuration is refitted on train + validation and
scored once on the test set. All four candidate models are reported, but
the headline result is the one chosen in advance, even when another model
happens to score better on the test set (this occurred: see Section 5.4).
The volatility features are chosen by forward selection with five
expanding-window folds split by date, with a 20-day gap between each
fold's training and validation blocks.

**Baselines.** Every model is compared with a naive alternative: always
predicting "up", forecasting tomorrow's volatility as today's, holding all
stocks equally, and ranking stocks at random.

**Metrics.**

- *Classification:* accuracy, balanced accuracy and ROC AUC.
- *Ranking:* the mean daily rank information coefficient (IC). This is the
  Spearman correlation, across stocks on each day, between model scores and
  realised 5-day returns, averaged over days. It measures exactly what a
  stock-ranking strategy needs.
- *Significance:* consecutive daily ICs of 5-day returns share four of
  their five days, so they are not independent and a naive t-test
  overstates significance. The t-statistic uses every fifth day only
  (n = 200 in the test period).
- *Regression:* R² on log volatility, RMSE and MAE on volatility itself.
- *Clustering:* the adjusted Rand index (ARI) between clusters and sectors
  (1 = identical, 0 = chance).

**Backtest rules.** Every 5 trading days, buy the top 30% of stocks by
model score, equally weighted, and hold until the next rebalance. Weights
set at the close of day *t* earn the return from *t* to *t*+1. A cost of
10 basis points is charged per unit of turnover. Sharpe ratios use a zero
risk-free rate.

**Automated checks** (`tests/test_no_leakage.py`, 7 tests):

- multiplying all prices after a cutoff date by 3 leaves every earlier
  feature unchanged (a deliberately leaky feature makes this test fail)
- targets equal the forward returns they claim to be
- the outperformance label splits each day at that day's median
- train, validation and test dates are ordered and separated by the embargo
- cross-validation folds never validate on earlier dates than they train on
- a perfect-foresight ranking beats the benchmark by a wide margin, which
  confirms that weights and returns are aligned
- trading costs reduce returns

## 5. Results

### 5.1 Volatility forecasting

| Model (test period) | R², 36 stocks | R², S&P 500 | RMSE, 36 | RMSE, S&P 500 |
|---|---|---|---|---|
| Persistence: next = current 20-day volatility | 0.10 | 0.11 | 0.119 | 0.160 |
| Linear regression, selected features | **0.44** | **0.46** | 0.095 | 0.129 |
| Linear regression, all 15 features | 0.46 | 0.49 | 0.092 | 0.125 |
| Gradient boosting | 0.40 | 0.44 | 0.100 | 0.134 |

Forward selection chose the same first two features in both universes:
the average daily high-low range and 60-day volatility. It then added
abnormal volume and the market's 20-day return for the core universe (4
features), and distance from the 20-day average, relative return and
abnormal volume for the S&P 500 (5 features).

The persistence baseline does poorly because a 20-day volatility estimate
is itself noisy. Averaging information over a longer window (60 days) and
using intraday ranges, which are more efficient volatility estimators than
close-to-close returns, gives a much better forecast. A linear model beats
gradient boosting in both universes: the relationship is close to linear
in logs, and the extra flexibility mostly fits noise.

![Volatility forecast, 36 stocks](reports/figures/volatility_forecast.png)

### 5.2 Clustering

Each stock is represented by its vector of correlations with every other
stock over the training period, standardised, and clustered with K-Means.
Two inputs are compared: raw daily returns, and market-adjusted returns
*r* − β × *market*, where β is the stock's beta to the equal-weight market.

| ARI with sectors | 36 stocks (k = 6) | S&P 500 (k = 11) |
|---|---|---|
| Raw returns | 0.93 | 0.25 |
| Market-adjusted returns | **1.00** | **0.47** |

Here k equals the number of sectors, so the table tests directly whether
the clusters can recover them.

**Why the adjustment matters.** Every stock moves with the market, so raw
correlations are dominated by one common factor. With 36 stocks in six
very distinct sectors, the sector signal is strong enough to show through
anyway. With 442 S&P 500 stocks (those with at least 90% of training-period
history), raw-return clusters largely sorted stocks by their sensitivity to
the market. Removing the market factor lets industry structure dominate.

**Core 36.** With k = 6 the clusters reproduce the sectors exactly. If k is
chosen by silhouette score instead (k = 8, ARI 0.91), every cluster still
contains a single sector; the two extra clusters separate the retailers
Costco and Walmart from the other consumer-staples firms, and UnitedHealth
(an insurer) from the drug makers. Both splits are economically sensible.

![Clusters, 36 stocks](reports/figures/clusters.png)

**S&P 500.** Several clusters are pure: one contains 47 health-care stocks
and nothing else; others are entirely utilities, real estate or
financials. A hardware cluster of 38 stocks contains 19 chip and
chip-equipment makers plus storage, networking and electronics firms (and,
less explicably, three casino operators).
Left to choose k by silhouette score, K-Means picks k = 2. That split puts
rate-sensitive defensive stocks (utilities, real estate, most consumer
staples) against everything else. It is the strongest structure in the
data, but it is not the sector map. Reducing dimensions with PCA before
clustering did not change this choice. DBSCAN, which labels sparse points
as noise, did poorly on both universes (ARI 0.62 on 36 stocks, 0.06 on the
S&P 500).

![Clusters, S&P 500](reports_sp500/figures/clusters.png)

### 5.3 Classification A: will the stock rise?

| Test period | 36 stocks | S&P 500 |
|---|---|---|
| Model chosen on validation | Decision tree (depth 3) | Logistic regression |
| Test AUC | 0.514 | 0.521 |
| Test accuracy | 53.2% | 53.1% |
| Accuracy of always predicting "up" | 53.7% | 53.2% |

No model beats the constant prediction on accuracy. On the core universe,
permutation importance shows the tree relies almost entirely on the two
market features, which are the same for every stock on a given day:

![Feature importance, model A](reports/figures/feature_importance.png)

The model is therefore trying to time the market. Even if it could, the
prediction would say nothing about which stocks to buy, which is what the
strategy needs. This diagnosis motivated classification B.

### 5.4 Classification B: will the stock beat the median?

The relative target removes market-wide moves, so the only way to predict
it is to learn differences between stocks.

| | 36 stocks | S&P 500 |
|---|---|---|
| Model chosen on validation IC | Gradient boosting | Logistic regression |
| Validation IC | −0.018 | +0.019 |
| Test IC | +0.013 | +0.014 |
| t-statistic (non-overlapping dates) | **0.59** | **0.59** |
| Test IC by year, 2022 / 2023 / 2024 / 2025 | +0.033 / +0.035 / +0.003 / −0.021 | +0.005 / +0.017 / +0.007 / +0.027 |

On the core universe every candidate had a negative validation IC, and
gradient boosting was chosen as the least negative. Logistic regression
then posted the best test IC (+0.033), but it is not reported as the
result: choosing it after seeing the test set would be exactly the
selection bias the protocol exists to prevent.

Before any test-set evaluation, two feature variants were tried on
validation data only (`experiments/relative_target_variants.py`): each
feature as a within-day percentile rank, and the same plus 12-1 month
momentum. All variants had validation ICs between −0.04 and +0.003, so the
search stopped there.

On the S&P 500 the signal is steadier: positive in validation, in the test
period and in every test year. Its t-statistic is still only 0.59, because
the daily IC is very noisy (standard deviation about 0.2 on
non-overlapping dates, in both universes; see Section 6). The model's
largest inputs are 60-day volatility and distance from the 50-day average.

### 5.5 Backtests

Test period 2022-01-03 to 2025-12-22, after 10 bps costs:

| Strategy | CAGR, 36 | Sharpe, 36 | CAGR, S&P 500 | Sharpe, S&P 500 | Volatility, S&P 500 |
|---|---|---|---|---|---|
| Model A: top 30% by P(up) | 4.0% | 0.32 | 3.0% | 0.26 | 16.8% |
| Model B: top 30% by P(beat median) | 16.0% | 0.93 | 11.0% | 0.54 | 24.9% |
| Equal-weight benchmark | 13.5% | 0.95 | 12.1% | 0.73 | 17.8% |
| Random top 30% | 4.1% | 0.34 | 5.5% | 0.39 | 17.9% |

![Backtest, 36 stocks](reports/figures/backtest_equity.png)

**The random strategy checks the backtest.** It trails the benchmark by
6.6 percentage points a year on the S&P 500, almost exactly its trading
cost (about 71 times annual turnover × 10 bps ≈ 7.1%). Before costs it
roughly matches the benchmark, as it should.

**Model A** performs like the random strategy, as Section 5.3 predicts.

**Model B** beats the benchmark on the core universe (16.0% vs 13.5% a
year), but this is not evidence of skill. Its validation IC was negative,
its test IC is not significant and declined steadily after 2023, its Sharpe ratio only
matches the benchmark's, and its largest single source of extra return was
holding NVIDIA during the 2023–2024 rally. On the S&P 500, Model B returns
less than the benchmark with much higher volatility (24.9% vs 17.8%),
consistent with a tilt towards high-volatility stocks rather than an
ability to pick winners.

## 6. Discussion

**Ask the question the strategy needs.** Model A failed not because the
algorithms were weak but because the target let them succeed by
forecasting the market, which a stock-ranking strategy cannot use. Changing
the target to relative performance is a modelling decision, not a tuning
decision, and it is the standard formulation in cross-sectional equity
research.

**More stocks did not make the IC less noisy.** If stock returns were
independent, the noise in a single day's IC would shrink with the square
root of the number of stocks, from about ±0.17 for 36 stocks to ±0.045 for
499. This was my expectation before running the S&P 500, and it was wrong:
the observed standard deviation was about 0.2 in both cases. Stocks share
common factors. A model that ranks stocks mainly by volatility gets a high
IC in weeks when volatile stocks rally and a low IC when they fall, however
many stocks are in the sample. Testing a ranking signal properly requires
controlling for such factors, not just adding stocks.

**Common factors also shape clustering.** The same lesson appears in
Section 5.2. The dominant common factor, the market, hid the industry
structure until it was removed.

**Simple models were enough where there was signal.** Gradient boosting
never beat a linear model by a meaningful margin on any task. Where there
was structure (volatility, sectors), simple methods found it. Where there
was none (5-day returns), no method could.

**Negative results are results.** The most useful outcome of the
stock-selection experiments is knowing that these features do not carry a
reliable 5-day signal, and being able to show why the attractive 16% backtest
should not be trusted.

## 7. Limitations and future work

- **Survivorship bias** in both universes (Section 2).
- **Data quality.** Yahoo Finance prices are revised from time to time and
  are not institutional quality.
- **Simplified trading.** No market impact, borrowing costs or taxes, and a
  flat 10 bps cost.
- **One split.** The test period (2022–2025) is a single four-year window.
  Walk-forward evaluation, retraining each year, would give several
  out-of-sample periods.
- **Future work.** Compare the volatility model with GARCH and HAR models,
  the standard econometric benchmarks; add fundamental data (valuation,
  earnings revisions) and longer horizons for stock selection; and measure
  the ranking signal after neutralising known factors such as volatility,
  momentum and sector.

## 8. Reproducing the results

```bash
pip install -r requirements.txt
pytest -q                                  # 7 tests
python run.py                              # core 36 stocks → reports/
python run.py --universe sp500             # S&P 500 → reports_sp500/
python experiments/relative_target_variants.py
```

Prices are cached in `data/` after the first download. Because Yahoo
Finance revises its history, a fresh download can change numbers slightly.

## Appendix: model settings

| Model | Settings |
|---|---|
| Logistic regression | Standardised inputs, L2 penalty C = 0.1 |
| Decision tree | Depth 3, at least 500 rows per leaf |
| Random forest | 200 trees, depth 6, at least 300 rows per leaf, √p features per split; each tree samples 200,000 rows when the training set is larger |
| Gradient boosting (classification) | Depth 3, learning rate 0.05, 200 iterations, at least 500 rows per leaf, L2 = 1.0 |
| Gradient boosting (volatility) | Depth 3, learning rate 0.05, 300 iterations, at least 300 rows per leaf |
| Forward selection | Up to 8 features, stop when CV RMSE improves by less than 0.2% |
| K-Means | k from 2 to max(10, sectors + 4), 10 initialisations |
| DBSCAN | Distance 1 − correlation; eps 0.30–0.95, min_samples 2–4; at most 20% noise; chosen by silhouette on non-noise points |

All random seeds are fixed at 42.
