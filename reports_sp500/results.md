# Results

Data source: **yfinance**. Universe: sp500, 499 stocks. Run time: 336 s.

## Chronological split

An embargo of 20 trading days separates each period, because the targets look forward.

|            |   Rows | First date   | Last date   |
|:-----------|-------:|:-------------|:------------|
| Train      | 884333 | 2012-03-29   | 2019-12-02  |
| Validation | 235132 | 2020-01-02   | 2021-12-02  |
| Test       | 495622 | 2022-01-03   | 2025-12-30  |

## 1A. Classification: will the stock rise over the next 5 days?

Share of up moves: train 55.8%, test 53.2%. Model chosen on validation AUC: **Logistic regression** (test AUC 0.5212, accuracy 0.5314).

Validation:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5572 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5576 |              0.5028 | 0.538  |               0.0024 |                    0.9791 |
| Decision tree (depth 3) |     0.5543 |              0.5026 | 0.5297 |               0      |                    0.9524 |
| Random forest           |     0.558  |              0.5016 | 0.5302 |               0.002  |                    0.9921 |
| Gradient boosting       |     0.5523 |              0.5118 | 0.5116 |               0.0095 |                    0.8549 |

Test (models refitted on train + validation):

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5316 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5314 |              0.5008 | 0.5212 |              -0.0082 |                    0.9851 |
| Decision tree (depth 3) |     0.5333 |              0.5026 | 0.5235 |               0      |                    0.9869 |
| Random forest           |     0.5311 |              0.4998 | 0.5147 |              -0.0065 |                    0.9951 |
| Gradient boosting       |     0.5223 |              0.4961 | 0.5067 |              -0.0073 |                    0.9137 |

![AUC](figures/classification_auc.png)

![Importance A](figures/feature_importance.png)

## 1B. Classification: will the stock beat the median stock over the next 5 days?

Market-wide moves cancel out of this target, so it measures stock-picking skill, which is what a ranking strategy needs. The key metric is the mean daily rank IC: the Spearman correlation between the model's scores and the realised 5-day returns across stocks on each day, averaged over days. 0 means no skill.

Model chosen on validation IC: **Logistic regression** (validation IC 0.0194, test IC 0.0138).

Validation:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.4992 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.503  |              0.5031 | 0.5088 |               0.0194 |                    0.5459 |
| Decision tree (depth 3) |     0.5004 |              0.5007 | 0.5043 |               0.0058 |                    0.6723 |
| Random forest           |     0.4997 |              0.4999 | 0.5041 |               0.0149 |                    0.6383 |
| Gradient boosting       |     0.5033 |              0.5033 | 0.5063 |               0.0153 |                    0.5467 |

Test:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.4996 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5043 |              0.5042 | 0.506  |               0.0138 |                    0.4295 |
| Decision tree (depth 3) |     0.4982 |              0.4984 | 0.4996 |               0.0019 |                    0.8223 |
| Random forest           |     0.5014 |              0.5015 | 0.5039 |               0.0129 |                    0.5464 |
| Gradient boosting       |     0.4999 |              0.4999 | 0.5002 |               0.0015 |                    0.5435 |

Is the chosen model's test IC distinguishable from noise? Daily ICs of 5-day returns overlap, so the t-statistic uses every 5th day only: mean IC 0.0084, **t = 0.59** (n = 200). |t| < 2: no statistically reliable stock-picking signal.

|   Year |   Mean daily rank IC |
|-------:|---------------------:|
|   2022 |               0.0046 |
|   2023 |               0.0169 |
|   2024 |               0.0072 |
|   2025 |               0.027  |

![IC](figures/relative_ic.png)

![Importance B](figures/feature_importance_relative.png)

## 2. Backtest of both signals (test period)

Long-only, top 30% of stocks by model score, equal weight, rebalanced every 5 days, 10 bps cost per unit of turnover.

| Strategy                           |   Total return |   CAGR |   Annual volatility |   Sharpe (rf = 0) |   Max drawdown |   Annual turnover |
|:-----------------------------------|---------------:|-------:|--------------------:|------------------:|---------------:|------------------:|
| Model A: top 30% by P(up)          |         0.1227 | 0.0297 |              0.1676 |            0.2582 |        -0.2332 |           51.2841 |
| Model B: top 30% by P(beat median) |         0.5099 | 0.1098 |              0.2491 |            0.5422 |        -0.2955 |           41.5871 |
| Equal-weight benchmark             |         0.5731 | 0.1213 |              0.1778 |            0.7328 |        -0.2046 |            0.2599 |
| Random top 30% (sanity check)      |         0.2354 | 0.0549 |              0.1792 |            0.3876 |        -0.2076 |           71.0301 |

![Equity](figures/backtest_equity.png)

## 3. Regression: next-20-day realised volatility

Features selected by forward selection with date-based cross-validation on training data only: `range_20, vol_60, ma_gap_20, rel_ret_20, volume_z_20`.

| Model                                     |   R2 (log vol) |   RMSE (vol) |   MAE (vol) |
|:------------------------------------------|---------------:|-------------:|------------:|
| Persistence: next vol = vol_20 (baseline) |         0.1136 |       0.1601 |      0.1044 |
| Linear regression (all features)          |         0.4856 |       0.1254 |      0.0769 |
| Linear regression (selected features)     |         0.4572 |       0.129  |      0.0792 |
| Gradient boosting                         |         0.4366 |       0.1342 |      0.0823 |

![Volatility](figures/volatility_forecast.png)

## 4. Clustering stocks by return correlation

Each stock is described by its correlations with every other stock over the training period. Sector labels are used only to score the clusters: ARI = 1 means the clusters match sectors exactly; 0 means no better than chance.

With many stocks, the market factor dominates raw correlations and clusters sort stocks by beta. Removing each stock's market exposure first (r - beta x market) lets industry structure show through:

| Input                   |   k by silhouette |   ARI at that k |   ARI at k = 11 (number of sectors) |
|:------------------------|------------------:|----------------:|------------------------------------:|
| Raw returns             |                 2 |          0.0902 |                              0.2456 |
| Market-adjusted returns |                 2 |          0.0704 |                              0.4717 |

Results for market-adjusted returns:

| Algorithm                      | Parameters                 |   Clusters |   Noise |   ARI vs sectors |
|:-------------------------------|:---------------------------|-----------:|--------:|-----------------:|
| K-Means, k by silhouette       | k = 2                      |          2 |       0 |           0.0704 |
| K-Means, k = number of sectors | k = 11                     |         11 |       0 |           0.4717 |
| DBSCAN                         | eps = 0.8, min_samples = 4 |          4 |      88 |           0.0599 |

|   k |   Silhouette |   ARI vs sectors |
|----:|-------------:|-----------------:|
|   2 |       0.2041 |           0.0704 |
|   3 |       0.1727 |           0.1501 |
|   4 |       0.1626 |           0.2048 |
|   5 |       0.1614 |           0.261  |
|   6 |       0.169  |           0.3627 |
|   7 |       0.1754 |           0.4039 |
|   8 |       0.1801 |           0.4612 |
|   9 |       0.1803 |           0.4348 |
|  10 |       0.1713 |           0.4345 |
|  11 |       0.1672 |           0.4717 |
|  12 |       0.1668 |           0.4634 |
|  13 |       0.1664 |           0.5153 |
|  14 |       0.1693 |           0.4467 |
|  15 |       0.1724 |           0.4985 |

![Clusters](figures/clusters.png)
