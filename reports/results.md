# Results

Data source: **yfinance**. Universe: core36, 36 stocks. Run time: 59 s.

## Chronological split

An embargo of 20 trading days separates each period, because the targets look forward.

|            |   Rows | First date   | Last date   |
|:-----------|-------:|:-------------|:------------|
| Train      |  69552 | 2012-03-29   | 2019-12-02  |
| Validation |  17460 | 2020-01-02   | 2021-12-02  |
| Test       |  36072 | 2022-01-03   | 2025-12-30  |

## 1A. Classification: will the stock rise over the next 5 days?

Share of up moves: train 55.9%, test 53.7%. Model chosen on validation AUC: **Decision tree (depth 3)** (test AUC 0.5139, accuracy 0.5317).

Validation:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5529 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5519 |              0.5101 | 0.5165 |               0.0155 |                    0.8962 |
| Decision tree (depth 3) |     0.5538 |              0.5051 | 0.5369 |               0.0184 |                    0.9608 |
| Random forest           |     0.5526 |              0.5018 | 0.5302 |               0.0045 |                    0.9802 |
| Gradient boosting       |     0.5505 |              0.513  | 0.5324 |              -0.0129 |                    0.855  |

Test (models refitted on train + validation):

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5371 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5359 |              0.501  | 0.5172 |              -0.0221 |                    0.9696 |
| Decision tree (depth 3) |     0.5317 |              0.507  | 0.5139 |              -0.0117 |                    0.8335 |
| Random forest           |     0.5372 |              0.5025 | 0.5122 |              -0.015  |                    0.9679 |
| Gradient boosting       |     0.5204 |              0.4981 | 0.5079 |              -0.0138 |                    0.801  |

![AUC](figures/classification_auc.png)

![Importance A](figures/feature_importance.png)

## 1B. Classification: will the stock beat the median stock over the next 5 days?

Market-wide moves cancel out of this target, so it measures stock-picking skill, which is what a ranking strategy needs. The key metric is the mean daily rank IC: the Spearman correlation between the model's scores and the realised 5-day returns across stocks on each day, averaged over days. 0 means no skill.

Model chosen on validation IC: **Gradient boosting** (validation IC -0.0176, test IC 0.0126).

Validation:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5    |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.4887 |              0.4887 | 0.491  |              -0.0201 |                    0.5191 |
| Decision tree (depth 3) |     0.4879 |              0.4879 | 0.4864 |              -0.0298 |                    0.6566 |
| Random forest           |     0.4883 |              0.4883 | 0.4821 |              -0.0391 |                    0.6409 |
| Gradient boosting       |     0.4893 |              0.4893 | 0.4937 |              -0.0176 |                    0.5987 |

Test:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5    |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5092 |              0.5092 | 0.512  |               0.033  |                    0.4773 |
| Decision tree (depth 3) |     0.4916 |              0.4916 | 0.494  |              -0.0133 |                    0.8904 |
| Random forest           |     0.4975 |              0.4975 | 0.5001 |               0.011  |                    0.46   |
| Gradient boosting       |     0.4963 |              0.4963 | 0.4998 |               0.0126 |                    0.5062 |

Is the chosen model's test IC distinguishable from noise? Daily ICs of 5-day returns overlap, so the t-statistic uses every 5th day only: mean IC 0.0089, **t = 0.59** (n = 200). |t| < 2: no statistically reliable stock-picking signal.

|   Year |   Mean daily rank IC |
|-------:|---------------------:|
|   2022 |               0.0326 |
|   2023 |               0.0353 |
|   2024 |               0.0027 |
|   2025 |              -0.0208 |

![IC](figures/relative_ic.png)

![Importance B](figures/feature_importance_relative.png)

## 2. Backtest of both signals (test period)

Long-only, top 30% of stocks by model score, equal weight, rebalanced every 5 days, 10 bps cost per unit of turnover.

| Strategy                           |   Total return |   CAGR |   Annual volatility |   Sharpe (rf = 0) |   Max drawdown |   Annual turnover |
|:-----------------------------------|---------------:|-------:|--------------------:|------------------:|---------------:|------------------:|
| Model A: top 30% by P(up)          |         0.1682 | 0.0401 |              0.1627 |            0.3228 |        -0.2323 |           17.9458 |
| Model B: top 30% by P(beat median) |         0.7982 | 0.1599 |              0.1756 |            0.9325 |        -0.1659 |           53.6077 |
| Equal-weight benchmark             |         0.6488 | 0.1347 |              0.1435 |            0.9527 |        -0.1451 |            0.2528 |
| Random top 30% (sanity check)      |         0.1726 | 0.0411 |              0.1557 |            0.3363 |        -0.1874 |           72.0361 |

![Equity](figures/backtest_equity.png)

## 3. Regression: next-20-day realised volatility

Features selected by forward selection with date-based cross-validation on training data only: `range_20, vol_60, volume_z_20, mkt_ret_20`.

| Model                                     |   R2 (log vol) |   RMSE (vol) |   MAE (vol) |
|:------------------------------------------|---------------:|-------------:|------------:|
| Persistence: next vol = vol_20 (baseline) |         0.0953 |       0.1187 |      0.0807 |
| Linear regression (all features)          |         0.4618 |       0.0921 |      0.061  |
| Linear regression (selected features)     |         0.4395 |       0.0946 |      0.0623 |
| Gradient boosting                         |         0.4028 |       0.0998 |      0.0649 |

![Volatility](figures/volatility_forecast.png)

## 4. Clustering stocks by return correlation

Each stock is described by its correlations with every other stock over the training period. Sector labels are used only to score the clusters: ARI = 1 means the clusters match sectors exactly; 0 means no better than chance.

With many stocks, the market factor dominates raw correlations and clusters sort stocks by beta. Removing each stock's market exposure first (r - beta x market) lets industry structure show through:

| Input                   |   k by silhouette |   ARI at that k |   ARI at k = 6 (number of sectors) |
|:------------------------|------------------:|----------------:|-----------------------------------:|
| Raw returns             |                 9 |          0.8492 |                              0.929 |
| Market-adjusted returns |                 8 |          0.9103 |                              1     |

Results for market-adjusted returns:

| Algorithm                      | Parameters                  |   Clusters |   Noise |   ARI vs sectors |
|:-------------------------------|:----------------------------|-----------:|--------:|-----------------:|
| K-Means, k by silhouette       | k = 8                       |          8 |       0 |           0.9103 |
| K-Means, k = number of sectors | k = 6                       |          6 |       0 |           1      |
| DBSCAN                         | eps = 0.75, min_samples = 2 |          6 |       7 |           0.6238 |

|   k |   Silhouette |   ARI vs sectors |
|----:|-------------:|-----------------:|
|   2 |       0.2997 |           0.2661 |
|   3 |       0.347  |           0.4124 |
|   4 |       0.3846 |           0.5979 |
|   5 |       0.4129 |           0.7475 |
|   6 |       0.4125 |           1      |
|   7 |       0.4268 |           0.9462 |
|   8 |       0.4281 |           0.9103 |
|   9 |       0.4108 |           0.8492 |
|  10 |       0.4083 |           0.825  |

![Clusters](figures/clusters.png)
