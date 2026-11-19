# Results

Data source: **synthetic**. Universe: core36, 36 stocks. Run time: 57 s.

> **Simulated prices.** These results only demonstrate the pipeline; they say nothing about real markets.

## Chronological split

An embargo of 20 trading days separates each period, because the targets look forward.

|            |   Rows | First date   | Last date   |
|:-----------|-------:|:-------------|:------------|
| Train      |  72252 | 2012-03-26   | 2019-12-03  |
| Validation |  18108 | 2020-01-01   | 2021-12-03  |
| Test       |  37548 | 2022-01-03   | 2025-12-31  |

## 1A. Classification: will the stock rise over the next 5 days?

Share of up moves: train 51.5%, test 52.4%. Model chosen on validation AUC: **Gradient boosting** (test AUC 0.4842, accuracy 0.4847).

Validation:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5    |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.4731 |              0.4731 | 0.4694 |              -0.011  |                    0.6856 |
| Decision tree (depth 3) |     0.4865 |              0.4865 | 0.4858 |               0      |                    0.5964 |
| Random forest           |     0.4987 |              0.4987 | 0.4866 |              -0.0062 |                    0.8093 |
| Gradient boosting       |     0.5018 |              0.5018 | 0.5027 |              -0.0219 |                    0.6181 |

Test (models refitted on train + validation):

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5242 |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5009 |              0.4917 | 0.4932 |               0.0054 |                    0.6879 |
| Decision tree (depth 3) |     0.4915 |              0.4818 | 0.4976 |               0      |                    0.6985 |
| Random forest           |     0.4822 |              0.4691 | 0.4646 |               0.0011 |                    0.7685 |
| Gradient boosting       |     0.4847 |              0.4784 | 0.4842 |              -0.0018 |                    0.6293 |

![AUC](figures/classification_auc.png)

![Importance A](figures/feature_importance.png)

## 1B. Classification: will the stock beat the median stock over the next 5 days?

Market-wide moves cancel out of this target, so it measures stock-picking skill, which is what a ranking strategy needs. The key metric is the mean daily rank IC: the Spearman correlation between the model's scores and the realised 5-day returns across stocks on each day, averaged over days. 0 means no skill.

Model chosen on validation IC: **Decision tree (depth 3)** (validation IC 0.0071, test IC 0.0156).

Validation:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5    |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.4928 |              0.4928 | 0.4928 |              -0.0177 |                    0.5447 |
| Decision tree (depth 3) |     0.5007 |              0.5007 | 0.5032 |               0.0071 |                    0.8159 |
| Random forest           |     0.4931 |              0.4931 | 0.4912 |              -0.013  |                    0.5413 |
| Gradient boosting       |     0.4938 |              0.4938 | 0.4926 |              -0.013  |                    0.5521 |

Test:

| Model                   |   Accuracy |   Balanced accuracy |    AUC |   Mean daily rank IC |   Predicted positive rate |
|:------------------------|-----------:|--------------------:|-------:|---------------------:|--------------------------:|
| Always up (baseline)    |     0.5    |              0.5    | 0.5    |               0      |                    1      |
| Logistic regression     |     0.5069 |              0.5069 | 0.5109 |               0.0252 |                    0.4687 |
| Decision tree (depth 3) |     0.5043 |              0.5043 | 0.5054 |               0.0156 |                    0.7459 |
| Random forest           |     0.5027 |              0.5027 | 0.5023 |               0.0062 |                    0.5302 |
| Gradient boosting       |     0.5022 |              0.5022 | 0.5063 |               0.0067 |                    0.4927 |

Is the chosen model's test IC distinguishable from noise? Daily ICs of 5-day returns overlap, so the t-statistic uses every 5th day only: mean IC 0.0197, **t = 1.62** (n = 208). |t| < 2: no statistically reliable stock-picking signal.

|   Year |   Mean daily rank IC |
|-------:|---------------------:|
|   2022 |              -0.0004 |
|   2023 |               0.031  |
|   2024 |               0.0156 |
|   2025 |               0.0161 |

![IC](figures/relative_ic.png)

![Importance B](figures/feature_importance_relative.png)

## 2. Backtest of both signals (test period)

Long-only, top 30% of stocks by model score, equal weight, rebalanced every 5 days, 10 bps cost per unit of turnover.

| Strategy                           |   Total return |   CAGR |   Annual volatility |   Sharpe (rf = 0) |   Max drawdown |   Annual turnover |
|:-----------------------------------|---------------:|-------:|--------------------:|------------------:|---------------:|------------------:|
| Model A: top 30% by P(up)          |         0.1702 | 0.0389 |              0.1899 |            0.2957 |        -0.3437 |           61.731  |
| Model B: top 30% by P(beat median) |         0.4567 | 0.0956 |              0.1845 |            0.5873 |        -0.2644 |           24.123  |
| Equal-weight benchmark             |         0.6822 | 0.1346 |              0.1775 |            0.8001 |        -0.2112 |            0.2428 |
| Random top 30% (sanity check)      |         0.2691 | 0.0596 |              0.1853 |            0.4048 |        -0.2376 |           71.6626 |

![Equity](figures/backtest_equity.png)

## 3. Regression: next-20-day realised volatility

Features selected by forward selection with date-based cross-validation on training data only: `vol_20, vol_60, mkt_vol_20`.

| Model                                     |   R2 (log vol) |   RMSE (vol) |   MAE (vol) |
|:------------------------------------------|---------------:|-------------:|------------:|
| Persistence: next vol = vol_20 (baseline) |        -0.1387 |       0.0689 |      0.0541 |
| Linear regression (all features)          |         0.2204 |       0.0578 |      0.0451 |
| Linear regression (selected features)     |         0.2217 |       0.0578 |      0.045  |
| Gradient boosting                         |         0.2091 |       0.0582 |      0.0454 |

![Volatility](figures/volatility_forecast.png)

## 4. Clustering stocks by return correlation

Each stock is described by its correlations with every other stock over the training period. Sector labels are used only to score the clusters: ARI = 1 means the clusters match sectors exactly; 0 means no better than chance.

With many stocks, the market factor dominates raw correlations and clusters sort stocks by beta. Removing each stock's market exposure first (r - beta x market) lets industry structure show through:

| Input                   |   k by silhouette |   ARI at that k |   ARI at k = 6 (number of sectors) |
|:------------------------|------------------:|----------------:|-----------------------------------:|
| Raw returns             |                 7 |          0.9462 |                                  1 |
| Market-adjusted returns |                 6 |          1      |                                  1 |

Results for market-adjusted returns:

| Algorithm                      | Parameters                 |   Clusters |   Noise |   ARI vs sectors |
|:-------------------------------|:---------------------------|-----------:|--------:|-----------------:|
| K-Means, k by silhouette       | k = 6                      |          6 |       0 |           1      |
| K-Means, k = number of sectors | k = 6                      |          6 |       0 |           1      |
| DBSCAN                         | eps = 0.6, min_samples = 2 |          6 |       6 |           0.7746 |

|   k |   Silhouette |   ARI vs sectors |
|----:|-------------:|-----------------:|
|   2 |       0.2011 |           0.2462 |
|   3 |       0.3001 |           0.44   |
|   4 |       0.402  |           0.65   |
|   5 |       0.4981 |           0.8    |
|   6 |       0.5905 |           1      |
|   7 |       0.5123 |           0.9462 |
|   8 |       0.4333 |           0.9103 |
|   9 |       0.43   |           0.903  |
|  10 |       0.344  |           0.8412 |

![Clusters](figures/clusters.png)
