"""Three modelling tasks on the same panel:

1. Classification: will a stock rise over the next `horizon` days?
2. Regression: what will its realised volatility be over the next 20 days?
3. Clustering: which stocks behave alike, and do the groups match sectors?
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score,
                             balanced_accuracy_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score,
                             silhouette_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .features import FEATURES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def date_folds(index, n_splits=5, gap_days=20):
    """Expanding-window folds split by date (not by row).

    Each fold trains on earlier dates and validates on the next block.
    `gap_days` trading days are dropped between them so that
    forward-looking targets cannot overlap.
    """
    dates = index.get_level_values("date")
    unique = pd.DatetimeIndex(dates.unique()).sort_values()
    blocks = np.array_split(np.arange(len(unique)), n_splits + 1)
    for i in range(1, n_splits + 1):
        train_last = blocks[i - 1][-1] - gap_days
        if train_last <= 0:
            continue
        train_mask = dates <= unique[train_last]
        val_mask = dates.isin(unique[blocks[i]])
        yield np.where(train_mask)[0], np.where(val_mask)[0]


# ---------------------------------------------------------------------------
# 1. Classification
# ---------------------------------------------------------------------------

def classifiers(random_state=42, n_rows=0):
    # On large universes, each tree sees a random 200,000 rows to keep the
    # run time reasonable. Small datasets use every row.
    rf_rows = 200_000 / n_rows if n_rows > 200_000 else None
    return {
        "Always up (baseline)": DummyClassifier(strategy="constant", constant=1),
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)
        ),
        "Decision tree (depth 3)": DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=500, random_state=random_state
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=300,
            max_features="sqrt", max_samples=rf_rows, n_jobs=-1,
            random_state=random_state
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200,
            min_samples_leaf=500, l2_regularization=1.0,
            random_state=random_state
        ),
    }


def rank_ic_series(scores, forward_returns):
    """Per-date Spearman correlation between the scores and the realised
    forward returns of the stocks on that date. A date on which every
    stock gets the same score counts as 0."""
    frame = pd.DataFrame({"score": scores, "ret": forward_returns}).dropna()
    dates = frame.index.get_level_values("date")
    ranks = frame.groupby(dates).rank()
    # Pearson correlation of ranks within each date, computed without a
    # Python loop so that it stays fast for hundreds of stocks.
    centred = ranks - ranks.groupby(dates).transform("mean")
    cov = (centred["score"] * centred["ret"]).groupby(dates).mean()
    var_score = (centred["score"] ** 2).groupby(dates).mean()
    var_ret = (centred["ret"] ** 2).groupby(dates).mean()
    ic = cov / np.sqrt(var_score * var_ret)
    ic[var_score <= 1e-12] = 0.0
    ic.index.name = "date"
    return ic.fillna(0.0)


def daily_rank_ic(scores, forward_returns):
    """Mean daily rank IC: the standard measure of a stock-ranking signal."""
    return rank_ic_series(scores, forward_returns).mean()


def ic_summary(scores, forward_returns, horizon=5):
    """IC by year, plus a t-statistic computed on every `horizon`-th day.

    Daily ICs of 5-day returns overlap, which overstates significance, so
    the t-statistic uses non-overlapping dates only. |t| < 2 means the
    signal cannot be distinguished from noise.
    """
    ic = rank_ic_series(scores, forward_returns)
    by_year = ic.groupby(ic.index.year).mean().rename("Mean daily rank IC")
    by_year.index.name = "Year"
    independent = ic.iloc[::horizon]
    t_stat = independent.mean() / independent.std() * np.sqrt(len(independent))
    return by_year, {"mean": independent.mean(), "t": t_stat, "n": len(independent)}


def _classification_scores(frame, target, prob):
    y_true = frame[target]
    pred = (prob >= 0.5).astype(float)
    auc = roc_auc_score(y_true, prob) if len(np.unique(prob)) > 1 else 0.5
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced accuracy": balanced_accuracy_score(y_true, pred),
        "AUC": auc,
        "Mean daily rank IC": daily_rank_ic(pd.Series(prob, index=frame.index),
                                            frame["fwd_ret"]),
        "Predicted positive rate": pred.mean(),
    }


def run_classification(train, val, test, target="target_up", select_by="AUC",
                       random_state=42, features=None):
    """Fit every model on train, choose one by a validation metric, then
    refit on train + validation and score once on the test set."""
    cols = list(features or FEATURES)
    def labelled(frame):
        frame = frame.dropna(subset=[target]).copy()
        frame[target] = frame[target].astype(int)
        return frame

    train, val, test = labelled(train), labelled(val), labelled(test)

    rows = []
    for name, model in classifiers(random_state, len(train)).items():
        model.fit(train[cols], train[target])
        prob = model.predict_proba(val[cols])[:, 1]
        rows.append({"Model": name, **_classification_scores(val, target, prob)})
    val_table = pd.DataFrame(rows).set_index("Model")

    candidates = val_table.drop(index="Always up (baseline)")
    best_name = candidates[select_by].idxmax()

    train_val = pd.concat([train, val])
    test_rows = []
    fitted = {}
    for name, model in classifiers(random_state, len(train_val)).items():
        model.fit(train_val[cols], train_val[target])
        prob = model.predict_proba(test[cols])[:, 1]
        fitted[name] = model
        test_rows.append({"Model": name, **_classification_scores(test, target, prob)})
    test_table = pd.DataFrame(test_rows).set_index("Model")

    best_model = fitted[best_name]
    test_prob = pd.Series(
        best_model.predict_proba(test[cols])[:, 1], index=test.index,
        name="prob_up"
    )
    return {
        "val_table": val_table,
        "test_table": test_table,
        "best_name": best_name,
        "best_model": best_model,
        "test_prob": test_prob,
        "target": target,
        "select_by": select_by,
        "positive_rate_train": train[target].mean(),
        "positive_rate_test": test[target].mean(),
    }


def feature_importance(model, frame, target, n_repeats=3, random_state=42):
    """Permutation importance (drop in AUC) on a given frame."""
    from sklearn.inspection import permutation_importance

    frame = frame.dropna(subset=[target]).copy()
    frame[target] = frame[target].astype(int)
    sample = frame.sample(min(len(frame), 20000), random_state=random_state)
    result = permutation_importance(
        model, sample[FEATURES], sample[target], scoring="roc_auc",
        n_repeats=n_repeats, random_state=random_state, n_jobs=-1
    )
    return pd.Series(result.importances_mean, index=FEATURES).sort_values()


# ---------------------------------------------------------------------------
# 2. Volatility regression
# ---------------------------------------------------------------------------

LOG_FEATURES = ["vol_20", "vol_60", "mkt_vol_20", "range_20"]


def vol_design(frame):
    """Volatility is right-skewed, so volatility-type inputs and the target
    are modelled in logs."""
    X = frame[FEATURES].copy()
    for column in LOG_FEATURES:
        X[column] = np.log(X[column].clip(lower=1e-6))
    return X


def forward_selection(X, y, max_features=8, min_gain=0.002, gap_days=20):
    """Greedy forward selection using date-based CV on training data only."""
    folds = list(date_folds(X.index, n_splits=5, gap_days=gap_days))
    selected, history = [], []
    best_score = np.inf
    while len(selected) < max_features:
        scores = {}
        for feature in [f for f in X.columns if f not in selected]:
            columns = selected + [feature]
            errors = []
            for train_idx, val_idx in folds:
                model = LinearRegression().fit(X.iloc[train_idx][columns], y.iloc[train_idx])
                pred = model.predict(X.iloc[val_idx][columns])
                errors.append(np.sqrt(mean_squared_error(y.iloc[val_idx], pred)))
            scores[feature] = np.mean(errors)
        feature, score = min(scores.items(), key=lambda item: item[1])
        if best_score - score < min_gain * best_score and selected:
            break
        selected.append(feature)
        best_score = score
        history.append({"Step": len(selected), "Added": feature, "CV RMSE (log vol)": score})
    return selected, pd.DataFrame(history)


def _vol_scores(actual_log, predicted_log):
    actual, predicted = np.exp(actual_log), np.exp(predicted_log)
    return {
        "R2 (log vol)": r2_score(actual_log, predicted_log),
        "RMSE (vol)": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE (vol)": mean_absolute_error(actual, predicted),
    }


def run_vol_regression(train, test, gap_days=20, random_state=42):
    train = train.dropna(subset=["fwd_vol"])
    test = test.dropna(subset=["fwd_vol"])
    X_train, X_test = vol_design(train), vol_design(test)
    y_train = np.log(train["fwd_vol"].clip(lower=1e-6))
    y_test = np.log(test["fwd_vol"].clip(lower=1e-6))

    selected, history = forward_selection(X_train, y_train, gap_days=gap_days)

    linear_all = LinearRegression().fit(X_train, y_train)
    linear_sel = LinearRegression().fit(X_train[selected], y_train)
    boosting = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=300,
        min_samples_leaf=300, random_state=random_state
    ).fit(X_train, y_train)

    predictions = {
        "Persistence: next vol = vol_20 (baseline)": X_test["vol_20"],
        "Linear regression (all features)": linear_all.predict(X_test),
        "Linear regression (selected features)": linear_sel.predict(X_test[selected]),
        "Gradient boosting": boosting.predict(X_test),
    }
    table = pd.DataFrame(
        {name: _vol_scores(y_test, pred) for name, pred in predictions.items()}
    ).T
    table.index.name = "Model"

    coefficients = pd.Series(linear_sel.coef_, index=selected, name="Coefficient")
    return {
        "table": table,
        "selected": selected,
        "history": history,
        "coefficients": coefficients,
        "actual": np.exp(y_test),
        "predicted": pd.Series(np.exp(predictions["Linear regression (selected features)"]),
                               index=test.index),
    }


# ---------------------------------------------------------------------------
# 3. Clustering
# ---------------------------------------------------------------------------

def market_adjusted(returns):
    """Remove each stock's exposure to the equal-weight market return.

    With many stocks, the market factor dominates every correlation, so
    clusters end up sorting stocks by beta rather than by industry. The
    residual return r_i - beta_i * market keeps what is specific to a
    stock and its industry.
    """
    market = returns.mean(axis=1)
    beta = returns.apply(lambda stock: stock.cov(market) / market[stock.notna()].var())
    return returns - np.outer(market, beta)


def _kmeans_scan(X, true_sectors, max_k, random_state):
    rows = []
    for k in range(2, min(max_k + 1, len(X))):
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(X)
        rows.append({
            "k": k,
            "Silhouette": silhouette_score(X, labels),
            "ARI vs sectors": adjusted_rand_score(true_sectors, labels),
        })
    return pd.DataFrame(rows).set_index("k")


def run_clustering(prices, end_date, sectors, random_state=42):
    """Cluster stocks by the correlation of their daily returns, using data
    up to `end_date` only. Sector labels are used only to evaluate.

    Two choices of k are reported: the one the silhouette score prefers
    (what the data suggests on its own), and k = number of sectors (a direct
    test of whether the clusters can recover the sectors).
    """
    close = prices["close"].unstack("ticker")
    returns = close.loc[:end_date].pct_change().dropna(how="all")
    returns = returns.dropna(axis=1, thresh=int(0.9 * len(returns)))
    tickers = returns.columns.tolist()
    true_sectors = [sectors.get(t, "Other") for t in tickers]
    n_sectors = len(set(true_sectors))
    # Try k up to a few more than the number of sectors (at least 10).
    max_k = max(10, n_sectors + 4)

    comparison_rows, fitted = [], {}
    for name, frame in [("Raw returns", returns),
                        ("Market-adjusted returns", market_adjusted(returns))]:
        corr = frame.corr()
        # Each stock is described by its correlations with every stock.
        X = StandardScaler().fit_transform(corr.to_numpy())
        k_table = _kmeans_scan(X, true_sectors, max_k, random_state)
        best_k = int(k_table["Silhouette"].idxmax())
        comparison_rows.append({
            "Input": name,
            "k by silhouette": best_k,
            "ARI at that k": k_table.loc[best_k, "ARI vs sectors"],
            f"ARI at k = {n_sectors} (number of sectors)": k_table.loc[n_sectors, "ARI vs sectors"],
        })
        fitted[name] = (corr, X, k_table, best_k)
    comparison = pd.DataFrame(comparison_rows).set_index("Input")

    corr, X, k_table, best_k = fitted["Market-adjusted returns"]
    labels_best = KMeans(n_clusters=best_k, n_init=10,
                         random_state=random_state).fit_predict(X)
    labels_sectors = KMeans(n_clusters=n_sectors, n_init=10,
                            random_state=random_state).fit_predict(X)

    # DBSCAN on correlation distance (1 - correlation).
    distance = (1 - corr).clip(lower=0).to_numpy()
    db_rows = []
    for eps in np.round(np.arange(0.30, 0.96, 0.05), 2):
        for min_samples in (2, 3, 4):
            labels = DBSCAN(eps=eps, min_samples=min_samples,
                            metric="precomputed").fit_predict(distance)
            assigned = labels != -1
            n_clusters = len(set(labels[assigned]))
            score = np.nan
            if 2 <= n_clusters < assigned.sum():
                score = silhouette_score(distance[np.ix_(assigned, assigned)],
                                         labels[assigned], metric="precomputed")
            db_rows.append({
                "eps": eps, "min_samples": min_samples, "Clusters": n_clusters,
                "Noise": int((~assigned).sum()), "Silhouette (non-noise)": score,
            })
    db_table = pd.DataFrame(db_rows)
    usable = db_table[(db_table["Noise"] <= 0.2 * len(tickers))].dropna()
    if usable.empty:
        usable = db_table.dropna()
    best_db = usable.sort_values("Silhouette (non-noise)", ascending=False).iloc[0]
    db_labels = DBSCAN(eps=best_db["eps"], min_samples=int(best_db["min_samples"]),
                       metric="precomputed").fit_predict(distance)

    coords = PCA(n_components=2, random_state=random_state).fit_transform(X)
    assignments = pd.DataFrame({
        "Sector": true_sectors,
        "K-Means (k = sectors)": labels_sectors,
        "K-Means (silhouette k)": labels_best,
        "DBSCAN cluster": db_labels,
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
    }, index=pd.Index(tickers, name="Ticker"))

    summary = pd.DataFrame([
        {"Algorithm": "K-Means, k by silhouette", "Parameters": f"k = {best_k}",
         "Clusters": best_k, "Noise": 0,
         "ARI vs sectors": adjusted_rand_score(true_sectors, labels_best)},
        {"Algorithm": "K-Means, k = number of sectors", "Parameters": f"k = {n_sectors}",
         "Clusters": n_sectors, "Noise": 0,
         "ARI vs sectors": adjusted_rand_score(true_sectors, labels_sectors)},
        {"Algorithm": "DBSCAN",
         "Parameters": f"eps = {best_db['eps']}, min_samples = {int(best_db['min_samples'])}",
         "Clusters": int(best_db["Clusters"]), "Noise": int(best_db["Noise"]),
         "ARI vs sectors": adjusted_rand_score(true_sectors, db_labels)},
    ]).set_index("Algorithm")

    return {
        "k_table": k_table, "best_k": best_k, "n_sectors": n_sectors,
        "comparison": comparison, "db_table": db_table,
        "summary": summary, "assignments": assignments, "corr": corr,
    }
