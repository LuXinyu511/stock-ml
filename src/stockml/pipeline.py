"""End-to-end run: data -> features -> three models -> backtest -> report.

Usage:
    python run.py                     # real data from Yahoo Finance
    python run.py --source synthetic  # offline demo on simulated prices
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import plots
from .backtest import compare_strategies
from .config import Config
from .data import load_prices
from .features import build_panel, time_split
from .models import (feature_importance, ic_summary, run_classification,
                     run_clustering, run_vol_regression)
from .universe import load_universe


def _md(table, digits=4):
    return table.round(digits).to_markdown()


def run(config, source="yfinance", refresh=False, universe="core36"):
    started = time.time()
    sectors = load_universe(universe, config.cache_dir)
    config.tickers = list(sectors)
    report_dir = Path(config.report_dir)
    figure_dir = report_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading prices ({source}) ...")
    prices = load_prices(config.tickers, config.start, config.end, source=source,
                         cache_dir=config.cache_dir, refresh=refresh)
    tickers = prices.index.get_level_values("ticker").unique().tolist()
    print(f"      {len(tickers)} tickers, {len(prices):,} rows")

    print("[2/7] Building features ...")
    panel = build_panel(prices, config.horizon, config.vol_horizon)
    embargo = max(config.horizon, config.vol_horizon)
    train, val, test = time_split(panel, config.train_end, config.val_end, embargo=embargo)
    split_table = pd.DataFrame({
        part: {
            "Rows": len(frame),
            "First date": frame.index.get_level_values("date").min().date(),
            "Last date": frame.index.get_level_values("date").max().date(),
        }
        for part, frame in [("Train", train), ("Validation", val), ("Test", test)]
    }).T
    print(split_table.to_string())

    print("[3/7] Classification A: will the stock rise over the next 5 days? ...")
    clf = run_classification(train, val, test, target="target_up", select_by="AUC",
                             random_state=config.random_state)
    print(clf["test_table"].round(4).to_string())
    importances = feature_importance(clf["best_model"], test, "target_up",
                                     random_state=config.random_state)

    print("[4/7] Classification B: will the stock beat the median stock? ...")
    rel = run_classification(train, val, test, target="target_outperform",
                             select_by="Mean daily rank IC",
                             random_state=config.random_state)
    print(rel["test_table"].round(4).to_string())
    rel_importances = feature_importance(rel["best_model"], test, "target_outperform",
                                         random_state=config.random_state)
    ic_by_year, ic_test = ic_summary(rel["test_prob"], test["fwd_ret"], config.horizon)
    print(f"      test IC t-stat (non-overlapping): {ic_test['t']:.2f}")

    print("[5/7] Regression: 20-day volatility ...")
    train_val = pd.concat([train, val])
    vol = run_vol_regression(train_val, test, gap_days=config.vol_horizon,
                             random_state=config.random_state)
    print(vol["table"].round(4).to_string())

    print("[6/7] Clustering stocks by return correlation ...")
    clu = run_clustering(prices, config.train_end, sectors, config.random_state)
    print(clu["summary"].round(4).to_string())

    print("[7/7] Backtest and report ...")
    name_a = "Model A: top 30% by P(up)"
    name_b = "Model B: top 30% by P(beat median)"
    bt_table, equity = compare_strategies(
        test, {name_a: clf["test_prob"], name_b: rel["test_prob"]},
        cost_bps=config.cost_bps, random_state=config.random_state,
    )
    print(bt_table.round(4).to_string())

    # Save tables.
    clf["val_table"].to_csv(report_dir / "classification_validation.csv")
    clf["test_table"].to_csv(report_dir / "classification_test.csv")
    rel["val_table"].to_csv(report_dir / "relative_validation.csv")
    rel["test_table"].to_csv(report_dir / "relative_test.csv")
    vol["table"].to_csv(report_dir / "volatility_test.csv")
    vol["history"].to_csv(report_dir / "volatility_feature_selection.csv", index=False)
    clu["k_table"].to_csv(report_dir / "kmeans_tuning.csv")
    clu["db_table"].to_csv(report_dir / "dbscan_tuning.csv", index=False)
    clu["assignments"].to_csv(report_dir / "cluster_assignments.csv")
    bt_table.to_csv(report_dir / "backtest.csv")
    equity.to_csv(report_dir / "equity_curves.csv")

    # Figures.
    plots.classification_metric(
        clf["val_table"], clf["test_table"], "AUC",
        "A. Will it rise over 5 days? Validation and test AUC",
        figure_dir / "classification_auc.png",
    )
    plots.classification_metric(
        rel["val_table"], rel["test_table"], "Mean daily rank IC",
        "B. Will it beat the median stock? Mean daily rank IC",
        figure_dir / "relative_ic.png", no_skill=0.0, span=0.05,
    )
    plots.importance(importances, f"A. Permutation importance: {clf['best_name']} (test)",
                     figure_dir / "feature_importance.png")
    plots.importance(rel_importances, f"B. Permutation importance: {rel['best_name']} (test)",
                     figure_dir / "feature_importance_relative.png")
    plots.equity_curves(equity, figure_dir / "backtest_equity.png")
    example = "AAPL" if "AAPL" in tickers else tickers[0]
    plots.vol_forecast(vol["actual"], vol["predicted"], example, figure_dir / "volatility_forecast.png")
    plots.clusters(clu["assignments"], figure_dir / "clusters.png")

    # Markdown report.
    best = clf["test_table"].loc[clf["best_name"]]
    best_rel = rel["test_table"].loc[rel["best_name"]]
    val_rel = rel["val_table"].loc[rel["best_name"]]
    baseline_vol = vol["table"].iloc[0]
    selected_vol = vol["table"].loc["Linear regression (selected features)"]
    lines = [
        "# Results",
        "",
        f"Data source: **{source}**. Universe: {universe}, {len(tickers)} stocks. "
        f"Run time: {time.time() - started:.0f} s.",
        "",
        *([
            "> **Simulated prices.** These results only demonstrate the pipeline; "
            "they say nothing about real markets.",
            "",
        ] if source == "synthetic" else []),
        "## Chronological split",
        "",
        f"An embargo of {embargo} trading days separates each period, because "
        "the targets look forward.",
        "",
        split_table.to_markdown(),
        "",
        "## 1A. Classification: will the stock rise over the next 5 days?",
        "",
        f"Share of up moves: train {clf['positive_rate_train']:.1%}, "
        f"test {clf['positive_rate_test']:.1%}. Model chosen on validation AUC: "
        f"**{clf['best_name']}** (test AUC {best['AUC']:.4f}, accuracy {best['Accuracy']:.4f}).",
        "",
        "Validation:",
        "",
        _md(clf["val_table"]),
        "",
        "Test (models refitted on train + validation):",
        "",
        _md(clf["test_table"]),
        "",
        "![AUC](figures/classification_auc.png)",
        "",
        "![Importance A](figures/feature_importance.png)",
        "",
        "## 1B. Classification: will the stock beat the median stock over the next 5 days?",
        "",
        "Market-wide moves cancel out of this target, so it measures stock-picking "
        "skill, which is what a ranking strategy needs. The key metric is the mean "
        "daily rank IC: the Spearman correlation between the model's scores and the "
        "realised 5-day returns across stocks on each day, averaged over days. "
        "0 means no skill.",
        "",
        f"Model chosen on validation IC: **{rel['best_name']}** "
        f"(validation IC {val_rel['Mean daily rank IC']:.4f}, "
        f"test IC {best_rel['Mean daily rank IC']:.4f}).",
        "",
        "Validation:",
        "",
        _md(rel["val_table"]),
        "",
        "Test:",
        "",
        _md(rel["test_table"]),
        "",
        "Is the chosen model's test IC distinguishable from noise? Daily ICs of "
        "5-day returns overlap, so the t-statistic uses every "
        f"{config.horizon}th day only: mean IC {ic_test['mean']:.4f}, "
        f"**t = {ic_test['t']:.2f}** (n = {ic_test['n']}). "
        + ("|t| < 2: no statistically reliable stock-picking signal."
           if abs(ic_test["t"]) < 2 else "|t| >= 2: statistically significant at about 5%."),
        "",
        _md(ic_by_year.to_frame()),
        "",
        "![IC](figures/relative_ic.png)",
        "",
        "![Importance B](figures/feature_importance_relative.png)",
        "",
        "## 2. Backtest of both signals (test period)",
        "",
        f"Long-only, top 30% of stocks by model score, equal weight, rebalanced "
        f"every {config.horizon} days, {config.cost_bps:.0f} bps cost per unit of turnover.",
        "",
        _md(bt_table),
        "",
        "![Equity](figures/backtest_equity.png)",
        "",
        "## 3. Regression: next-20-day realised volatility",
        "",
        "Features selected by forward selection with date-based cross-validation "
        f"on training data only: `{', '.join(vol['selected'])}`.",
        "",
        _md(vol["table"]),
        "",
        "![Volatility](figures/volatility_forecast.png)",
        "",
        "## 4. Clustering stocks by return correlation",
        "",
        "Each stock is described by its correlations with every other stock over the "
        "training period. Sector labels are used only to score the clusters: "
        "ARI = 1 means the clusters match sectors exactly; 0 means no better than chance.",
        "",
        "With many stocks, the market factor dominates raw correlations and clusters "
        "sort stocks by beta. Removing each stock's market exposure first "
        "(r - beta x market) lets industry structure show through:",
        "",
        _md(clu["comparison"]),
        "",
        "Results for market-adjusted returns:",
        "",
        _md(clu["summary"]),
        "",
        _md(clu["k_table"]),
        "",
        "![Clusters](figures/clusters.png)",
        "",
    ]
    (report_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")

    def sharpe(row):
        return round(float(bt_table.loc[row, "Sharpe (rf = 0)"]), 3)

    headline = {
        "source": source,
        "universe": universe,
        "n_stocks": len(tickers),
        "direction_classifier": clf["best_name"],
        "direction_test_auc": round(float(best["AUC"]), 4),
        "direction_test_accuracy": round(float(best["Accuracy"]), 4),
        "relative_classifier": rel["best_name"],
        "relative_val_ic": round(float(val_rel["Mean daily rank IC"]), 4),
        "relative_test_ic": round(float(best_rel["Mean daily rank IC"]), 4),
        "relative_test_ic_t": round(float(ic_test["t"]), 2),
        "sharpe_model_a": sharpe(name_a),
        "sharpe_model_b": sharpe(name_b),
        "sharpe_benchmark": sharpe("Equal-weight benchmark"),
        "vol_r2_baseline": round(float(baseline_vol["R2 (log vol)"]), 4),
        "vol_r2_selected": round(float(selected_vol["R2 (log vol)"]), 4),
        "kmeans_k_silhouette": clu["best_k"],
        "kmeans_ari_silhouette_k": round(float(
            clu["summary"].loc["K-Means, k by silhouette", "ARI vs sectors"]), 4),
        "kmeans_ari_k_sectors": round(float(
            clu["summary"].loc["K-Means, k = number of sectors", "ARI vs sectors"]), 4),
        "kmeans_ari_k_sectors_raw": round(float(clu["comparison"].iloc[0, 2]), 4),
    }
    (report_dir / "headline.json").write_text(json.dumps(headline, indent=2))
    print(json.dumps(headline, indent=2))
    print(f"Report written to {report_dir / 'results.md'}")
    return headline


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stock Master ML pipeline")
    parser.add_argument("--source", choices=["yfinance", "synthetic"], default="yfinance")
    parser.add_argument("--universe", choices=["core36", "sp500"], default="core36",
                        help="core36: 36 stocks in 6 sectors; sp500: current S&P 500 members")
    parser.add_argument("--refresh", action="store_true", help="re-download cached prices")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--report-dir", default=None)
    args = parser.parse_args(argv)

    config = Config()
    if args.start:
        config.start = args.start
    if args.end:
        config.end = args.end
    if args.report_dir:
        config.report_dir = args.report_dir
    elif args.universe != "core36":
        config.report_dir = f"reports_{args.universe}"
    run(config, source=args.source, refresh=args.refresh, universe=args.universe)


if __name__ == "__main__":
    main()
