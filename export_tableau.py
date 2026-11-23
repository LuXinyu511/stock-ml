"""Export tidy CSV files for a Tableau dashboard.

Run `python run.py` (and `python run.py --universe sp500`) first. This script
reads their outputs and the cached prices in data/, rebuilds the per-stock,
per-day predictions that run.py does not save, and writes everything to
tableau_data/ in long format with a `universe` column, so one Tableau
workbook can switch between the 36-stock and S&P 500 results with a filter.

Usage:
    python export_tableau.py                     # both universes
    python export_tableau.py --universe core36   # one universe only
    python export_tableau.py --source synthetic  # offline demo

Nothing here changes the models or the test protocol: the volatility model
uses the features that forward selection already chose (read from
volatility_feature_selection.csv), and the ranking model is the one chosen on
validation (read from headline.json). Both are refitted on train + validation
exactly as in run.py, and the script checks that it reproduces the reported
test R² and IC.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from stockml.config import Config  # noqa: E402
from stockml.data import load_prices  # noqa: E402
from stockml.features import FEATURES, build_panel, time_split  # noqa: E402
from stockml.models import classifiers, rank_ic_series, vol_design  # noqa: E402
from stockml.universe import load_universe  # noqa: E402

UNIVERSE_LABELS = {"core36": "Core 36", "sp500": "S&P 500"}
STRATEGY_SHORT = {
    "Model A: top 30% by P(up)": "Model A (direction)",
    "Model B: top 30% by P(beat median)": "Model B (relative)",
    "Equal-weight benchmark": "Equal-weight benchmark",
    "Random top 30% (sanity check)": "Random top 30%",
}
OUT_DIR = ROOT / "tableau_data"


def report_dir_for(universe, source):
    if source == "synthetic":
        return ROOT / "reports_demo_synthetic"
    return ROOT / ("reports" if universe == "core36" else f"reports_{universe}")


def check(label, reproduced, reported, tol):
    status = "OK" if abs(reproduced - reported) <= tol else "MISMATCH"
    print(f"      {label}: reproduced {reproduced:.4f}, reported {reported:.4f} [{status}]")
    return status == "OK"


def export_universe(universe, source):
    label = UNIVERSE_LABELS[universe]
    report_dir = report_dir_for(universe, source)
    needed = ["headline.json", "volatility_feature_selection.csv", "volatility_test.csv",
              "equity_curves.csv", "backtest.csv", "cluster_assignments.csv"]
    missing = [name for name in needed if not (report_dir / name).exists()]
    if missing:
        flag = "" if universe == "core36" else f" --universe {universe}"
        raise SystemExit(f"{report_dir.name}/ is missing {missing}. Run `python run.py{flag}` first.")

    print(f"[{label}] loading cached prices and rebuilding features ...")
    config = Config()
    sectors = load_universe(universe, str(ROOT / config.cache_dir))
    tickers = list(sectors)
    if source == "yfinance":
        # Use only the cached tickers, exactly the set run.py ended up with
        # (a few recent listings have no history), and never re-download.
        tickers = [t for t in tickers if (ROOT / config.cache_dir / f"{t}.csv").exists()]
    prices = load_prices(tickers, config.start, config.end, source=source,
                         cache_dir=str(ROOT / config.cache_dir))
    panel = build_panel(prices, config.horizon, config.vol_horizon)
    embargo = max(config.horizon, config.vol_horizon)
    train, val, test = time_split(panel, config.train_end, config.val_end, embargo=embargo)
    train_val = pd.concat([train, val])
    headline = json.loads((report_dir / "headline.json").read_text())
    ok = True

    # 1. Volatility forecasts, one row per stock per test day.
    print(f"[{label}] volatility forecasts ...")
    selected = pd.read_csv(report_dir / "volatility_feature_selection.csv")["Added"].tolist()
    fit = train_val.dropna(subset=["fwd_vol"])
    scored = test.dropna(subset=["fwd_vol"])
    model = LinearRegression().fit(vol_design(fit)[selected],
                                   np.log(fit["fwd_vol"].clip(lower=1e-6)))
    log_pred = model.predict(vol_design(scored)[selected])
    log_true = np.log(scored["fwd_vol"].clip(lower=1e-6))
    r2 = 1 - ((log_true - log_pred) ** 2).sum() / ((log_true - log_true.mean()) ** 2).sum()
    ok &= check("vol R² (log)", r2, headline["vol_r2_selected"], 0.001)

    vol = pd.DataFrame({
        "universe": label,
        "date": scored.index.get_level_values("date"),
        "ticker": scored.index.get_level_values("ticker"),
        "actual_vol": scored["fwd_vol"].to_numpy(),
        "predicted_vol": np.exp(log_pred),
        "baseline_vol": scored["vol_20"].to_numpy(),
    })
    vol["sector"] = vol["ticker"].map(sectors).fillna("Other")
    vol["model_abs_error"] = (vol["predicted_vol"] - vol["actual_vol"]).abs()
    vol["baseline_abs_error"] = (vol["baseline_vol"] - vol["actual_vol"]).abs()

    coefficients = pd.DataFrame({
        "universe": label, "feature": selected, "coefficient": model.coef_,
        "selection_step": range(1, len(selected) + 1),
    })

    # 2. Daily rank IC of the ranking model chosen on validation.
    name = headline["relative_classifier"]
    print(f"[{label}] daily rank IC of {name} ...")
    target = "target_outperform"
    labelled_fit = train_val.dropna(subset=[target])
    labelled_test = test.dropna(subset=[target])
    clf = classifiers(config.random_state, len(labelled_fit))[name]
    clf.fit(labelled_fit[FEATURES], labelled_fit[target].astype(int))
    scores = pd.Series(clf.predict_proba(labelled_test[FEATURES])[:, 1], index=labelled_test.index)
    ic = rank_ic_series(scores, labelled_test["fwd_ret"])
    ok &= check("mean daily IC", ic.mean(), headline["relative_test_ic"], 0.002)
    ic_table = pd.DataFrame({
        "universe": label, "date": ic.index, "ic": ic.to_numpy(),
        "non_overlapping": (np.arange(len(ic)) % config.horizon == 0),
        "model": name,
    })

    # 3. Backtest equity curves, long format with drawdowns.
    equity = pd.read_csv(report_dir / "equity_curves.csv", parse_dates=["date"])
    equity = equity.melt(id_vars="date", var_name="strategy_full", value_name="equity")
    equity["strategy"] = equity["strategy_full"].map(STRATEGY_SHORT).fillna(equity["strategy_full"])
    equity = equity.sort_values(["strategy", "date"])
    grouped = equity.groupby("strategy")["equity"]
    equity["drawdown"] = equity["equity"] / grouped.cummax() - 1
    equity["daily_return"] = grouped.pct_change().fillna(equity["equity"] - 1)
    equity.insert(0, "universe", label)

    # 4. Backtest summary table.
    summary = pd.read_csv(report_dir / "backtest.csv")
    summary.insert(1, "strategy", summary["Strategy"].map(STRATEGY_SHORT).fillna(summary["Strategy"]))
    summary.insert(0, "universe", label)

    # 5. Cluster assignments with PCA coordinates.
    clusters = pd.read_csv(report_dir / "cluster_assignments.csv")
    clusters.insert(0, "universe", label)
    for column in ["K-Means (k = sectors)", "K-Means (silhouette k)", "DBSCAN cluster"]:
        clusters[column] = "C" + clusters[column].astype(str)
    clusters["DBSCAN cluster"] = clusters["DBSCAN cluster"].replace("C-1", "Noise")

    # 6. Model comparison for volatility.
    vol_models = pd.read_csv(report_dir / "volatility_test.csv")
    vol_models.insert(0, "universe", label)

    # 7. Headline numbers for KPI tiles.
    kpis = pd.DataFrame([{
        "universe": label,
        "n_stocks": headline["n_stocks"],
        "vol_r2_baseline": headline["vol_r2_baseline"],
        "vol_r2_model": headline["vol_r2_selected"],
        "cluster_ari_raw": headline["kmeans_ari_k_sectors_raw"],
        "cluster_ari_adjusted": headline["kmeans_ari_k_sectors"],
        "ranking_model": name,
        "test_ic": headline["relative_test_ic"],
        "test_ic_t": headline["relative_test_ic_t"],
        "sharpe_model_b": headline["sharpe_model_b"],
        "sharpe_benchmark": headline["sharpe_benchmark"],
    }])

    if not ok:
        print(f"[{label}] WARNING: reproduced numbers differ from the report. "
              "Re-run run.py so that reports/ and data/ are in sync.")
    return {"volatility_forecasts": vol, "volatility_coefficients": coefficients,
            "daily_ic": ic_table, "equity_curves": equity, "backtest_summary": summary,
            "clusters": clusters, "volatility_models": vol_models, "kpis": kpis}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export CSV files for Tableau")
    parser.add_argument("--universe", choices=["all", "core36", "sp500"], default="all")
    parser.add_argument("--source", choices=["yfinance", "synthetic"], default="yfinance")
    args = parser.parse_args(argv)

    universes = ["core36", "sp500"] if args.universe == "all" else [args.universe]
    if args.source == "synthetic":
        universes = ["core36"]
    tables = {}
    for universe in universes:
        for name, frame in export_universe(universe, args.source).items():
            tables.setdefault(name, []).append(frame)

    out = OUT_DIR if args.source == "yfinance" else ROOT / "tableau_data_synthetic"
    out.mkdir(exist_ok=True)
    for name, frames in tables.items():
        frame = pd.concat(frames, ignore_index=True)
        path = out / f"{name}.csv"
        frame.to_csv(path, index=False, float_format="%.6g", date_format="%Y-%m-%d")
        print(f"wrote {path.relative_to(ROOT)} ({len(frame):,} rows)")


if __name__ == "__main__":
    main()
