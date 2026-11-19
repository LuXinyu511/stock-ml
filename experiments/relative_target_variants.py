"""Feature variants tried for the "beat the median stock" target.

All variants are compared on the VALIDATION period only (2020-2021).
The test period is never looked at here, so trying variants does not
leak into the reported test results.

Variants:
  A  raw features (what the main pipeline uses)
  B  within-day percentile ranks of the stock-level features
     (market features are dropped: they are identical across stocks on a day)
  C  B plus 12-1 month momentum (return from 12 months ago to 1 month ago)

Run from the project folder:  python experiments/relative_target_variants.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stockml.config import Config  # noqa: E402
from stockml.data import load_prices  # noqa: E402
from stockml.features import FEATURES, build_panel, time_split  # noqa: E402
from stockml.models import run_classification  # noqa: E402


def main():
    config = Config()
    prices = load_prices(config.tickers, config.start, config.end,
                         cache_dir=config.cache_dir)
    panel = build_panel(prices, config.horizon, config.vol_horizon)

    momentum = prices["close"].groupby(level="ticker").transform(
        lambda close: close.shift(21) / close.shift(252) - 1
    )
    panel["mom_12_1"] = momentum.reindex(panel.index)

    stock_level = [f for f in FEATURES if not f.startswith("mkt_")]
    variants = {
        "A: raw features": (FEATURES, False),
        "B: within-day ranks": (stock_level, True),
        "C: ranks + 12-1 momentum": (stock_level + ["mom_12_1"], True),
    }

    rows = []
    for name, (columns, rank) in variants.items():
        frame = panel.dropna(subset=columns).copy()
        used = columns
        if rank:
            ranked = frame[columns].groupby(level="date").rank(pct=True)
            ranked.columns = [f"{c}_rank" for c in columns]
            frame = frame.join(ranked)
            used = list(ranked.columns)
        train, val, test = time_split(frame, config.train_end, config.val_end, embargo=20)
        result = run_classification(train, val, test, target="target_outperform",
                                    select_by="Mean daily rank IC",
                                    random_state=config.random_state, features=used)
        table = result["val_table"].drop(index="Always up (baseline)")
        for model, row in table.iterrows():
            rows.append({"Variant": name, "Model": model,
                         "Validation IC": row["Mean daily rank IC"],
                         "Validation AUC": row["AUC"]})

    summary = pd.DataFrame(rows).set_index(["Variant", "Model"]).round(4)
    print(summary.to_string())
    out = Path(config.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "relative_variants_validation.csv")


if __name__ == "__main__":
    main()
