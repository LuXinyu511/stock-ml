"""Figures for the report. All functions save a PNG and return its path."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
})


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def classification_metric(val_table, test_table, metric, title, path,
                          no_skill=0.5, span=0.1):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = val_table.index
    y = np.arange(len(names))
    ax.barh(y + 0.2, val_table[metric], height=0.4, label="Validation", color="#9DB4C0")
    ax.barh(y - 0.2, test_table.loc[names, metric], height=0.4, label="Test", color="#2F5D7C")
    ax.axvline(no_skill, color="black", linestyle="--", linewidth=1,
               label=f"No skill ({no_skill:g})")
    ax.set_yticks(y, names)
    values = np.r_[val_table[metric].to_numpy(), test_table[metric].to_numpy()]
    lo = min(no_skill - span / 2, values.min() - span / 10)
    hi = max(no_skill + span, values.max() + span / 10)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(metric)
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _save(fig, path)


def importance(series, title, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(series.index, series.values, color="#2F5D7C")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Drop in AUC when the feature is shuffled")
    ax.set_title(title)
    return _save(fig, path)


def equity_curves(equity, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = {
        "Model A": dict(color="#9DB4C0", linewidth=2),
        "Model B": dict(color="#2F5D7C", linewidth=2),
        "Equal-weight": dict(color="#555555", linewidth=1.5),
        "Random": dict(color="#C0392B", linewidth=1, linestyle="--"),
    }
    for column in equity:
        style = next((s for key, s in styles.items() if column.startswith(key)), {})
        ax.plot(equity.index, equity[column], label=column, **style)
    ax.set_ylabel("Growth of $1 (after costs)")
    ax.set_title("Test-period backtest")
    ax.legend()
    return _save(fig, path)


def vol_forecast(actual, predicted, ticker, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sample = actual.sample(min(len(actual), 5000), random_state=0).index
    axes[0].scatter(actual.loc[sample], predicted.loc[sample], s=5, alpha=0.3, color="#2F5D7C")
    limit = [float(np.nanpercentile(actual, 0.5)) * 0.9,
             float(np.nanpercentile(actual, 99.5))]
    axes[0].plot(limit, limit, color="#C0392B", linestyle="--", linewidth=1)
    axes[0].set_xlim(limit)
    axes[0].set_ylim(limit)
    axes[0].set_xlabel("Actual next-20-day volatility")
    axes[0].set_ylabel("Predicted volatility")
    axes[0].set_title("Test set: predicted vs actual")

    one_actual = actual.xs(ticker, level="ticker")
    one_pred = predicted.xs(ticker, level="ticker")
    axes[1].plot(one_actual.index, one_actual, label="Actual", color="#555555", linewidth=1)
    axes[1].plot(one_pred.index, one_pred, label="Predicted", color="#2F5D7C", linewidth=1.5)
    axes[1].set_title(f"{ticker}: 20-day volatility forecast")
    axes[1].set_ylabel("Annualised volatility")
    axes[1].legend()
    return _save(fig, path)


def clusters(assignments, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, column, title in [
        (axes[0], "Sector", "True sectors (not used for fitting)"),
        (axes[1], "K-Means (k = sectors)", "K-Means clusters (k = number of sectors)"),
    ]:
        groups = sorted(assignments[column].unique())
        cmap = plt.get_cmap("tab10" if len(groups) <= 10 else "tab20")
        for i, group in enumerate(groups):
            members = assignments[assignments[column] == group]
            ax.scatter(members["PC1"], members["PC2"], s=45 if len(assignments) <= 60 else 12,
                       color=cmap(i % cmap.N),
                       label=str(group))
        if len(assignments) <= 60:  # labels are unreadable for large universes
            for ticker, row in assignments.iterrows():
                ax.annotate(ticker, (row["PC1"], row["PC2"]), fontsize=7,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.legend(fontsize=7, loc="best")
    axes[0].set_ylabel("PC2")
    fig.suptitle("Stocks clustered by correlation of market-adjusted returns (training period)")
    return _save(fig, path)
