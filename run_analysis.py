"""Run the full analysis: python run_analysis.py --data-dir data --label "my sample"."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no display needed
import matplotlib.pyplot as plt

import sp100_analytics as sp

BLUE = "#257de0"


def save_plots(returns, summary, corr, label, plot_dir):
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    n = len(summary)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(returns.index, returns.mean(axis=1), color=BLUE, linewidth=0.9)
    ax.set(title=f"Average daily return across stocks ({label})", xlabel="Date", ylabel="Log return (%)")
    fig.savefig(plot_dir / "daily_average.png", dpi=150, bbox_inches="tight")

    # Bar charts, sorted
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.5, 0.28 * n)))
    names = {"mean": "Mean daily return", "std": "Standard deviation of daily returns"}
    for ax, column in zip(axes, names):
        values = summary[column].sort_values()
        ax.barh(values.index, values, color=BLUE, height=0.7)
        ax.axvline(0, color="#666666", linewidth=0.8)
        ax.set(title=names[column], xlabel="Log return (%)")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(plot_dir / "mean_and_std.png", dpi=150, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(summary["std"], summary["mean"], color=BLUE)
    if n <= 20:  # ticker labels are only readable for a small sample
        for ticker, row in summary.iterrows():
            ax.annotate(ticker, (row["std"], row["mean"]), xytext=(6, -3), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set(title=f"Risk vs. return ({label})", xlabel="Standard deviation (%)", ylabel="Mean daily log return (%)")
    fig.savefig(plot_dir / "risk_vs_return.png", dpi=150, bbox_inches="tight")

    size = max(6, 0.16 * n)
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), corr.index, fontsize=8)
    ax.set_title(f"Correlation of daily returns ({label})")
    fig.colorbar(image, shrink=0.8, label="Correlation")
    fig.savefig(plot_dir / "correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close("all")


def main():
    parser = argparse.ArgumentParser(description="Return and correlation analytics for stock CSVs")
    parser.add_argument("--data-dir", required=True, help="folder of <TICKER>.csv files")
    parser.add_argument("--label", required=True, help="sample description shown on every plot")
    parser.add_argument("--start", default="2015-07-06")
    parser.add_argument("--end", default="2020-06-30")
    parser.add_argument("--plot-dir", default="output")
    args = parser.parse_args()

    prices = sp.align_prices(sp.load_prices(args.data_dir), args.start, args.end)
    returns = sp.log_returns(prices)
    summary = sp.summarize(returns)
    corr = sp.correlation_matrix(returns)

    print(f"Stocks: {returns.shape[1]}   Return rows: {returns.shape[0]}")
    print(f"Prices used: {prices.index[0].date()} to {prices.index[-1].date()}")
    print("\nMean and standard deviation of daily log returns (%):")
    print(summary.sort_values("mean", ascending=False).round(4).to_string())
    a, b, value = sp.highest_pair(corr)
    print(f"\nHighest correlation: {a}/{b} {value:.4f}")
    a, b, value = sp.lowest_pair(corr)
    print(f"Lowest correlation:  {a}/{b} {value:.4f}")

    save_plots(returns, summary, corr, args.label, args.plot_dir)
    print(f"\nPlots saved to {args.plot_dir}/")


if __name__ == "__main__":
    main()
