"""Return and correlation analytics for a folder of daily stock price CSVs."""
from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(data_dir):
    """Read every <TICKER>.csv in data_dir into a dict of ticker -> price Series.

    Files starting with "_" (such as a company-name list) are skipped.
    """
    prices = {}
    for path in sorted(Path(data_dir).glob("*.csv")):
        if path.name.startswith("_"):
            continue
        frame = pd.read_csv(
            path,
            usecols=["Date", "Adj Close"],
            index_col="Date",
            parse_dates=["Date"],
        )
        prices[path.stem] = frame["Adj Close"]
    if len(prices) < 2:
        raise ValueError(f"Need at least two ticker CSVs in {data_dir}")
    return prices


def align_prices(prices, start, end):
    """Put all stocks in one table, keeping only dates in [start, end] that every stock has."""
    # The dict keys become the column names, so labels cannot drift from the data.
    table = pd.concat(prices, axis=1, join="inner").sort_index().loc[start:end]
    if len(table) < 3:
        raise ValueError(f"Only {len(table)} shared dates between {start} and {end}")
    if table.isna().any().any() or (table <= 0).any().any():
        raise ValueError("Prices must be present and positive to take logs")
    return table


def log_returns(prices):
    """Daily log returns in percent: 100 * ln(P_t / P_{t-1})."""
    # Only the first row has no previous price, so only that row is dropped.
    return (np.log(prices / prices.shift(1)) * 100).iloc[1:]


def summarize(returns):
    """Mean and sample standard deviation (ddof=1) of daily returns, per stock."""
    return pd.DataFrame({"mean": returns.mean(), "std": returns.std()})


def correlation_matrix(returns):
    """Pearson correlations, with the diagonal blanked so no stock is paired with itself."""
    corr = returns.corr()
    return corr.mask(np.eye(len(corr), dtype=bool))


def highest_pair(corr):
    """Return (stock_a, stock_b, correlation) for the most correlated pair."""
    # corr.max() holds each stock's best correlation VALUE; idxmax finds whose is largest.
    stock_a = corr.max().idxmax()
    stock_b = corr[stock_a].idxmax()
    return stock_a, stock_b, corr.loc[stock_a, stock_b]


def lowest_pair(corr):
    """Return (stock_a, stock_b, correlation) for the least correlated pair."""
    stock_a = corr.min().idxmin()
    stock_b = corr[stock_a].idxmin()
    return stock_a, stock_b, corr.loc[stock_a, stock_b]
