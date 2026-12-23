"""All data here is synthetic. No market prices are used."""
import itertools

import numpy as np
import pandas as pd
import pytest

import sp100_analytics as sp


def write_csv(folder, ticker, dates, prices):
    pd.DataFrame({"Date": dates.strftime("%Y%m%d"), "Close": 1.0, "Adj Close": prices}).to_csv(
        folder / f"{ticker}.csv", index=False
    )


def make_corr(pairs):
    """Build a masked correlation matrix from {(a, b): value}."""
    tickers = sorted({ticker for pair in pairs for ticker in pair})
    corr = pd.DataFrame(np.nan, index=tickers, columns=tickers)
    for (a, b), value in pairs.items():
        corr.loc[a, b] = corr.loc[b, a] = value
    return corr


def test_load_reads_adj_close_and_skips_underscore_files(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=3)
    write_csv(tmp_path, "AAA", dates, [10.0, 11.0, 12.0])
    write_csv(tmp_path, "BBB", dates, [20.0, 21.0, 22.0])
    (tmp_path / "_names.csv").write_text("Ticker,Company\nAAA,Example\n")
    prices = sp.load_prices(tmp_path)
    assert list(prices) == ["AAA", "BBB"]
    assert prices["AAA"].tolist() == [10.0, 11.0, 12.0]
    assert prices["AAA"].index[0] == pd.Timestamp("2020-01-01")


def test_load_empty_folder_raises(tmp_path):
    with pytest.raises(ValueError):
        sp.load_prices(tmp_path)


def test_align_keeps_shared_dates_inside_window():
    dates = pd.bdate_range("2020-01-01", periods=10)
    long = pd.Series(np.arange(1.0, 11.0), index=dates)
    short = long.iloc[2:] * 2  # starts two days later
    table = sp.align_prices({"LONG": long, "SHORT": short}, dates[0], dates[7])
    assert list(table.index) == list(dates[2:8])
    assert (table["SHORT"] == table["LONG"] * 2).all()


@pytest.mark.parametrize("bad_price", [0.0, -1.0, np.nan])
def test_align_rejects_bad_prices(bad_price):
    dates = pd.bdate_range("2020-01-01", periods=4)
    good = pd.Series([1.0, 2.0, 3.0, 4.0], index=dates)
    bad = pd.Series([1.0, bad_price, 3.0, 4.0], index=dates)
    with pytest.raises(ValueError):
        sp.align_prices({"GOOD": good, "BAD": bad}, dates[0], dates[-1])


def test_log_returns_and_summary_match_hand_calculation():
    prices = pd.DataFrame({"AAA": [100.0, 110.0, 99.0]})
    returns = sp.log_returns(prices)
    expected = [100 * np.log(1.1), 100 * np.log(0.9)]
    assert returns["AAA"].tolist() == pytest.approx(expected)
    # Log returns add up over time.
    assert returns["AAA"].sum() == pytest.approx(100 * np.log(99 / 100))
    summary = sp.summarize(returns)
    assert summary.loc["AAA", "mean"] == pytest.approx(sum(expected) / 2)
    assert summary.loc["AAA", "std"] == pytest.approx(abs(expected[0] - expected[1]) / np.sqrt(2))


def test_regression_pairs_are_chosen_by_value_not_by_ticker_name():
    corr = make_corr({
        ("AAA", "BBB"): 0.95,  # true highest: early in the alphabet
        ("YYY", "ZZZ"): 0.60,  # what the old code picked as highest
        ("AAA", "YYY"): 0.40,
        ("AAA", "ZZZ"): 0.30,  # what the old code picked as lowest
        ("BBB", "YYY"): 0.50,
        ("BBB", "ZZZ"): 0.10,  # true lowest
    })

    # The original logic: argmax/argmin over a Series of ticker NAMES.
    best_partner = corr.idxmax()
    old_high = best_partner.iloc[np.argmax(best_partner)]
    worst_partner = corr.idxmin()
    old_low = worst_partner.iloc[np.argmin(worst_partner)]
    assert {old_high, best_partner[old_high]} == {"YYY", "ZZZ"}
    assert {old_low, worst_partner[old_low]} == {"AAA", "ZZZ"}

    # The fixed logic compares correlation values.
    a, b, value = sp.highest_pair(corr)
    assert {a, b} == {"AAA", "BBB"} and value == 0.95
    a, b, value = sp.lowest_pair(corr)
    assert {a, b} == {"BBB", "ZZZ"} and value == 0.10


def test_pairs_match_brute_force_on_random_returns():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(300, 8))
    market = rng.normal(size=(300, 1))
    returns = pd.DataFrame(noise + 0.5 * market, columns=list("HGFEDCBA"))
    corr = sp.correlation_matrix(returns)
    assert np.isnan(np.diag(corr)).all()
    values = {frozenset(p): corr.loc[p] for p in itertools.combinations(corr.columns, 2)}
    assert frozenset(sp.highest_pair(corr)[:2]) == max(values, key=values.get)
    assert frozenset(sp.lowest_pair(corr)[:2]) == min(values, key=values.get)


def test_full_pipeline_from_csv_files(tmp_path):
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=400)
    shared = rng.normal(0, 0.01, 400)
    daily = {
        "AAA": shared + rng.normal(0, 0.001, 400),
        "BBB": shared + rng.normal(0, 0.001, 400),
        "ZZZ": rng.normal(0, 0.01, 400),
    }
    for ticker, r in daily.items():
        write_csv(tmp_path, ticker, dates, 50 * np.exp(np.cumsum(r)))
    returns = sp.log_returns(sp.align_prices(sp.load_prices(tmp_path), dates[0], dates[-1]))
    assert returns.shape == (399, 3)
    assert returns["ZZZ"].to_numpy() == pytest.approx(100 * daily["ZZZ"][1:])
    assert set(sp.highest_pair(sp.correlation_matrix(returns))[:2]) == {"AAA", "BBB"}
