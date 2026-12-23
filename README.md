# S&P 100 return analytics

How 99 large US stocks behaved from July 2015 to June 2020, and which pairs moved together most and least. By Peter Ngaba.

## Results

| Finding | Stock or pair | Value |
|---|---|---|
| Highest correlation | BAC / JPM | 0.9288 |
| Lowest correlation | DUK / NFLX | 0.1066 |
| Highest average daily return | NVDA | 0.236% |
| Lowest average daily return | SLB | -0.106% |
| Most volatile (daily) | OXY | 3.390% |
| Least volatile (daily) | VZ | 1.224% |

Two big banks move almost together. A utility and a streaming company barely do.

These values come from my original run on all 99 stocks. The charts show the 14 stocks I still had price files for. Rerunning this code on those 14 gives the same two correlations.

![Risk and return, 14 stocks](images/risk_vs_return.png)
![Correlation heatmap, 14 stocks](images/correlation_heatmap.png)

## A bug worth knowing about

My first version reported XOM / CVX as the closest pair. It compared ticker names instead of correlation values, so it picked the last name in the alphabet. The code now compares values, and a test covers it.

## Run it

    pip install -r requirements.txt
    python -m pytest
    python run_analysis.py --data-dir data

Price data is not included. Put one CSV per stock in `data/`, named by ticker, with `Date` and `Adj Close` columns.

## Limits

The stock list is fixed, so companies that left the index are missing, which probably makes returns look better than they were. The period includes the COVID-19 crash.

Started as graduate coursework, then cleaned up and tested with AI assistance.
