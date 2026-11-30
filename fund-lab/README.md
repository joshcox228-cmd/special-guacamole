# Fund lab

A backtesting and validation harness for checking whether a rule-based strategy beats
SPY buy-and-hold after costs. It is a research tool only: it places no trades.

## Result so far

18 strategies tested (7 ETF rotation rules, 7 stock-selection rules, 4 swing rules). None passed.
See `results.csv`, `stock_results.csv`, `swing_results.csv` and `journal.jsonl`.

## Pass criteria

A strategy passes only if it does all three:

1. Beats SPY on the held-back period it was not developed on.
2. Beats SPY in more than half of rolling multi-year windows.
3. Has a deflated Sharpe ratio above 0.95 on its returns relative to SPY, corrected for
   every strategy logged in `journal.jsonl`.

## Files

| File | Purpose |
|---|---|
| `fetch_data.py` | Downloads ETF total-return prices from Yahoo Finance. |
| `lab.py` | ETF strategies, simulator and statistics (2007 onward, holdout from 2019). |
| `universe.py` | Rebuilds S&P 500 membership through time from FMP's change log. |
| `fetch_stocks.py`, `fetch_fund.py` | Download stock prices, statements, market caps and sectors from FMP. |
| `stock_lab.py` | Stock-selection strategies on point-in-time index members (2017 onward, holdout from 2022). |
| `fetch_swing.py`, `swing_lab.py` | Volume and earnings-surprise data, and four monthly swing rules (mean reversion, earnings drift, volatility contraction, volume accumulation). |
| `journal.jsonl` | One line per strategy ever run. Never delete entries: the count sets the pass bar. |

## Running it

```
pip install pandas numpy scipy
python fetch_data.py && python lab.py
python universe.py && python fetch_stocks.py && python fetch_fund.py && python stock_lab.py
python fetch_swing.py && python swing_lab.py
```

The FMP scripts expect the API key to be supplied by the environment's network proxy
(`apikey` header). To run elsewhere, add that header to the requests.

## Known limits

- FMP price history is missing for many delisted companies: about 73% of index members
  have prices in 2007, 95% in 2017 and 98% or more from 2019. Stock tests therefore start
  in 2017, which is too short to confirm an edge.
- FMP returns at most 5,000 rows per price request, so history starts in January 2007.
- Some old tickers now belong to different companies. Prices are only used inside a
  company's index-membership dates and after a year of continuous history.
- Taxes are not modeled.
