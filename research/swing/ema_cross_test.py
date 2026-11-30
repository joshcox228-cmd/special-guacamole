"""A claim from social media: 'wait for the weekly 8/21 EMA cross; it has caught every major bull trend in SPY
since 2020'. Rule tested: own SPY while the 8-week EMA is above the 21-week EMA, hold cash otherwise.
The cross is read at a Friday close and acted on at the next close, so nothing is traded on unseen data."""
import numpy as np, pandas as pd
from engine import STOCK_DIR
pd.set_option("display.width", 220)
px = pd.read_parquet(STOCK_DIR / "leverage_extra.parquet")
spy = px["SPY"].dropna(); bill = (px["^IRX"].ffill() / 100 / 252).reindex(spy.index).ffill().fillna(0)
r = spy.pct_change(fill_method=None).fillna(0.0)
wk = spy.resample("W-FRI").last().dropna()
fast, slow = wk.ewm(span=8, adjust=False).mean(), wk.ewm(span=21, adjust=False).mean()
on_w = (fast > slow)
on = on_w.reindex(spy.index, method="ffill").shift(1).fillna(False).astype(bool)        # known Friday, in place from Monday's close
strat = pd.Series(np.where(on, r, bill), index=r.index)

def stat(x, a, b=None):
    x = x.loc[a:b]; eq = (1 + x).cumprod()
    return {"a year": eq.iloc[-1] ** (252 / len(x)) - 1, "total": eq.iloc[-1] - 1, "worst drop": (eq / eq.cummax() - 1).min()}
rows = {}
for label, a in (("since 2020", "2020-01-01"), ("since 2010", "2010-01-01"), ("since 2000", "2000-01-01"), ("since 1994", "1994-01-01")):
    s, h = stat(strat, a), stat(r, a)
    rows[label] = {"rule: a year": s["a year"], "hold: a year": h["a year"], "rule: total": s["total"], "hold: total": h["total"],
                   "rule: worst drop": s["worst drop"], "hold: worst drop": h["worst drop"], "time invested": on.loc[a:].mean()}
print(pd.DataFrame(rows).T.round(3).to_string())

# every buy and sell signal since 2019, and what it cost to wait for it
cross = on_w.astype(int).diff()
print("\n=== Signals since 2019 ===")
last_sell_price = None
for d, c in cross.loc["2019":].items():
    if c == 1:      # buy signal
        low = wk.loc[:d].iloc[-40:].min(); low_date = wk.loc[:d].iloc[-40:].idxmin()
        msg = f"BUY  {d.date()} at {wk.loc[d]:7.2f}; the low was {low:7.2f} on {low_date.date()}, so the market had already risen {wk.loc[d] / low - 1:+.0%} before the signal"
        if last_sell_price: msg += f" | bought back {wk.loc[d] / last_sell_price - 1:+.1%} vs the price it sold at"
        print(msg)
    elif c == -1:   # sell signal
        high = wk.loc[:d].iloc[-40:].max()
        print(f"SELL {d.date()} at {wk.loc[d]:7.2f}; the high was {high:7.2f}, so the market had already fallen {wk.loc[d] / high - 1:+.0%} before the signal")
        last_sell_price = wk.loc[d]
print(f"\nstate now: 8-week EMA {fast.iloc[-1]:.2f} vs 21-week EMA {slow.iloc[-1]:.2f} -> {'IN the market' if on_w.iloc[-1] else 'OUT of the market'}")
trips = []; buy = None
for d, c in cross.dropna().items():
    if c == 1: buy = wk.loc[d]
    elif c == -1 and buy: trips.append(wk.loc[d] / buy - 1); buy = None
trips = np.array(trips); print(f"completed buy-then-sell round trips since 1993: {len(trips)}; made money: {(trips > 0).mean():.0%}; median result {np.median(trips):+.1%}")
