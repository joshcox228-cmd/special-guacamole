"""A chart claims: after three red months in a row the S&P 500 has rallied over the next three months.

Every time it happened: SPY since 1993 (a red month = the month closed below where it opened,
as on a candle chart) and the S&P 500 index since 1950 (a red month = a lower close than the
month before, because old index data has no reliable opening prices)."""
import sys
import time

import numpy as np
import pandas as pd
import requests

pd.set_option("display.width", 250)
HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")


def daily_bars(ticker: str, start: str) -> pd.DataFrame:
    """Daily open/high/low/close, adjusted for splits but not for dividends (what a price chart shows)."""
    params = {"period1": int(pd.Timestamp(start, tz="UTC").timestamp()), "period2": int(time.time()) + 86400, "interval": "1d"}
    for attempt in range(4):
        try:
            r = requests.get(f"https://{HOSTS[attempt % 2]}/v8/finance/chart/{ticker}", params=params,
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            res = r.json()["chart"]["result"][0]
            idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
            q = res["indicators"]["quote"][0]
            return pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=idx, dtype="float64").dropna()
        except Exception as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"could not download {ticker}: {last}")


def monthly(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(d.index.to_period("M"))
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()})


def study(m: pd.DataFrame, red: pd.Series, label: str, show: bool = True) -> pd.DataFrame:
    group = (~red).cumsum()
    run = red.groupby(group).cumsum()                        # length of the current run of red months so far
    total = red.groupby(group).transform("sum")              # how long that run turned out to be
    signal = run == 3                                        # fires once, on the third red month
    c = m["close"]
    rows = []
    for when in m.index[signal]:
        i = m.index.get_loc(when)
        row = {"third red month": str(when), "close": c.iloc[i]}
        for k in (1, 3, 6, 12):
            row[f"{k}m later"] = c.iloc[i + k] / c.iloc[i] - 1 if i + k < len(m) else np.nan
        nxt = m.iloc[i + 1:i + 4]
        row["best point in 3m"] = nxt["high"].max() / c.iloc[i] - 1 if len(nxt) == 3 else np.nan
        row["worst point in 12m"] = m["low"].iloc[i + 1:i + 13].min() / c.iloc[i] - 1 if i + 12 < len(m) else np.nan
        row["red months in the run"] = int(total.iloc[i])
        rows.append(row)
    t = pd.DataFrame(rows)
    every = pd.DataFrame({f"{k}m later": c.shift(-k) / c - 1 for k in (1, 3, 6, 12)})
    print(f"\n=== {label}: {len(t)} times ===")
    summary = {}
    for k in (1, 3, 6, 12):
        col = f"{k}m later"
        a, b = t[col].dropna(), every[col].dropna()
        summary[col] = {"after 3 red months: higher": (a > 0).mean(), "average": a.mean(), "typical (median)": a.median(), "worst": a.min(),
                        "ANY month: higher": (b > 0).mean(), "average ": b.mean(), "typical (median) ": b.median(), "worst ": b.min()}
    print(pd.DataFrame(summary).T.map("{:+.1%}".format).to_string())
    if show:
        shown = t.copy()
        for col in shown.columns:
            if col not in ("third red month", "close", "red months in the run"):
                shown[col] = shown[col].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}")
        shown["close"] = shown["close"].map("{:,.2f}".format)
        print(shown.to_string(index=False))
    return t


if __name__ == "__main__":
    spy = monthly(daily_bars("SPY", "1993-01-01"))
    print("SPY, last four months (open, close):")
    print(spy.tail(4).round(2).to_string())
    study(spy, spy["close"] < spy["open"], "SPY since 1993, red = closed below its open")
    study(spy, spy["close"] < spy["close"].shift(1), "SPY since 1993, red = closed below the month before", show=False)
    gspc = monthly(daily_bars("^GSPC", "1950-01-01"))
    t = study(gspc, gspc["close"] < gspc["close"].shift(1), "S&P 500 index since 1950, red = closed below the month before")
    for name, a, b in (("1950-1999", "1950", "1999"), ("2000-2015", "2000", "2015"), ("2016-2026", "2016", "2026")):
        part = t[(t["third red month"] >= a) & (t["third red month"] <= b + "-12")]["3m later"].dropna()
        print(f"  {name}: {len(part)} times, higher three months later in {(part > 0).sum()}, average {part.mean():+.1%}, worst {part.min():+.1%}")
