"""Can the managed rule be relaxed a little so it gets back in slightly sooner after a storm?

Seven gentle versions, fixed before any result was seen, plus two added afterwards that only
relax the rule while the index is above its 200-day average. Each is compared with the plan on
return, worst drop, worst year and number of changes, and on what it earned during the plan's
own past storms (the days from a cut to 0.65x or less until the plan was back at 1x)."""
import numpy as np
import pandas as pd

from reentry_test import ANN, BILL, CFG, PX, cagr, levels, returns, worst_drop

pd.set_option("display.width", 250)


def versions(prices: pd.Series) -> dict[str, tuple[pd.Series, dict]]:
    r = prices.pct_change(fill_method=None)
    v = lambda n: r.rolling(n).std() * ANN
    fade = lambda h: r.ewm(halflife=h, min_periods=20).std() * ANN
    uptrend = prices > prices.rolling(CFG.trend_ma).mean()          # the same trend test the dip boost uses
    in_uptrend = lambda fast: fast.where(uptrend, v(20))
    return {
        "20 days (the plan)": (v(20), {}),
        "15 days": (v(15), {}),
        "average of 20 days and 10 days": ((v(20) + v(10)) / 2, {}),
        "calmer of 20 days and 10 days": (np.minimum(v(20), v(10)), {}),
        "fading memory, half-life 7 days": (fade(7), {}),
        "fading memory, half-life 5 days": (fade(5), {}),
        "average move instead of squared, 20 days": (r.abs().rolling(20).mean() * np.sqrt(np.pi / 2) * ANN, {}),
        "20 days, easier step up (0.05 instead of 0.10)": (v(20), {"band_up": 0.05}),
        "calmer of 20 and 10 days, only in an uptrend": (in_uptrend(np.minimum(v(20), v(10))), {}),
        "average of 20 and 10 days, only in an uptrend": (in_uptrend((v(20) + v(10)) / 2), {}),
    }


def storm_windows(base: pd.Series) -> list[tuple[int, int]]:
    b, out, i, n = base.to_numpy(), [], 61, len(base)
    while i < n:
        if b[i] <= 0.65 and b[i - 1] > 0.65:
            j = i + 1
            while j < n and b[j] < 1.0:
                j += 1
            if j < n:
                out.append((i + 1, j + 3))
            i = j
        else:
            i += 1
    return out


def compare(prices: pd.Series, label: str, periods: list[tuple[str, str, str | None]]) -> pd.DataFrame:
    prices = prices.dropna()
    hold = prices.pct_change(fill_method=None).fillna(0.0)
    vs = versions(prices)
    plan_base = levels(prices, vs["20 days (the plan)"][0])[1]
    windows = [w for w in storm_windows(plan_base) if prices.index[w[0]] >= pd.Timestamp(periods[-1][1])]
    rows = {}
    for name, (vol, kw) in vs.items():
        expo, base = levels(prices, vol, **kw)
        ret = returns(prices, expo)
        row = {tag: cagr(ret.loc[a:b]) for tag, a, b in periods}
        whole = ret.loc[periods[-1][1]:periods[-1][2]]
        row["worst drop"] = worst_drop(whole)
        row["worst year"] = float(((1 + whole).groupby(whole.index.year).prod() - 1).min())
        row["changes/yr"] = float((base.loc[whole.index].diff().abs() > 0).sum() / (len(whole) / 252))
        gaps = [((1 + ret.iloc[a:b]).prod() - 1) - ((1 + hold.iloc[a:b]).prod() - 1) for a, b in windows]
        row["storms: vs holding, all added"] = float(np.sum(gaps))
        row["storms: misses added"] = float(np.sum([g for g in gaps if g < 0]))
        row["storms: saves added"] = float(np.sum([g for g in gaps if g > 0]))
        rows[name] = row
    t = pd.DataFrame(rows).T
    shown = t.copy()
    for c in shown.columns:
        shown[c] = shown[c].map("{:.0f}".format if c == "changes/yr" else "{:+.1%}".format if c.startswith("storms") else "{:.1%}".format)
    print(f"\n=== {label} ({len(windows)} storms) ===")
    print(shown.to_string())
    return t


if __name__ == "__main__":
    spy = compare(PX["SPY"], "S&P 500 (SPY)", [("1994-2002", "1994-01-01", "2002-12-31"), ("2003-2014", "2003-01-01", "2014-12-31"),
                                                ("2015-2026", "2015-01-01", None), ("1994-2026", "1994-01-01", None)])
    qqq = compare(PX["QQQ"], "Nasdaq-100 (QQQ)", [("2000-2002", "2000-01-01", "2002-12-31"), ("2003-2014", "2003-01-01", "2014-12-31"),
                                                   ("2015-2026", "2015-01-01", None), ("2000-2026", "2000-01-01", None)])
    gspc = compare(PX["^GSPC"], "S&P 500 index without dividends, 1961-1993 only",
                   [("1961-1975", "1961-01-01", "1975-12-31"), ("1976-1993", "1976-01-01", "1993-12-31"), ("1961-1993", "1961-01-01", "1993-12-31")])
