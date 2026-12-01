"""After a stormy month the plan holds less and waits for calm. Does it miss the rebound?

1) Past storms: from the day the plan cut to 0.65x or less until it was back to 1x, what did
   simply holding earn next to the plan?
2) Would getting back in sooner have done better? Same rule, different ways of measuring
   how jumpy the market has been. The list was fixed before any result was seen."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from engine import STOCK_DIR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marketalgo import managed as mg

pd.set_option("display.width", 250)
PX = pd.read_parquet(STOCK_DIR / "leverage_extra.parquet")
BILL = PX["^IRX"].ffill() / 100
ANN = np.sqrt(252)
CFG = mg.ManagedConfig()


def estimators(prices: pd.Series) -> dict[str, pd.Series]:
    r = prices.pct_change(fill_method=None)
    v = lambda n: r.rolling(n).std() * ANN
    return {
        "20 days (the plan)": v(20),
        "10 days": v(10),
        "5 days": v(5),
        "60 days (slower)": v(60),
        "fading memory, half-life 10 days": r.ewm(halflife=10, min_periods=20).std() * ANN,
        "average move instead of squared, 20 days": r.abs().rolling(20).mean() * np.sqrt(np.pi / 2) * ANN,
        "back in sooner: calmer of 20 and 10 days": np.minimum(v(20), v(10)),
        "back in sooner: calmer of 20 and 5 days": np.minimum(v(20), v(5)),
    }


def levels(prices: pd.Series, vol: pd.Series, dip: bool = True, floor: float = 0.0,
           band_up: float | None = None) -> tuple[pd.Series, pd.Series]:
    """(exposure including the dip boost, base level before the boost), using the plan's 0.10 band.
    `floor` is the least the rule may hold once it has enough history to measure anything.
    `band_up` sets a smaller band for moving up only (the plan uses the same band both ways)."""
    wanted = (CFG.target_vol / vol).clip(lower=floor, upper=CFG.cap)
    up = CFG.band if band_up is None else band_up
    base, cur = np.zeros(len(prices)), 0.0
    for i, w in enumerate(wanted.fillna(0.0).to_numpy()):
        if w - cur > up or cur - w > CFG.band:
            cur = w
        base[i] = cur
    boost = mg.dip_signal(prices, CFG).to_numpy() * CFG.dip_boost if dip else 0.0
    return pd.Series(np.minimum(base + boost, CFG.cap), index=prices.index), pd.Series(base, index=prices.index)


def returns(prices: pd.Series, exposure: pd.Series, lag: int = 2, cost_bps: float = 2.0) -> pd.Series:
    """Same accounting as marketalgo.managed.backtest: read after a close, trade at the next close."""
    r = prices.pct_change(fill_method=None).fillna(0.0)
    e = exposure.shift(lag).fillna(0.0)
    rf = BILL.reindex(prices.index).ffill().fillna(0.0) / 252
    return (e * r - (e - 1).clip(lower=0) * (rf + CFG.fund_cost / 252) + (1 - e).clip(lower=0) * rf
            - e.diff().abs().fillna(0.0) * cost_bps / 1e4)


def cagr(x: pd.Series) -> float:
    return float((1 + x).prod() ** (252 / len(x)) - 1)


def worst_drop(x: pd.Series) -> float:
    eq = (1 + x).cumprod()
    return float((eq / eq.cummax() - 1).min())


def storms(prices: pd.Series, label: str, start: str) -> None:
    prices = prices.dropna().loc[start:]
    expo, base = levels(prices, estimators(prices)["20 days (the plan)"])
    plan, hold = returns(prices, expo), prices.pct_change(fill_method=None).fillna(0.0)
    b = base.to_numpy()
    rows, i, n = [], 61, len(b)
    while i < n:
        if b[i] <= 0.65 and b[i - 1] > 0.65:
            j = i + 1
            while j < n and b[j] < 1.0:          # until the plan is back to a full holding
                j += 1
            if j < n:
                span = slice(i + 1, j + 3)        # the plan's own trades settle two closes later
                h, p = (1 + hold.iloc[span]).prod() - 1, (1 + plan.iloc[span]).prod() - 1
                rows.append({"cut": prices.index[i].date(), "back to 1x": prices.index[j].date(), "days": j - i,
                             "holding": h, "plan": p, "plan minus holding": p - h})
            i = j
        else:
            i += 1
    t = pd.DataFrame(rows)
    won, lost = t[t["plan minus holding"] > 0], t[t["plan minus holding"] <= 0]
    print(f"\n=== {label}: every storm since {start[:4]} (plan cut to 0.65x or less, until back to 1x) ===")
    print(f"storms: {len(t)}   typical length: {t['days'].median():.0f} trading days")
    print(f"holding did better (the plan missed some rebound): {len(lost)} of {len(t)}, "
          f"by {-lost['plan minus holding'].mean():.1%} on average, worst miss {-lost['plan minus holding'].min():.1%}")
    print(f"the plan did better (the storm got worse first):   {len(won)} of {len(t)}, "
          f"by {won['plan minus holding'].mean():.1%} on average, best save {won['plan minus holding'].max():.1%}")
    print(f"average over all storms: holding {t['holding'].mean():+.1%}, plan {t['plan'].mean():+.1%}; "
          f"all storms added together: plan minus holding {t['plan minus holding'].sum():+.1%}")
    print(t.assign(**{c: t[c].map("{:+.1%}".format) for c in ("holding", "plan", "plan minus holding")}).to_string(index=False))


def speeds(prices: pd.Series, label: str, periods: list[tuple[str, str, str]]) -> None:
    prices = prices.dropna()
    hold = prices.pct_change(fill_method=None).fillna(0.0)
    out = {}
    runs = [(name, vol, 0.0) for name, vol in estimators(prices).items()]
    runs.append(("20 days, but never below the normal amount (1x)", runs[0][1], 1.0))
    for name, vol, floor in runs:
        expo, base = levels(prices, vol, floor=floor)
        ret = returns(prices, expo)
        row = {}
        for tag, a, b in periods:
            row[tag] = cagr(ret.loc[a:b])
        whole = ret.loc[periods[-1][1]:periods[-1][2]]
        row["worst drop"] = worst_drop(whole)
        row["worst year"] = float(((1 + whole).groupby(whole.index.year).prod() - 1).min())
        row["changes a year"] = float((base.loc[whole.index].diff().abs() > 0).sum() / (len(whole) / 252))
        row["average level"] = float(expo.loc[whole.index].mean())
        out[name] = row
    row = {tag: cagr(hold.loc[a:b]) for tag, a, b in periods}
    whole = hold.loc[periods[-1][1]:periods[-1][2]]
    row.update({"worst drop": worst_drop(whole), "worst year": float(((1 + whole).groupby(whole.index.year).prod() - 1).min()),
                "changes a year": 0.0, "average level": 1.0})
    out["just hold it"] = row
    t = pd.DataFrame(out).T
    for c in t.columns:
        t[c] = t[c].map("{:.1f}".format if c in ("changes a year",) else "{:.2f}".format if c == "average level" else "{:.1%}".format)
    print(f"\n=== {label}: the same rule with different memories (return a year, after costs) ===")
    print(t.to_string())


if __name__ == "__main__":
    spy, qqq = PX["SPY"].dropna(), PX["QQQ"].dropna()
    check = mg.backtest(spy, BILL, CFG)["ret"]
    mine = returns(spy, levels(spy, estimators(spy)["20 days (the plan)"])[0])
    assert np.allclose(check.to_numpy(), mine.to_numpy()), "this file's accounting must match the plan's"

    storms(spy, "S&P 500 (SPY)", "1993-01-01")
    storms(PX["^GSPC"].dropna(), "S&P 500 index, no dividends", "1960-01-01")
    storms(qqq, "Nasdaq-100 (QQQ)", "1999-03-01")
    speeds(spy, "S&P 500 (SPY)", [("1994-2002", "1994-01-01", "2002-12-31"), ("2003-2014", "2003-01-01", "2014-12-31"),
                                   ("2015-2026", "2015-01-01", None), ("1994-2026", "1994-01-01", None)])
    speeds(qqq, "Nasdaq-100 (QQQ)", [("2000-2002", "2000-01-01", "2002-12-31"), ("2003-2014", "2003-01-01", "2014-12-31"),
                                      ("2015-2026", "2015-01-01", None), ("2000-2026", "2000-01-01", None)])
