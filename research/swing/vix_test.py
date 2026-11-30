"""Is it good to buy when the VIX is high? What happened to the S&P 500 after each VIX level, 1993-2026,
and how a 'borrow to buy when fear is high' rule compares with the plan's 'hold less when it is wild' rule."""
import numpy as np, pandas as pd
from engine import STOCK_DIR
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marketalgo import managed as mg
pd.set_option("display.width", 220)
px = pd.read_parquet(STOCK_DIR / "leverage_extra.parquet")
spy = px["SPY"].dropna(); vix = px["^VIX"].reindex(spy.index).ffill(); bill = px["^IRX"].ffill() / 100
r = spy.pct_change(fill_method=None).fillna(0.0)
bands = pd.cut(vix, [0, 15, 20, 30, 40, 200], labels=["under 15 (calm)", "15 to 20 (normal)", "20 to 30 (nervous)", "30 to 40 (scared)", "over 40 (panic)"])
rows = {}
for label in bands.cat.categories:
    m = bands == label; row = {"share of days": m.mean()}
    for name, k in (("1 month", 21), ("3 months", 63), ("1 year", 252)):
        f = (spy.shift(-k) / spy - 1)[m].dropna()
        row[f"{name}: average"] = f.mean(); row[f"{name}: worst"] = f.min(); row[f"{name}: share up"] = (f > 0).mean()
    rows[label] = row
print("=== What the S&P 500 did AFTER each VIX level, 1993-2026 ===")
print(pd.DataFrame(rows).T.round(3).to_string())

def rule(expo, spread=0.018):
    e = expo.shift(2).fillna(1.0); rf = bill.reindex(r.index).ffill().fillna(0) / 252
    return e * r - (e - 1).clip(lower=0) * (rf + spread / 252) + (1 - e).clip(lower=0) * rf
def stat(x, a="1993-03-01", b=None):
    x = x.loc[a:b]; eq = (1 + x).cumprod(); return {"a year": eq.iloc[-1] ** (252 / len(x)) - 1, "worst drop": (eq / eq.cummax() - 1).min(), "worst year": ((1 + x).groupby(x.index.year).prod() - 1).min()}
plan = mg.backtest(spy, bill, mg.ManagedConfig())["ret"]
table = {
    "just hold the S&P 500": r,
    "your plan's rule (hold less when wild, more when calm)": plan,
    "fear buyer: double when VIX is over 30, normal otherwise": rule(pd.Series(np.where(vix > 30, 2.0, 1.0), index=r.index)),
    "fear buyer: double when VIX is over 25": rule(pd.Series(np.where(vix > 25, 2.0, 1.0), index=r.index)),
    "fear buyer: only invested when VIX is over 25, cash otherwise": rule(pd.Series(np.where(vix > 25, 1.0, 0.0), index=r.index)),
}
print("\n=== As a strategy, 1993-2026 and since 2000 ===")
out = {}
for k, v in table.items():
    a, b = stat(v), stat(v, "2000-03-01"); out[k] = {"1993-2026": a["a year"], "worst drop": a["worst drop"], "worst year": a["worst year"], "2000-2026": b["a year"]}
print(pd.DataFrame(out).T.round(3).to_string())
hi = vix > 30
print(f"\ndays with VIX over 30: {hi.mean():.0%} of all days. Examples of buying the first day VIX crossed 40: ", end="")
first = (vix > 40) & (vix.shift(1) <= 40)
for d in first[first].index[[0, 3, -3, -1]] if first.sum() >= 4 else first[first].index:
    low = spy.loc[d:].iloc[:252].min() / spy.loc[d] - 1; yr = spy.shift(-252).loc[d] / spy.loc[d] - 1
    print(f"{d.date()}: fell a further {low:.0%} at worst, {yr:+.0%} a year later; ", end="")
print()
