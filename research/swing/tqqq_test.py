"""TQQQ (3x the Nasdaq-100 each day): its real record, what a 3x Nasdaq fund would have done in 2000-02,
and whether letting the managed Nasdaq bucket go up to 3x would help."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from engine import STOCK_DIR
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marketalgo import managed as mg
pd.set_option("display.width", 220)
px = pd.read_parquet(STOCK_DIR / "leverage_extra.parquet")
qqq, tqqq = px["QQQ"].dropna(), px["TQQQ"].dropna(); bill = px["^IRX"].ffill() / 100
rq, rt = qqq.pct_change(fill_method=None).dropna(), tqqq.pct_change(fill_method=None).dropna()
rf = (bill / 252).reindex(rq.index).ffill().fillna(0)
sim3 = 3 * rq - 2 * (rf + 0.013 / 252)                      # a 3x fund's daily return, at TQQQ's measured borrowing cost
def st(r, a=None, b=None):
    r = r.loc[a:b].dropna(); eq = (1 + r).cumprod(); dd = eq / eq.cummax() - 1
    return {"a year": eq.iloc[-1] ** (252 / len(r)) - 1, "worst drop": dd.min(), "$10,000 became": 10000 * eq.iloc[-1]}
print("check: simulated 3x vs real TQQQ since 2010:", {k: round(v, 3) for k, v in st(sim3, tqqq.index[1]).items()}, "| real:", {k: round(v, 3) for k, v in st(rt).items()})
rows = {
    "TQQQ, real, since 2010": st(rt), "QQQ, since 2010": st(rq, tqqq.index[1]),
    "TQQQ, real, last 5 years": st(rt, "2021-11-27"), "QQQ, last 5 years": st(rq, "2021-11-27"),
    "3x Nasdaq (simulated), 2000-2002": st(sim3, "2000-03-10", "2002-10-09"), "QQQ, 2000-2002": st(rq, "2000-03-10", "2002-10-09"),
    "3x Nasdaq (simulated), since 1999": st(sim3), "QQQ, since 1999": st(rq),
}
print(pd.DataFrame(rows).T.round(3).to_string())
yr = lambda r: ((1 + r).groupby(r.index.year).prod() - 1)
print("\nyear by year:"); print(pd.DataFrame({"TQQQ": yr(rt), "QQQ": yr(rq.loc[tqqq.index[1]:])}).round(2).T.to_string())
eq = (1 + sim3).cumprod(); peak2000 = eq.loc[:"2000-12-31"].max(); back = eq[(eq.index > "2002-10-09") & (eq >= peak2000)]
print("3x Nasdaq bought at the March 2000 peak got back to even on:", back.index[0].date() if len(back) else "not yet, as of today")
eqt = (1 + rt).cumprod(); p21 = eqt.loc[:"2021-12-31"].max(); b2 = eqt[(eqt.index > "2022-12-31") & (eqt >= p21)]
print("TQQQ bought at the Nov 2021 peak got back to even on:", b2.index[0].date() if len(b2) else "not yet")

print("\n=== The managed Nasdaq bucket: does a higher ceiling help? (since 1999 includes the 2000-02 crash) ===")
rows = {}
for label, cap, target in (("ceiling 2x, target 20% (your plan)", 2.0, 0.20), ("ceiling 3x, target 20%", 3.0, 0.20), ("ceiling 3x, target 30%", 3.0, 0.30), ("ceiling 3x, target 40%", 3.0, 0.40)):
    cfg = mg.ManagedConfig(index="QQQ", fund2x="QLD", cap=cap, target_vol=target, fund_cost=0.015)
    run = mg.backtest(qqq, bill, cfg)                        # exposure above 1x costs T-bills + 1.5% per borrowed dollar
    a, b, c = st(run["ret"], "1999-06-01"), st(run["ret"], "2003-03-01"), st(run["ret"], "2000-03-10", "2002-10-09")
    e = run["exposure"].loc["2003":]
    rows[label] = {"a year since 1999": a["a year"], "worst drop since 1999": a["worst drop"], "a year since 2003": b["a year"], "worst drop since 2003": b["worst drop"],
                   "2000-02 crash, total": (1 + c["a year"]) ** 2.58 - 1, "avg exposure": e.mean(), "days above 2x": (e > 2.001).mean()}
print(pd.DataFrame(rows).T.round(3).to_string())
