"""Fund lab: backtester + validation gates. Benchmark = SPY buy & hold (total return).

Rules that keep it honest:
- Signals use only data up to a month-end close; trades fill at the NEXT day's close.
- Every trade pays COST_BPS on the dollars traded.
- Development period and holdout period are reported separately.
- Every strategy ever run is logged to journal.jsonl; the trial count feeds the deflated Sharpe.
"""
import json, datetime as dt
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis

COST_BPS = 5.0
START, SPLIT = "2007-03-01", "2019-01-01"
CASH, BENCH = "SHY", "SPY"
SECTORS = ["XLK","XLF","XLE","XLV","XLY","XLP","XLI","XLU","XLB"]
ASSETS = ["SPY","QQQ","IWM","EFA","EEM","TLT","IEF","GLD","VNQ","DBC"]

px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True).drop(columns="BIL").ffill()
me = px.groupby(px.index.to_period("M")).tail(1)          # month-end closes
me = me[me.index < px.index[-1]] if px.index[-1].month == (px.index[-1] + pd.Timedelta(days=1)).month else me

def mom(n, skip=0):            # n-month return, optionally skipping the latest `skip` months
    return me.shift(skip) / me.shift(n) - 1

def topn(scores, n, floor=None):
    """Equal-weight the top n; any slot whose score <= floor goes to cash."""
    w = pd.Series(0.0, index=px.columns)
    s = scores.dropna().sort_values(ascending=False).head(n)
    for k, v in s.items():
        w[k if (floor is None or v > floor) else CASH] += 1.0 / n
    return w

# ---- strategies: each maps a month-end date -> target weights -------------------------------
def s_trend(d):                # SPY above its 10-month average, else cash
    w = pd.Series(0.0, index=px.columns)
    w[BENCH if me.loc[:d, BENCH].iloc[-1] > me.loc[:d, BENCH].tail(10).mean() else CASH] = 1; return w
def s_dual(d):                 # best of US / intl stocks by 12m return if it beats cash, else bonds
    w = pd.Series(0.0, index=px.columns); m = mom(12).loc[d]
    best = "SPY" if m["SPY"] >= m["EFA"] else "EFA"
    w[best if m[best] > m[CASH] else "IEF"] = 1; return w
def s_sector(d):   return topn(mom(12, 1).loc[d, SECTORS], 3)
def s_sector_f(d): return topn(mom(12, 1).loc[d, SECTORS] - mom(12, 1).loc[d, CASH], 3, floor=0)
def s_asset(d):
    sc = (mom(1) + mom(3) + mom(6) + mom(12)).loc[d, ASSETS] / 4
    return topn(sc, 3, floor=0)
def s_lowvol(d):
    v = px.loc[:d, SECTORS].pct_change().tail(126).std()
    return topn(-v, 3)
def s_voltarget(d):            # scale SPY to 12% annual vol, capped at 100% (no leverage)
    w = pd.Series(0.0, index=px.columns)
    v = px.loc[:d, BENCH].pct_change().tail(63).std() * np.sqrt(252)
    x = min(1.0, 0.12 / v); w[BENCH] = x; w[CASH] = 1 - x; return w
def s_6040(d):
    w = pd.Series(0.0, index=px.columns); w["SPY"], w["IEF"] = 0.6, 0.4; return w

STRATS = {"Trend filter on SPY": s_trend, "Dual momentum (US/intl/bonds)": s_dual,
          "Sector momentum top 3": s_sector, "Sector momentum + cash filter": s_sector_f,
          "Cross-asset momentum top 3": s_asset, "Low-volatility sectors": s_lowvol,
          "Vol-targeted SPY": s_voltarget}
REFERENCE = {"60/40 SPY/IEF (reference)": s_6040}

# ---- simulator ------------------------------------------------------------------------------
def run(fn):
    rets = px.pct_change().fillna(0)
    days = px.index[px.index >= START]
    sig = {px.index[px.index.get_loc(d) + 1]: d for d in me.index if d < px.index[-1]}  # exec day -> signal day
    hold = pd.Series(0.0, index=px.columns); hold[CASH] = 1.0
    out, turn = [], []
    for day in days:
        hold = hold * (1 + rets.loc[day]); r = hold.sum() - 1; hold /= hold.sum()
        if day in sig:                                   # rebalance at today's close
            tgt = fn(sig[day]); t = (tgt - hold).abs().sum()
            r -= t * COST_BPS / 1e4; turn.append(t); hold = tgt
        out.append(r)
    return pd.Series(out, index=days), 12 * np.mean(turn) / 2

# ---- statistics -----------------------------------------------------------------------------
def stats(r):
    yrs = len(r) / 252; eq = (1 + r).cumprod()
    cash = px[CASH].pct_change().reindex(r.index).fillna(0)
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, vol=r.std() * np.sqrt(252),
                sharpe=(r - cash).mean() / r.std() * np.sqrt(252), maxdd=(eq / eq.cummax() - 1).min())

def monthly(r): return (1 + r).groupby(r.index.to_period("M")).prod() - 1

def deflated_sharpe(active_m, sr_trials):
    """P(true information ratio > 0) after correcting for the number of strategies tried."""
    n = len(sr_trials); sr = active_m.mean() / active_m.std(); T = len(active_m)
    g = 0.5772156649
    sr0 = np.std(sr_trials, ddof=1) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e)))
    den = np.sqrt(1 - skew(active_m) * sr + (kurtosis(active_m, fisher=False) - 1) / 4 * sr ** 2)
    return norm.cdf((sr - sr0) * np.sqrt(T - 1) / den)

if __name__ == "__main__":
    series = {}; turns = {}
    for name, fn in {**STRATS, **REFERENCE}.items():
        series[name], turns[name] = run(fn)
    bench = px[BENCH].pct_change().reindex(series[name].index).fillna(0)
    series["SPY buy & hold (benchmark)"] = bench; turns["SPY buy & hold (benchmark)"] = 0
    daily = pd.DataFrame(series); daily.to_csv("data/daily_returns.csv")
    bm = monthly(bench)
    act = {k: monthly(v) - bm for k, v in series.items() if k in STRATS}
    ir_trials = [a.mean() / a.std() for a in act.values()]
    rows = []
    for k, r in series.items():
        full, dev, hold = stats(r), stats(r[:SPLIT].iloc[:-1]), stats(r[SPLIT:])
        row = dict(strategy=k, cagr_full=full["cagr"], cagr_dev=dev["cagr"], cagr_holdout=hold["cagr"],
                   vol=full["vol"], sharpe_full=full["sharpe"], sharpe_holdout=hold["sharpe"],
                   maxdd=full["maxdd"], turnover_x=turns[k])
        if k in STRATS:
            a = act[k]; roll = ((1 + r).rolling(1260).apply(np.prod, raw=True) > (1 + bench).rolling(1260).apply(np.prod, raw=True))
            row.update(active_ann=a.mean() * 12, info_ratio=a.mean() / a.std() * np.sqrt(12),
                       dsr=deflated_sharpe(a, ir_trials), win5y=roll[r.index[1259]:].mean(),
                       beat_holdout=hold["cagr"] > stats(bench[SPLIT:])["cagr"])
            row["PASS"] = bool(row["beat_holdout"] and row["dsr"] > 0.95 and row["win5y"] > 0.5)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("strategy"); res.to_csv("results.csv")
    with open("journal.jsonl", "a") as f:
        for k in STRATS:
            f.write(json.dumps(dict(run=dt.date.today().isoformat(), strategy=k, cost_bps=COST_BPS,
                                    data_through=str(px.index[-1].date()), **{c: (None if pd.isna(v) else float(v)) for c, v in res.loc[k].items()})) + "\n")
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(f"period {daily.index[0].date()} -> {daily.index[-1].date()}, holdout from {SPLIT}, trials={len(STRATS)}")
    print(res.to_string())
