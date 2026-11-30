"""Stock-selection tests on point-in-time S&P 500 members, 2017 onward. Benchmark = SPY.

Each rule: at quarter end, rank eligible members, buy the top 30 equal-weight, trade at the
next day's close, pay COST_BPS on dollars traded. Financial data is only used after its filing date.
"""
import json, pickle, datetime as dt
import numpy as np, pandas as pd
from lab import stats, monthly, deflated_sharpe

COST_BPS, N_HOLD, PRIOR_TRIALS = 10.0, 30, 7
START, SPLIT = "2017-01-01", "2022-01-01"
px = pd.read_pickle("data/stocks/adjclose.pkl")
raw_px = px.copy(); px = px.ffill()
sp = pd.read_csv("data/sp500_spans.csv", parse_dates=["start", "end"])
raw = pickle.load(open("data/stocks/fund_raw.pkl", "rb"))
etf = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)

def frame(rows, cols):
    df = pd.DataFrame(rows)
    if df.empty or "date" not in df: return None
    df["date"] = pd.to_datetime(df["date"])
    av = pd.to_datetime(df.get("filingDate"), errors="coerce")
    df["avail"] = av.fillna(df["date"] + pd.Timedelta(days=60))
    return df.sort_values("date")[["date", "avail"] + [c for c in cols if c in df]]
INC = {s: frame(v["inc"], ["netIncome", "grossProfit", "revenue"]) for s, v in raw.items() if isinstance(v["inc"], list)}
BAL = {s: frame(v["bal"], ["totalAssets"]) for s, v in raw.items() if isinstance(v["bal"], list)}
CAP = {s: pd.DataFrame(v["cap"]).assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["marketCap"].sort_index()
       for s, v in raw.items() if isinstance(v["cap"], list) and v["cap"]}
SECTOR = {s: (v["prof"][0].get("sector") if isinstance(v["prof"], list) and v["prof"] else None) for s, v in raw.items()}

def fundamentals(s, d):
    i, b, c = INC.get(s), BAL.get(s), CAP.get(s)
    if i is None or b is None or c is None: return None
    i = i[i.avail <= d].tail(4); b = b[b.avail <= d].tail(1); c = c[:d]
    if len(i) < 4 or b.empty or c.empty or (d - i.date.iloc[-1]).days > 200 or (d - c.index[-1]).days > 10: return None
    return dict(ni=i.netIncome.sum(), gp=i.grossProfit.sum(), assets=b.totalAssets.iloc[0], cap=c.iloc[-1])

def snapshot(d):
    """Factor table for eligible members on signal date d."""
    mem = sp[(sp.start <= d) & (sp.end > d)].symbol.unique()
    loc = px.index.get_loc(d); rows = {}
    for s in mem:
        h = raw_px[s].iloc[loc - 273: loc + 1]
        if h.isna().sum() > 5 or np.isnan(raw_px[s].iloc[loc]): continue
        p = px[s].iloc[loc - 273: loc + 1]
        r = dict(mom=p.iloc[-22] / p.iloc[-253] - 1, lowvol=-p.pct_change().tail(252).std())
        f = fundamentals(s, d)
        if f and f["cap"] > 0:
            r["value"] = f["ni"] / f["cap"]
            if SECTOR.get(s) not in ("Financial Services", "Real Estate") and f["assets"] > 0:
                r["quality"] = f["gp"] / f["assets"]
        rows[s] = r
    t = pd.DataFrame(rows).T
    rk = t.rank(pct=True)
    t["val_mom"] = rk[["value", "mom"]].mean(axis=1, skipna=False)
    t["qual_val"] = rk[["quality", "value"]].mean(axis=1, skipna=False)
    t["qual_val_mom"] = rk[["quality", "value", "mom"]].mean(axis=1, skipna=False)
    t["all"] = 1.0
    return t, len(mem)

STRATS = {"Momentum (12-1 month)": "mom", "Value (earnings yield)": "value", "Quality (gross profitability)": "quality",
          "Low volatility": "lowvol", "Value + momentum": "val_mom", "Quality + value": "qual_val",
          "Quality + value + momentum": "qual_val_mom"}
REFERENCE = {"Equal-weight all members (reference)": "all"}

def run(snaps, col):
    rets = px.pct_change().fillna(0); days = px.index[px.index >= START]
    exec_day = {px.index[px.index.get_loc(d) + 1]: d for d in snaps}
    first = min(exec_day)
    hold, out, turn, picks = pd.Series(dtype=float), [], [], {}
    for day in days:
        if len(hold):
            hold = hold * (1 + rets.loc[day, hold.index]); r = hold.sum() - 1; hold /= hold.sum()
        else: r = 0.0
        if day in exec_day:
            sc = snaps[exec_day[day]][col].dropna()
            sel = sc.index if col == "all" else sc.sort_values(ascending=False).head(N_HOLD).index
            tgt = pd.Series(1.0 / len(sel), index=sel); picks[day] = list(sel)
            both = tgt.index.union(hold.index)
            t = (tgt.reindex(both, fill_value=0) - hold.reindex(both, fill_value=0)).abs().sum() if day != first else 1.0
            r -= t * COST_BPS / 1e4; turn.append(t); hold = tgt
        out.append(r)
    return pd.Series(out, index=days)[first:].iloc[1:], 4 * np.mean(turn[1:]) / 2, picks

if __name__ == "__main__":
    qe = [d for d in pd.Series(px.index, index=px.index).groupby(px.index.to_period("Q")).last()
          if pd.Timestamp("2016-12-01") <= d < px.index[-1] - pd.Timedelta(days=5)]
    snaps, cov = {}, []
    for d in qe:
        snaps[d], n = snapshot(d); t = snaps[d]
        cov.append((d.date(), n, len(t), t.value.notna().sum(), t.quality.notna().sum()))
    cv = pd.DataFrame(cov, columns=["date", "members", "eligible", "with_value", "with_quality"])
    print(cv.iloc[::6].to_string(index=False)); print("mean eligible share", round((cv.eligible / cv.members).mean(), 3))
    series, turns, picks = {}, {}, {}
    for k, c in {**STRATS, **REFERENCE}.items(): series[k], turns[k], picks[k] = run(snaps, c)
    idx = series[k].index
    bench = etf["SPY"].pct_change().reindex(idx).fillna(0)
    series["SPY buy & hold (benchmark)"] = bench; turns["SPY buy & hold (benchmark)"] = 0
    pd.DataFrame(series).to_csv("data/stock_daily_returns.csv")
    import lab; lab.px = etf.ffill()                                   # cash series for Sharpe
    bm = monthly(bench); act = {k: monthly(series[k]) - bm for k in STRATS}
    irs = [a.mean() / a.std() for a in act.values()]
    n_trials = PRIOR_TRIALS + len(STRATS)
    rows = []
    for k, r in series.items():
        full, dev, hold = stats(r), stats(r[:SPLIT].iloc[:-1]), stats(r[SPLIT:])
        row = dict(strategy=k, cagr_full=full["cagr"], cagr_dev=dev["cagr"], cagr_holdout=hold["cagr"], vol=full["vol"],
                   sharpe=full["sharpe"], maxdd=full["maxdd"], turnover_x=turns[k])
        if k in STRATS:
            a = act[k]; w = 756
            roll = (1 + r).rolling(w).apply(np.prod, raw=True) > (1 + bench).rolling(w).apply(np.prod, raw=True)
            # deflated Sharpe with the expected-max threshold computed for ALL trials logged so far
            from scipy.stats import norm, skew, kurtosis
            g = 0.5772156649; sr = a.mean() / a.std()
            sr0 = np.std(irs, ddof=1) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
            den = np.sqrt(1 - skew(a) * sr + (kurtosis(a, fisher=False) - 1) / 4 * sr ** 2)
            row.update(active_ann=a.mean() * 12, info_ratio=sr * np.sqrt(12), dsr=norm.cdf((sr - sr0) * np.sqrt(len(a) - 1) / den),
                       win3y=roll[r.index[w - 1]:].mean(), beat_holdout=hold["cagr"] > stats(bench[SPLIT:])["cagr"])
            row["PASS"] = bool(row["beat_holdout"] and row["dsr"] > 0.95 and row["win3y"] > 0.5)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("strategy"); res.to_csv("stock_results.csv")
    json.dump({k: {str(d.date()): v for d, v in p.items()} for k, p in picks.items() if k in STRATS}, open("data/stock_picks.json", "w"))
    with open("journal.jsonl", "a") as f:
        for k in STRATS:
            f.write(json.dumps(dict(run=dt.date.today().isoformat(), batch="stocks-2017+", strategy=k, cost_bps=COST_BPS,
                    **{c: (None if pd.isna(v) else float(v)) for c, v in res.loc[k].items()})) + "\n")
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(f"period {idx[0].date()} -> {idx[-1].date()}, holdout from {SPLIT}, trials counted={n_trials}")
    print(res.to_string())
