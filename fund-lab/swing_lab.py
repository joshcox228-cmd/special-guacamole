"""Four swing-style rules (about a 4-week hold) on point-in-time S&P 500 members, 2017 onward.

Each month end: rank eligible members, buy the top 30 equal-weight at the next day's close,
hold to the next month. Costs and pass criteria are the same as stock_lab.py.
"""
import json, pickle, datetime as dt
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
import lab, stock_lab as sl
from lab import stats, monthly

PRIOR_TRIALS = 14
px, raw_px, sp = sl.px, sl.raw_px, sl.sp
vol = pd.read_pickle("data/stocks/volume.pkl").reindex(px.index)
EARN = {}
for s, rows in pickle.load(open("data/stocks/earnings.pkl", "rb")).items():
    df = pd.DataFrame(rows)
    if df.empty: continue
    df["date"] = pd.to_datetime(df["date"]); df = df.dropna(subset=["epsActual", "epsEstimated"])
    df = df[df.epsEstimated.abs() >= 0.05]
    EARN[s] = (df.assign(surprise=(df.epsActual - df.epsEstimated) / df.epsEstimated.abs()).sort_values("date")[["date", "surprise"]])

def snapshot(d):
    mem = sp[(sp.start <= d) & (sp.end > d)].symbol.unique()
    loc = px.index.get_loc(d); rows = {}
    for s in mem:
        if raw_px[s].iloc[loc - 273: loc + 1].isna().sum() > 5 or np.isnan(raw_px[s].iloc[loc]): continue
        p = px[s].iloc[loc - 252: loc + 1]; r = p.pct_change()
        uptrend = p.iloc[-1] > p.tail(200).mean()
        row = {}
        # 1. mean reversion: biggest 1-month losers that are still in a long-term uptrend
        if uptrend: row["meanrev"] = -(p.iloc[-1] / p.iloc[-22] - 1)
        # 2. earnings drift: size of the latest earnings surprise, reported in the last 60 days
        e = EARN.get(s)
        if e is not None:
            e = e[(e.date < d) & (e.date >= d - pd.Timedelta(days=60))]
            if len(e): row["drift"] = e.surprise.iloc[-1]
        # 3. volatility contraction: tightest recent range, in an uptrend, within 15% of the 1-year high
        if uptrend and p.iloc[-1] >= 0.85 * p.max() and r.tail(100).std() > 0:
            row["contraction"] = -(r.tail(10).std() / r.tail(100).std())
        # 4. volume accumulation: 50-day volume on up days vs down days
        v = vol[s].iloc[loc - 49: loc + 1]; rr = r.tail(50)
        dn = v[rr.values < 0].sum()
        if dn > 0 and v.notna().sum() >= 45: row["accumulation"] = v[rr.values > 0].sum() / dn
        rows[s] = row
    return pd.DataFrame(rows).T.reindex(columns=["meanrev", "drift", "contraction", "accumulation"]).astype(float)

STRATS = {"Mean reversion (oversold in uptrend)": "meanrev", "Earnings drift (surprise)": "drift",
          "Volatility contraction": "contraction", "Volume accumulation": "accumulation"}

if __name__ == "__main__":
    me = [d for d in pd.Series(px.index, index=px.index).groupby(px.index.to_period("M")).last()
          if pd.Timestamp("2016-12-01") <= d < px.index[-1] - pd.Timedelta(days=5)]
    snaps = {d: snapshot(d) for d in me}
    print("avg candidates per month:", pd.DataFrame({d: t.notna().sum() for d, t in snaps.items()}).T.mean().round(0).to_dict())
    series, turns, picks = {}, {}, {}
    for k, c in STRATS.items():
        series[k], t, picks[k] = sl.run(snaps, c); turns[k] = t * 3          # monthly, not quarterly
    idx = series[k].index
    bench = sl.etf["SPY"].pct_change().reindex(idx).fillna(0)
    series["SPY buy & hold (benchmark)"] = bench; turns["SPY buy & hold (benchmark)"] = 0
    pd.DataFrame(series).to_csv("data/swing_daily_returns.csv")
    lab.px = sl.etf.ffill()
    bm = monthly(bench); act = {k: monthly(series[k]) - bm for k in STRATS}
    prior = pd.read_csv("data/stock_daily_returns.csv", index_col=0, parse_dates=True)
    irs = [a.mean() / a.std() for a in act.values()] + [
        (lambda a: a.mean() / a.std())(monthly(prior[c]) - monthly(prior["SPY buy & hold (benchmark)"]))
        for c in prior.columns if "reference" not in c and "benchmark" not in c]
    n_trials = PRIOR_TRIALS + len(STRATS); g = 0.5772156649; rows = []
    for k, r in series.items():
        full, dev, hold = stats(r), stats(r[:sl.SPLIT].iloc[:-1]), stats(r[sl.SPLIT:])
        row = dict(strategy=k, cagr_full=full["cagr"], cagr_dev=dev["cagr"], cagr_holdout=hold["cagr"], vol=full["vol"],
                   sharpe=full["sharpe"], maxdd=full["maxdd"], turnover_x=turns[k])
        if k in STRATS:
            a = act[k]; w = 756; sr = a.mean() / a.std()
            roll = (1 + r).rolling(w).apply(np.prod, raw=True) > (1 + bench).rolling(w).apply(np.prod, raw=True)
            sr0 = np.std(irs, ddof=1) * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * np.e)))
            den = np.sqrt(1 - skew(a) * sr + (kurtosis(a, fisher=False) - 1) / 4 * sr ** 2)
            row.update(active_ann=a.mean() * 12, info_ratio=sr * np.sqrt(12), dsr=norm.cdf((sr - sr0) * np.sqrt(len(a) - 1) / den),
                       win3y=roll[r.index[w - 1]:].mean(), beat_holdout=hold["cagr"] > stats(bench[sl.SPLIT:])["cagr"])
            row["PASS"] = bool(row["beat_holdout"] and row["dsr"] > 0.95 and row["win3y"] > 0.5)
        rows.append(row)
    res = pd.DataFrame(rows).set_index("strategy"); res.to_csv("swing_results.csv")
    with open("journal.jsonl", "a") as f:
        for k in STRATS:
            f.write(json.dumps(dict(run=dt.date.today().isoformat(), batch="swing-2017+", strategy=k, cost_bps=sl.COST_BPS,
                    **{c: (None if pd.isna(v) else float(v)) for c, v in res.loc[k].items()})) + "\n")
    pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
    print(f"period {idx[0].date()} -> {idx[-1].date()}, holdout from {sl.SPLIT}, trials counted={n_trials}")
    print(res.to_string())
    yr = pd.DataFrame(series).groupby(idx.year).apply(lambda x: (1 + x).prod() - 1)
    print(yr.round(3).to_string())
