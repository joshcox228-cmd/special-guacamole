"""Download daily total-return (dividend-adjusted) prices from Yahoo Finance."""
import json, sys, time, urllib.request
import pandas as pd

UNIVERSE = ["SPY","QQQ","IWM","EFA","EEM","TLT","IEF","SHY","GLD","VNQ","DBC",
            "XLK","XLF","XLE","XLV","XLY","XLP","XLI","XLU","XLB","BIL"]

def fetch(sym):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
           f"?period1=0&period2={int(time.time())}&interval=1d&events=div%2Csplits")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.load(r)["chart"]["result"][0]
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    return pd.Series(res["indicators"]["adjclose"][0]["adjclose"], index=idx, name=sym)

if __name__ == "__main__":
    out = {}
    for s in UNIVERSE:
        for attempt in range(4):
            try:
                out[s] = fetch(s); print(s, len(out[s]), out[s].index[0].date()); break
            except Exception as e:
                print(s, "retry", e, file=sys.stderr); time.sleep(2 * (attempt + 1))
        time.sleep(0.4)
    df = pd.DataFrame(out).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_csv("data/prices.csv")
    print(df.shape, df.index[-1].date())
