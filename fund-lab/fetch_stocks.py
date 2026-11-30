"""Download dividend-adjusted daily closes for every past and present S&P 500 member."""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B = "https://financialmodelingprep.com/stable/"
def prices(sym):
    url = f"{B}historical-price-eod/dividend-adjusted?symbol={sym}&from=2004-01-01"
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "fund-lab"}), timeout=90) as r:
                d = json.load(r)
            return sym, pd.Series({x["date"]: x["adjClose"] for x in d}, name=sym, dtype=float)
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(5 * (k + 1)); continue
            return sym, f"HTTP {e.code}"
        except Exception as e:
            time.sleep(2); err = str(e)
    return sym, err
if __name__ == "__main__":
    syms = sorted(pd.read_csv("data/sp500_spans.csv").symbol.unique())
    out, bad = {}, {}
    with ThreadPoolExecutor(6) as ex:
        for i, (s, v) in enumerate(ex.map(prices, syms)):
            if isinstance(v, str): bad[s] = v
            else: out[s] = v
            if i % 100 == 0: print(i, s, flush=True)
    df = pd.DataFrame(out); df.index = pd.to_datetime(df.index); df = df.sort_index()
    df.to_pickle("data/stocks/adjclose.pkl")
    print("shape", df.shape, "errors", len(bad), list(bad.items())[:10])
