"""Download quarterly statements, daily market cap and sector for S&P 500 members since 2016."""
import json, time, urllib.request, urllib.error, pickle
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
B = "https://financialmodelingprep.com/stable/"
def get(path):
    for k in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(B + path, headers={"User-Agent": "fund-lab"}), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(5 * (k + 1)); continue
            return {"error": e.code}
        except Exception as e:
            time.sleep(2)
    return {"error": "timeout"}
def one(s):
    return s, dict(inc=get(f"income-statement?symbol={s}&period=quarter&limit=52"),
                   bal=get(f"balance-sheet-statement?symbol={s}&period=quarter&limit=52"),
                   cap=get(f"historical-market-capitalization?symbol={s}&from=2015-06-01&limit=5000"),
                   prof=get(f"profile?symbol={s}"))
if __name__ == "__main__":
    sp = pd.read_csv("data/sp500_spans.csv", parse_dates=["start", "end"])
    px = pd.read_pickle("data/stocks/adjclose.pkl")
    syms = sorted(s for s in sp[sp.end >= "2016-01-01"].symbol.unique() if px[s].notna().any())
    print(len(syms), "symbols", flush=True)
    out = {}
    with ThreadPoolExecutor(6) as ex:
        for i, (s, d) in enumerate(ex.map(one, syms)):
            out[s] = d
            if i % 100 == 0: print(i, s, flush=True)
    pickle.dump(out, open("data/stocks/fund_raw.pkl", "wb"))
    for k in ["inc", "bal", "cap", "prof"]:
        ok = sum(isinstance(v[k], list) and len(v[k]) > 0 for v in out.values())
        print(k, "ok", ok, "| median rows", pd.Series([len(v[k]) for v in out.values() if isinstance(v[k], list)]).median())
    errs = {s: v[k] for s, v in out.items() for k in v if isinstance(v[k], dict)}
    print("errors", len(errs), list(errs.items())[:5])
