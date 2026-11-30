"""Download daily volume and earnings-surprise history for S&P 500 members since 2016."""
import pickle
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from fetch_fund import get
def one(s):
    p = get(f"historical-price-eod/dividend-adjusted?symbol={s}&from=2015-06-01")
    e = get(f"earnings?symbol={s}&limit=60")
    vol = pd.Series({x["date"]: x["volume"] for x in p}, dtype=float) if isinstance(p, list) else pd.Series(dtype=float)
    return s, vol, (e if isinstance(e, list) else [])
if __name__ == "__main__":
    syms = sorted(pickle.load(open("data/stocks/fund_raw.pkl", "rb")))
    vols, earn = {}, {}
    with ThreadPoolExecutor(6) as ex:
        for i, (s, v, e) in enumerate(ex.map(one, syms)):
            vols[s], earn[s] = v, e
            if i % 200 == 0: print(i, s, flush=True)
    v = pd.DataFrame(vols); v.index = pd.to_datetime(v.index); v.sort_index().to_pickle("data/stocks/volume.pkl")
    pickle.dump(earn, open("data/stocks/earnings.pkl", "wb"))
    print("volume", v.shape, "| symbols with earnings", sum(len(e) > 0 for e in earn.values()))
