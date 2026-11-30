"""Rebuild S&P 500 membership through time from FMP's change log (point-in-time universe)."""
import json, urllib.request
import pandas as pd
B = "https://financialmodelingprep.com/stable/"
def get(path):
    with urllib.request.urlopen(urllib.request.Request(B + path, headers={"User-Agent": "fund-lab"}), timeout=60) as r:
        return json.load(r)

def build(start="2005-01-01"):
    cur = {x["symbol"] for x in get("sp500-constituent")}
    ch = pd.DataFrame(get("historical-sp500-constituent"))
    ch["date"] = pd.to_datetime(ch["date"]); ch = ch.sort_values("date", ascending=False)
    spans, member, since = [], set(cur), {s: None for s in cur}
    end_open = pd.Timestamp.today().normalize()
    live_until = {s: end_open for s in cur}
    for _, r in ch.iterrows():                      # walk backwards in time
        d = r["date"]
        a, rm = (r.get("symbol") or r.get("addedTicker") or "").strip(), (r.get("removedTicker") or "").strip()
        if a and a in member and r.get("addedSecurity"):
            spans.append((a, d, live_until.pop(a))); member.discard(a)
        if rm and rm not in member:
            member.add(rm); live_until[rm] = d
    for s in member: spans.append((s, pd.Timestamp("1900-01-01"), live_until[s]))
    sp = pd.DataFrame(spans, columns=["symbol", "start", "end"])
    return sp[sp["end"] >= start].reset_index(drop=True), len(cur)

if __name__ == "__main__":
    sp, n = build(); sp.to_csv("data/sp500_spans.csv", index=False)
    print("current members", n, "| spans", len(sp), "| unique symbols since 2005:", sp.symbol.nunique())
    for d in ["2005-06-30", "2010-06-30", "2015-06-30", "2020-06-30", "2026-06-30"]:
        t = pd.Timestamp(d); print(d, ((sp.start <= t) & (sp.end > t)).sum())
