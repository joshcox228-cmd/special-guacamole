"""Combine the two halves of the portfolio into one set of holdings and orders.

Half the account follows the managed S&P 500 exposure (managed.py); the other half follows
the fund-rotation rule (backtest.py). This module turns both into whole-account targets
and, given current holdings, into the trades needed.
"""

from __future__ import annotations

import math

import pandas as pd

from .config import Config
from .managed import ManagedConfig, split


def sleeves(cfg: Config) -> list[tuple[ManagedConfig, float]]:
    """The volatility-managed sleeves as (settings, share of the account)."""
    return [(ManagedConfig(index=index, fund2x=fund2x, fast_lookback=cfg.managed_fast_lookback), share)
            for index, fund2x, share in cfg.managed]


def account_weights(rule_weights: pd.Series, exposures: dict[str, float], cfg: Config) -> pd.Series:
    """Whole-account weights. `rule_weights` are the fund rule's weights as if it ran the
    whole account (they sum to 1; a negative cash weight is a margin loan). `exposures`
    maps each managed sleeve's 1x fund to its exposure, between 0 and 2. Cash left idle in
    one sleeve offsets borrowing by the fund rule."""
    w = (rule_weights * cfg.rule_weight).copy()
    for mcfg, share in sleeves(cfg):
        for ticker in (mcfg.index, mcfg.fund2x, cfg.cash):
            if ticker not in w.index:
                w[ticker] = 0.0
        parts = split(exposures[mcfg.index])
        w[mcfg.index] += share * parts["index"]
        w[mcfg.fund2x] += share * parts["fund2x"]
        w[cfg.cash] += share * parts["cash"]
    for fund, _, share in cfg.fixed:                    # slices that are simply held
        w[fund] = w.get(fund, 0.0) + share
    return w


def orders(weights: pd.Series, prices: pd.Series, value: float, holdings: dict[str, float] | None = None,
           cash_ticker: str = "SHY", min_trade: float = 0.02, frozen: set[str] | None = None) -> pd.DataFrame:
    """Target share counts for an account worth `value` and the trades to get there.

    Whole shares, rounded to the nearest. Spare money is left as cash (the cash fund is not bought).
    When holdings are given, a difference worth less than `min_trade` of the account is
    left alone, so small drifts do not turn into pointless trades. Tickers in `frozen`
    are not traded at all today (for example fund-rule positions between reviews)."""
    holdings = dict(holdings or {})
    frozen = frozen or set()
    tickers = [t for t in weights.index if t != cash_ticker and (weights[t] > 0 or t in holdings)]
    tickers += [t for t in holdings if t not in tickers and t != cash_ticker]
    # Nearest whole share (rounding down every time would leave the account under-invested),
    # then give back shares if rounding alone would push the account into borrowing.
    exact = {t: value * float(weights.get(t, 0.0)) / float(prices[t]) for t in tickers}
    shares = {t: math.floor(x + 0.5) for t, x in exact.items()}
    budget = value * (1.0 - min(float(weights.get(cash_ticker, 0.0)), 0.0))   # rounding may use spare cash, never a loan
    while sum(shares[t] * float(prices[t]) for t in tickers) > budget + 1e-9:
        over = max((t for t in tickers if shares[t] > 0), key=lambda t: (shares[t] - exact[t]) * float(prices[t]), default=None)
        if over is None or shares[over] <= exact[over]:
            break
        shares[over] -= 1
    rows = []
    for t in tickers:
        w = float(weights.get(t, 0.0))
        price = float(prices[t])
        target = shares[t]
        held = float(holdings.get(t, 0.0))
        trade = target - held
        if t in frozen:
            trade = 0.0
        elif holdings and abs(trade * price) < min_trade * value and not (target == 0 and held > 0):
            trade = 0.0
        rows.append({"ticker": t, "weight": w, "price": price, "target": target, "held": held, "trade": trade,
                     "after": held + trade, "value": (held + trade) * price})
    return pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame(
        columns=["weight", "price", "target", "held", "trade", "after", "value"])


def review_due(today: pd.Timestamp, previous_day: pd.Timestamp, anchor: pd.Timestamp, every_days: int = 14) -> bool:
    """The fund rule is reviewed on a fixed two-week calendar: on the anchor date and every
    `every_days` after it, or on the first trading day after if the market was closed."""
    if today < anchor:
        return False
    latest = anchor + pd.Timedelta(days=every_days * ((today - anchor).days // every_days))
    return previous_day < latest <= today


def head_start(base: pd.Series, level: float, since: pd.Timestamp) -> tuple[bool, pd.Timestamp | None]:
    """A head start is exposure the owner bought before the rule called for it. It is a minimum
    that stays in force until the first close, on or after `since`, at which the rule's own level
    (`base`, before any dip boost) reaches it. From then on the rule is back in charge for good.
    Returns (still in force, the day it ended)."""
    seen = base.loc[since:]
    reached = seen[seen >= level - 1e-9]
    return (True, None) if reached.empty else (False, reached.index[0])


def exposure_held(holdings: dict[str, float], prices: pd.Series, value: float, mcfg: ManagedConfig,
                  share: float, rule_weight_in_index: float = 0.0) -> float:
    """The exposure a managed sleeve actually carries, as a multiple of its share of the
    account. Any part of the 1x fund that belongs to the fund rule is taken out first."""
    dollars = (holdings.get(mcfg.index, 0.0) * prices[mcfg.index] - rule_weight_in_index * value
               + 2 * holdings.get(mcfg.fund2x, 0.0) * prices[mcfg.fund2x])
    return float(dollars / (share * value))
