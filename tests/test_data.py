"""The price loader must not silently lose a finished trading day."""

import numpy as np
import pandas as pd

from marketalgo import data


def stamp(day: str, clock: str = "16:00") -> int:
    return int(pd.Timestamp(f"{day} {clock}", tz="America/New_York").timestamp())


def bars(last_close=np.nan):
    days = pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01"])
    return pd.DataFrame({"close": [728.32, 732.92, last_close], "adj": [728.32, 732.92, last_close]}, index=days)


def test_an_empty_latest_bar_is_filled_from_that_days_closing_price():
    out = data.fill_blank_last_bar(bars(), {"regularMarketPrice": 739.05, "regularMarketTime": stamp("2026-12-01")})
    assert out.loc["2026-12-01"].tolist() == [739.05, 739.05]
    assert out.iloc[:2].equals(bars().iloc[:2])                       # earlier days are untouched


def test_an_empty_bar_is_not_filled_with_another_days_price():
    stale = data.fill_blank_last_bar(bars(), {"regularMarketPrice": 732.92, "regularMarketTime": stamp("2026-11-30")})
    assert stale.iloc[-1].isna().all()                                # the caller then drops it
    assert data.fill_blank_last_bar(bars(), {}).iloc[-1].isna().all()


def test_a_bar_that_already_has_a_price_is_left_alone():
    out = data.fill_blank_last_bar(bars(738.00), {"regularMarketPrice": 739.05, "regularMarketTime": stamp("2026-12-01")})
    assert out.loc["2026-12-01"].tolist() == [738.00, 738.00]
