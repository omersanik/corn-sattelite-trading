"""Synthetic world for testing the pipeline WITHOUT network access.

Latent crop health h drives NDVI immediately and drives the USDA rating with a one-week lag.
If `edge` > 0, the corn price reacts on release day (Tuesday) to the rating change. With edge=0 there
is NO tradable signal, which lets us prove the backtest does not invent one.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

WEEKS = list(range(23, 36))


def _sunday(year: int, week: int) -> pd.Timestamp:
    return pd.Timestamp(pd.Timestamp.fromisocalendar(year, week, 7)) if hasattr(pd.Timestamp, "fromisocalendar") \
        else pd.Timestamp(__import__("datetime").date.fromisocalendar(year, week, 7))


def make_synthetic(n_seasons: int = 12, start_year: int = 2012, edge: float = 1.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    ndvi_rows, usda_rows, yield_rows, price_parts = [], [], [], []
    price_level = 4.5
    for k in range(n_seasons):
        year = start_year + k
        h = rng.normal(0, 1.0)
        hs = {}
        for w in WEEKS:
            h = 0.85 * h + rng.normal(0, 0.5)
            hs[w] = h
        ge_by_week = {}
        for i, w in enumerate(WEEKS):
            seasonal = 0.55 + 0.30 * np.sin(np.pi * (w - 21) / 18)
            ndvi = seasonal + 0.04 * hs[w] + rng.normal(0, 0.012)
            h_lag = hs[WEEKS[i - 1]] if i > 0 else hs[w]
            ge = 66 + 5.0 * h_lag + rng.normal(0, 1.0)
            wk_end = _sunday(year, w)
            ndvi_rows.append((wk_end, ndvi))
            usda_rows.append((wk_end, ge))
            ge_by_week[w] = ge
        july = np.mean([hs[w] for w in range(26, 33)])
        yield_rows.append((year, 170 + 1.8 * (year - start_year) + 7.0 * july + rng.normal(0, 2.0)))

        # daily prices (business days) for the season
        days = pd.bdate_range(_sunday(year, WEEKS[0]) + pd.Timedelta(days=1), _sunday(year, WEEKS[-1] + 1))
        rets = pd.Series(rng.normal(0, 0.012, len(days)), index=days)
        if edge:
            for i, w in enumerate(WEEKS[1:], start=1):
                tue = _sunday(year, w) + pd.Timedelta(days=2)   # reaction day after Monday-4pm release
                if tue in rets.index:
                    rets.loc[tue] += -edge * 0.004 * (ge_by_week[w] - ge_by_week[WEEKS[i - 1]])
        px = price_level * (1 + rets).cumprod()
        price_level = float(px.iloc[-1])
        price_parts.append(px)
    ndvi = pd.DataFrame(ndvi_rows, columns=["week_ending", "ndvi"])
    usda = pd.DataFrame(usda_rows, columns=["week_ending", "ge"])
    yields = pd.DataFrame(yield_rows, columns=["year", "yield"])
    prices = pd.concat(price_parts).to_frame("close")
    return ndvi, usda, yields, prices
