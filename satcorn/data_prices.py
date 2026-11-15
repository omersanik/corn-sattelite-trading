"""Daily closes via yfinance. NOT TESTED live (no network in the build sandbox).

Caveats:
- "ZC=F" is a spliced continuous contract: roll days create fake gaps. For the Monday->Tuesday trade it matters
  only if a roll falls inside the window; check for outliers.
- "CORN" is an ETF holding corn futures, so it carries roll/tracking costs. Verify fund and liquidity before use.
"""
from __future__ import annotations
import pandas as pd

from .config import DATA_DIR, PRICE_SYMBOL


def fetch_prices(symbol: str = PRICE_SYMBOL, start: str = "2010-01-01", end: str | None = None, cache: bool = True) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    out = df[["Close"]].rename(columns={"Close": "close"}).dropna()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    big = out["close"].pct_change().abs() > 0.08
    if big.any():
        print(f"WARNING: {int(big.sum())} daily moves > 8% (roll gaps or bad data?): {list(out.index[big][:5].date)}")
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        out.to_csv(DATA_DIR / f"prices_{symbol.replace('=', '_')}.csv")
    return out
