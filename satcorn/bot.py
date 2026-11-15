"""Rule-based weekly bot. PAPER TRADING ONLY (live trading is deliberately not implemented).

Usage (from the project root):
  python -m satcorn.bot signal --demo          # dry run on synthetic data
  python -m satcorn.bot signal                 # compute this Monday's signal from cached real data
  python -m satcorn.bot trade                  # same, then place a PAPER order on Alpaca
  python -m satcorn.bot exit                   # close paper positions that reached their exit date

Safety: dry-run by default, hard paper=True, notional cap, kill switch file (create ./KILL_SWITCH to stop all orders).
Every signal and order is appended to logs/signals.csv and logs/trades.csv.
"""
from __future__ import annotations
import argparse
import os
from datetime import date
import numpy as np
import pandas as pd

from .config import Params, DATA_DIR, LOG_DIR, ROOT, PRICE_SYMBOL
from .features import build_table, ImpliedRatingModel

MAX_NOTIONAL = float(os.environ.get("BOT_MAX_NOTIONAL", "1000"))   # dollars per trade, hard cap
KILL_SWITCH = ROOT / "KILL_SWITCH"


def compute_live_signal(ndvi: pd.DataFrame, usda: pd.DataFrame, as_of: pd.Timestamp, p: Params = Params()) -> dict:
    """as_of = the Monday we trade. Uses NDVI up to the previous Sunday and the latest PUBLISHED rating only."""
    table = build_table(ndvi, usda)
    sunday = as_of - pd.Timedelta(days=1)
    row = table[table["week_ending"] == sunday]
    if row.empty or pd.isna(row["ndvi"].iloc[0]):
        return {"as_of": str(as_of.date()), "side": 0, "reason": "no NDVI for the latest week"}
    r = row.iloc[0]
    if pd.isna(r["ge_prev"]):
        return {"as_of": str(as_of.date()), "side": 0, "reason": "no previously published rating"}
    train = table[table["year"] < r["year"]]
    if train.dropna(subset=["ndvi", "ge"])["year"].nunique() < p.min_train_seasons:
        return {"as_of": str(as_of.date()), "side": 0, "reason": "not enough training seasons"}
    model = ImpliedRatingModel().fit(train)
    implied = float(model.predict(row).iloc[0])
    gap = implied - float(r["ge_prev"])
    side = 1 if gap <= -p.theta else (-1 if gap >= p.theta else 0)
    if side < 0 and not p.allow_short:
        side = 0
    return {"as_of": str(as_of.date()), "implied_rating": round(implied, 2), "last_published": float(r["ge_prev"]),
            "gap": round(gap, 2), "side": side, "reason": "ok"}


def _append(path, row: dict):
    LOG_DIR.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def place_paper_order(sig: dict, symbol: str, last_price: float, p: Params = Params()) -> dict:
    if KILL_SWITCH.exists():
        return {"status": "blocked", "why": "KILL_SWITCH file present"}
    if sig["side"] == 0:
        return {"status": "no_trade"}
    key, secret = os.environ.get("APCA_API_KEY_ID"), os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        return {"status": "blocked", "why": "set APCA_API_KEY_ID and APCA_API_SECRET_KEY (paper keys)"}
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    client = TradingClient(key, secret, paper=True)        # paper is hard-coded on purpose
    qty = int(MAX_NOTIONAL // last_price)
    if qty < 1:
        return {"status": "blocked", "why": "price too high for the notional cap"}
    side = OrderSide.BUY if sig["side"] > 0 else OrderSide.SELL
    order = client.submit_order(MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY))
    exit_date = (pd.Timestamp(sig["as_of"]) + pd.offsets.BDay(p.hold_days)).date()
    _append(LOG_DIR / "trades.csv", {"entry": sig["as_of"], "symbol": symbol, "qty": qty, "side": sig["side"],
                                     "exit_date": str(exit_date), "order_id": str(order.id), "open": True})
    return {"status": "submitted", "qty": qty, "exit_date": str(exit_date)}


def close_due_positions(today: date | None = None) -> list:
    path = LOG_DIR / "trades.csv"
    if not path.exists() or KILL_SWITCH.exists():
        return []
    from alpaca.trading.client import TradingClient
    client = TradingClient(os.environ["APCA_API_KEY_ID"], os.environ["APCA_API_SECRET_KEY"], paper=True)
    today = today or date.today()
    df = pd.read_csv(path)
    closed = []
    for i, r in df[df["open"] == True].iterrows():      # noqa: E712
        if pd.Timestamp(r["exit_date"]).date() <= today:
            client.close_position(r["symbol"])
            df.loc[i, "open"] = False
            closed.append(r["symbol"])
    df.to_csv(path, index=False)
    return closed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["signal", "trade", "exit"])
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--as-of", default=None, help="Monday to trade, YYYY-MM-DD (default: latest Monday)")
    a = ap.parse_args()
    p = Params()
    if a.cmd == "exit":
        print("closed:", close_due_positions())
        return
    if a.demo:
        from .synthetic import make_synthetic
        ndvi, usda, _, prices = make_synthetic(n_seasons=12, edge=1.0, seed=7)
        # pretend the newest week's rating is not published yet (it is released after the close)
        last = ndvi["week_ending"].iloc[-3]
        usda = usda[usda["week_ending"] < last]
        as_of = last + pd.Timedelta(days=1)
    else:
        ndvi = pd.read_csv(DATA_DIR / "ndvi_weekly.csv", parse_dates=["week_ending"])
        usda = pd.read_csv(DATA_DIR / "usda_condition.csv", parse_dates=["week_ending"])
        prices = pd.read_csv(DATA_DIR / f"prices_{PRICE_SYMBOL.replace('=', '_')}.csv", index_col=0, parse_dates=True)
        as_of = pd.Timestamp(a.as_of) if a.as_of else pd.Timestamp.today().normalize() - pd.Timedelta(days=pd.Timestamp.today().weekday())
    sig = compute_live_signal(ndvi, usda, as_of, p)
    print("signal:", sig)
    _append(LOG_DIR / "signals.csv", {**sig, "demo": a.demo})
    if a.cmd == "trade" and not a.demo:
        print("order:", place_paper_order(sig, PRICE_SYMBOL, float(prices["close"].iloc[-1]), p))


if __name__ == "__main__":
    main()
