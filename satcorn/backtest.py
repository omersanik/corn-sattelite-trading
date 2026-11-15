"""Test 3: trade the signal in the price series, with costs, and test whether the result beats luck."""
from __future__ import annotations
import numpy as np
import pandas as pd


def run_backtest(signals: pd.DataFrame, prices: pd.DataFrame, hold_days: int = 1, cost_bps: float = 10.0) -> pd.DataFrame:
    """Enter at the close of the entry date (Monday, BEFORE the release), exit `hold_days` trading days later.
    Trades whose entry date is not an actual trading day are skipped (no look-ahead via holiday shifts)."""
    px = prices["close"].sort_index()
    idx = px.index
    rows = []
    for _, s in signals.iterrows():
        entry = pd.Timestamp(s["entry_date"]).normalize()
        pos = idx.searchsorted(entry)
        if pos >= len(idx) or idx[pos].normalize() != entry:
            continue
        j = pos + hold_days
        if j >= len(idx):
            continue
        gross = float(px.iloc[j] / px.iloc[pos] - 1.0)
        net = float(s["side"] * gross - cost_bps / 1e4)
        rows.append({"year": s["year"], "week": s["week"], "entry_date": idx[pos], "exit_date": idx[j],
                     "side": int(s["side"]), "gap": float(s["gap"]), "asset_return": gross, "net_return": net})
    return pd.DataFrame(rows)


def summarize(trades: pd.DataFrame, n_perm: int = 5000, seed: int = 42, return_null: bool = False) -> dict:
    """Stats + sign-flip permutation test (does the DIRECTION of the signal matter?) + bootstrap CI.
    return_null=True also returns the random-direction means (gross, per trade) under "_null" (for the video's histogram)."""
    if trades.empty:
        return {"n_trades": 0}
    rng = np.random.default_rng(seed)
    net = trades["net_return"].to_numpy()
    raw = trades["asset_return"].to_numpy()
    side = trades["side"].to_numpy()
    obs = float(np.mean(side * raw))
    null = np.array([np.mean(rng.choice([-1, 1], size=len(raw)) * raw) for _ in range(n_perm)])
    p_perm = float((np.sum(null >= obs) + 1) / (n_perm + 1))
    boots = np.array([rng.choice(net, size=len(net), replace=True).mean() for _ in range(n_perm)])
    equity = np.cumprod(1 + net)
    dd = float(np.min(equity / np.maximum.accumulate(equity) - 1))
    tstat = float(net.mean() / (net.std(ddof=1) / np.sqrt(len(net)))) if len(net) > 2 and net.std(ddof=1) > 0 else float("nan")
    out = {
        "n_trades": int(len(net)),
        "hit_rate": float((net > 0).mean()),
        "mean_net_per_trade_pct": float(100 * net.mean()),
        "bootstrap_95ci_pct": (float(100 * np.percentile(boots, 2.5)), float(100 * np.percentile(boots, 97.5))),
        "t_stat": tstat,
        "total_return_pct": float(100 * (equity[-1] - 1)),
        "max_drawdown_pct": float(100 * dd),
        "permutation_p_value": p_perm,
        "always_long_mean_pct": float(100 * raw.mean()),
    }
    if return_null:
        out["_null"], out["_obs_gross"] = null, obs
    return out
