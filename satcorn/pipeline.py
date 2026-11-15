"""Run the three tests in order. Stop trusting results if Test 1 fails."""
from __future__ import annotations
import pandas as pd

from .config import Params
from .features import build_table, loso_components, make_signals
from .validate import test1_condition, test1b_predictive, test1_permutation, test2_yield
from .backtest import run_backtest, summarize


def run_all(ndvi: pd.DataFrame, usda: pd.DataFrame, yields: pd.DataFrame, prices: pd.DataFrame, p: Params = Params()) -> dict:
    table = build_table(ndvi, usda)
    comps = loso_components(table, p.min_train_seasons)
    table["implied"], table["base"] = comps["implied"], comps["base"]
    res = {
        "test1_condition": test1_condition(table),
        "test1_permutation": test1_permutation(table, p.n_perm_t1, p.seed, p.min_train_seasons),
        "test1b_predictive": test1b_predictive(table, p.theta),
        "test2_yield": test2_yield(table, yields),
    }
    signals = make_signals(table, p.theta, p.allow_short)
    trades = run_backtest(signals, prices, p.hold_days, p.cost_bps)
    res["test3_backtest"] = summarize(trades, p.n_perm, p.seed)
    # ablation: the same strategy with the satellite switched off (trades only on how far the USDA rating sits from its seasonal norm)
    t0 = table.copy()
    t0["implied"] = t0["base"]
    trades0 = run_backtest(make_signals(t0, p.theta, p.allow_short), prices, p.hold_days, p.cost_bps)
    res["test3_ablation_no_satellite"] = summarize(trades0, p.n_perm, p.seed)
    res["_table"] = table
    res["_trades"] = trades
    res["_trades_no_satellite"] = trades0
    return res


def verdict(res: dict) -> str:
    t1, perm, t1b, t3 = res["test1_condition"], res["test1_permutation"], res["test1b_predictive"], res["test3_backtest"]
    r, p_perm = t1.get("corr_oos", float("nan")), perm.get("p_value_one_sided", 1.0)
    if not (r >= 0.3) or p_perm > 0.05:
        return (f"STOP: the satellite adds no reliable information about USDA ratings (corr {r:.2f}, "
                f"permutation p = {p_perm:.2f}). Fix or widen the data before trading anything.")
    if t1b.get("pearson_p", 1) > 0.05:
        return "Signal tracks ratings but does NOT predict the next rating change (Test 1b). No trade edge to expect."
    if t3.get("n_trades", 0) < 30:
        return "Too few trades to conclude anything. Add seasons/regions before trusting the backtest."
    abl = res.get("test3_ablation_no_satellite", {})
    if t3.get("permutation_p_value", 1) < 0.05 and t3.get("mean_net_per_trade_pct", 0) > 0:
        extra = (" The no-satellite version does worse, so the satellite is adding something."
                 if t3["mean_net_per_trade_pct"] > abl.get("mean_net_per_trade_pct", -9)
                 else " WARNING: the no-satellite version does as well, so this may just be USDA mean-reversion.")
        return "Promising on paper: direction beats chance after costs." + extra + " Confirm on the untouched 2026 season, then paper-trade live."
    return "No reliable edge after costs. That is a valid, publishable result."


def run_holdout(ndvi: pd.DataFrame, usda: pd.DataFrame, prices: pd.DataFrame, holdout_year: int, p: Params = Params()) -> dict:
    """Final exam: fit ONLY on seasons before `holdout_year`, freeze Params, evaluate on that one season.
    Run this once. If you change anything afterwards, the season is burned."""
    from .features import ImpliedRatingModel
    from .validate import test1b_predictive
    table = build_table(ndvi, usda)
    train = table[table["year"] < holdout_year]
    model = ImpliedRatingModel().fit(train)
    test = table[table["year"] == holdout_year].copy()
    test["implied"] = model.predict(test)
    test["base"] = test["week"].map(model.ge_base)            # the no-satellite expectation, also from training seasons only
    signals = make_signals(test, p.theta, p.allow_short)
    trades = run_backtest(signals, prices, p.hold_days, p.cost_bps)
    t0 = test.copy()
    t0["implied"] = t0["base"]                                 # ablation: same rule, satellite switched off
    trades0 = run_backtest(make_signals(t0, p.theta, p.allow_short), prices, p.hold_days, p.cost_bps)
    return {"holdout_year": holdout_year,
            "n_training_seasons": int(train.dropna(subset=["ndvi", "ge"])["year"].nunique()),
            "test1_condition": test1_condition(test),
            "test1b_predictive": test1b_predictive(test, p.theta),
            "backtest": summarize(trades, p.n_perm, p.seed),
            "backtest_no_satellite": summarize(trades0, p.n_perm, p.seed),
            "_trades": trades, "_trades_no_satellite": trades0, "_table": test}