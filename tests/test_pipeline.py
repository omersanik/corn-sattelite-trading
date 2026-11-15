import numpy as np
import pandas as pd
from satcorn.synthetic import make_synthetic
from satcorn.config import Params
from satcorn.pipeline import run_all
from satcorn.features import build_table, ImpliedRatingModel, make_signals


def _run(edge, seed, n_seasons=40):
    ndvi, usda, yields, prices = make_synthetic(n_seasons=n_seasons, edge=edge, seed=seed)
    # n_perm_t1=10: these tests check the backtest; the Test 1 shuffle test is tested in test_core.py (300 shuffles here took minutes)
    return run_all(ndvi, usda, yields, prices, Params(n_perm=1000, n_perm_t1=10))


def test_planted_signal_is_detected():
    res = _run(edge=1.0, seed=1)
    assert res["test1_condition"]["corr_oos"] > 0.5        # corr_oos replaced the biased corr_deseasonalised (README log)
    assert res["test1b_predictive"]["pearson"] > 0.2
    t3 = res["test3_backtest"]
    assert t3["n_trades"] > 30
    assert t3["mean_net_per_trade_pct"] > 0
    assert t3["permutation_p_value"] < 0.05


def test_null_world_does_not_invent_an_edge():
    # No price reaction at all: the backtest should rarely look significant.
    false_pos = 0
    for seed in range(10):
        res = _run(edge=0.0, seed=100 + seed)
        t3 = res["test3_backtest"]
        if t3["n_trades"] and t3["permutation_p_value"] < 0.05 and t3["mean_net_per_trade_pct"] > 0:
            false_pos += 1
    assert false_pos <= 2


def test_yield_model_uses_satellite_information():
    res = _run(edge=1.0, seed=2, n_seasons=30)
    t2 = res["test2_yield"]
    assert t2["rmse_trend_plus_ndvi"] < t2["rmse_trend_only"]


def test_no_lookahead_model_never_sees_held_out_season():
    ndvi, usda, _, _ = make_synthetic(n_seasons=8, edge=1.0, seed=3)
    table = build_table(ndvi, usda)
    from satcorn.features import loso_implied
    base = loso_implied(table, 4)
    # poison one season's ratings: out-of-sample predictions for THAT season must not change
    poisoned = usda.copy()
    yr = table["year"].iloc[0]
    mask = pd.to_datetime(poisoned["week_ending"]).dt.isocalendar().year == yr
    poisoned.loc[mask, "ge"] = 0.0
    t2 = build_table(ndvi, poisoned)
    after = loso_implied(t2, 4)
    sel = table["year"] == yr
    assert np.allclose(base[sel].dropna(), after[sel].dropna())


def test_signal_direction():
    table = pd.DataFrame({
        "year": [2020, 2020], "week": [25, 26],
        "week_ending": pd.to_datetime(["2020-06-21", "2020-06-28"]),
        "implied": [60.0, 72.0], "ge_prev": [66.0, 66.0]})
    s = make_signals(table, theta=3.0)
    assert list(s["side"]) == [1, -1]   # worse than published -> long; healthier -> short
