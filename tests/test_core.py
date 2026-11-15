"""Guards for the lessons in the README decision log, the frozen settings, the 2026 holdout and the video chapters.
All synthetic / offline: no network, no API keys, never reads data/ (except nothing - the real-data run is done by hand)."""
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from satcorn.config import Params, HOLDOUT_YEAR, ROOT
from satcorn.synthetic import make_synthetic
from satcorn.features import build_table, loso_components
from satcorn.pipeline import run_all, run_holdout, verdict
from satcorn.validate import test1_permutation as permutation_t1   # renamed: pytest would collect "test1_..." as a test
from satcorn.backtest import run_backtest, summarize
from satcorn.data_ndvi import (reflectance_offset, to_reflectance, balanced_regional_mean, masked_scene_means, aggregate_days,
                               scene_clear_share, keep_scene)

FAST = Params(n_perm=300, n_perm_t1=20)


@pytest.fixture(scope="module")
def synth():
    return make_synthetic(n_seasons=12, edge=1.0, seed=1)


@pytest.fixture(scope="module")
def synth_res(synth):
    return run_all(*synth, FAST)


# ---------------------------------------------------------------- pre-registered settings and safety
def test_preregistered_params_are_unchanged():
    p = Params()
    assert (p.theta, p.hold_days, p.cost_bps, p.allow_short, p.min_train_seasons) == (3.0, 1, 10.0, True, 4)
    assert (p.n_perm, p.n_perm_t1, p.seed) == (5000, 300, 42)


def test_holdout_year_is_2026():
    assert HOLDOUT_YEAR == 2026


def test_bot_is_paper_only():
    src = (ROOT / "satcorn" / "bot.py").read_text()
    assert "paper=False" not in src.replace(" ", "")
    assert len(re.findall(r"paper\s*=\s*True", src)) >= 2


def test_env_is_gitignored():
    assert ".env" in (ROOT / ".gitignore").read_text().split()


# ---------------------------------------------------------------- lesson 1: reflectance offset (processing baseline >= 04.00)
def test_reflectance_offset_by_baseline():
    assert reflectance_offset("04.00", date(2023, 7, 1)) == -0.1
    assert reflectance_offset("05.10", date(2024, 7, 1)) == -0.1
    assert reflectance_offset("03.01", date(2023, 7, 1)) == 0.0        # the item's own baseline wins over the date
    assert reflectance_offset(None, date(2021, 7, 1)) == 0.0            # no baseline -> fall back to the date
    assert reflectance_offset(None, date(2022, 1, 25)) == -0.1
    assert reflectance_offset("garbage", date(2022, 1, 24)) == 0.0


def test_to_reflectance_scale_offset_and_clip():
    r = to_reflectance(np.array([0, 1000, 3000]), -0.1)
    assert np.allclose(r, [0.0, 0.0, 0.2])                              # DN 0 (no data) stays 0, never negative
    assert np.allclose(to_reflectance(np.array([2000]), 0.0), [0.2])


def test_offset_fix_matters_for_ndvi():
    # same surface (red 0.05, nir 0.40) delivered with the +1000 DN offset: without the fix NDVI reads ~0.2 too low
    red_dn, nir_dn = 0.05 / 1e-4 + 1000, 0.40 / 1e-4 + 1000
    ndvi = lambda r, n: (n - r) / (n + r)
    fixed = ndvi(to_reflectance(red_dn, -0.1), to_reflectance(nir_dn, -0.1))
    broken = ndvi(to_reflectance(red_dn, 0.0), to_reflectance(nir_dn, 0.0))
    assert abs(fixed - 0.778) < 0.01 and fixed - broken > 0.15


# ---------------------------------------------------------------- v3 clear-pixel rule
def test_clear_share_rejects_cloudy_scene_but_not_partial_coverage(monkeypatch):
    import satcorn.config as cfg
    monkeypatch.setattr(cfg, "NDVI_VERSION", "v3")
    cloudy = np.full((10, 10), 9); cloudy[0, :] = 4                       # 90% cloud, 10% "clear" (the cloud-leak case)
    share, n_clear, n_img = scene_clear_share(cloudy)
    assert (n_clear, n_img) == (10, 100) and not keep_scene(share)
    edge = np.zeros((10, 10), int); edge[:, :3] = 4                       # tile covers 30% of the box, all of it clear
    share, _, n_img = scene_clear_share(edge)
    assert n_img == 30 and share == 1.0 and keep_scene(share)
    mask = np.zeros((10, 10), bool); mask[0, :] = True                    # share is computed inside the cropland mask only
    assert scene_clear_share(cloudy, mask)[0] == 1.0
    assert keep_scene(0.5) and not keep_scene(0.49)
    assert cfg.MIN_CLEAR_SHARE == 0.5                                     # fixed in advance (README log 15)


def test_v2_keeps_every_scene(monkeypatch):
    import satcorn.config as cfg
    monkeypatch.setattr(cfg, "NDVI_VERSION", "v2")
    assert keep_scene(0.0)


def test_versioned_paths(monkeypatch):
    import satcorn.config as cfg
    assert cfg.ndvi_path("corn_freq", "v2").name == "ndvi_v2_weekly_corn_freq.csv"
    monkeypatch.setattr(cfg, "NDVI_VERSION", "v3")
    assert cfg.ndvi_path("corn_freq").name == "ndvi_v3_weekly_corn_freq.csv" and cfg.ndvi_cache_dir().name == "ndvi_cache_v3"


# ---------------------------------------------------------------- NDVI aggregation
def test_masked_scene_means_respects_mask_and_min_pixels():
    red, nir = np.full((1, 20, 20), 0.1), np.full((1, 20, 20), 0.5)
    nir[0, :10] = 0.3                                                   # top half less green
    scl = np.full((1, 20, 20), 4)                                       # 4 = vegetation (valid)
    mask = np.zeros((20, 20), bool); mask[10:] = True                   # keep bottom half only
    m, k = masked_scene_means(red, nir, scl, mask, min_px=50)
    assert k[0] == 200 and abs(m[0] - (0.4 / 0.6)) < 1e-6
    m, _ = masked_scene_means(red, nir, scl, mask, min_px=500)
    assert np.isnan(m[0])                                               # too few clear pixels -> ignored, not noisy


def test_aggregate_days_combines_tiles_and_takes_median():
    recs = [("d1", 0.8, 300), ("d1", 0.6, 100), ("d2", 0.5, 400), ("d3", 0.9, 10)]   # d3 below min_px
    med, n_days, _ = aggregate_days(recs, min_px=200)
    assert n_days == 2 and abs(med - np.median([0.75, 0.5])) < 1e-9


def test_balanced_mean_does_not_jump_when_an_area_is_missing():
    idx = pd.date_range("2020-06-07", periods=13, freq="7D").append(pd.date_range("2021-06-06", periods=13, freq="7D"))
    true = np.linspace(0.4, 0.8, 26)
    wide = pd.DataFrame({"a": true + 0.05, "b": true - 0.05}, index=idx)
    wide.iloc[5, 0] = np.nan                                            # area a cloud-covered one week
    out = balanced_regional_mean(wide)
    assert np.allclose(out.to_numpy(), true, atol=1e-6)                 # a plain mean would jump by 0.05 that week
    assert abs(wide.mean(axis=1).iloc[5] - true[5]) > 0.04


def test_balanced_mean_offsets_ignore_the_holdout_season():
    idx = pd.date_range("2024-06-02", periods=13, freq="7D").append(pd.date_range("2025-06-01", periods=13, freq="7D")) \
        .append(pd.date_range(f"{HOLDOUT_YEAR}-06-07", periods=13, freq="7D"))
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.normal(0.7, 0.05, (39, 3)), index=idx, columns=list("abc"))
    a = balanced_regional_mean(wide, fit_before_year=HOLDOUT_YEAR)
    w2 = wide.copy(); w2.iloc[26:, 1] += 0.3                            # change only the holdout season
    b = balanced_regional_mean(w2, fit_before_year=HOLDOUT_YEAR)
    assert np.allclose(a.iloc[:26], b.iloc[:26])                        # earlier seasons unaffected


# ---------------------------------------------------------------- lesson 4: corr_oos + permutation, ablation, verdict
def test_permutation_detects_real_link_and_rejects_noise(synth):
    ndvi, usda, _, _ = synth
    t = build_table(ndvi, usda)
    c = loso_components(t, 4); t["implied"], t["base"] = c["implied"], c["base"]
    assert permutation_t1(t, 30, 0)["p_value_one_sided"] < 0.05
    noise = ndvi.copy(); noise["ndvi"] = np.random.default_rng(5).normal(0.7, 0.05, len(noise))
    tn = build_table(noise, usda)
    c = loso_components(tn, 4); tn["implied"], tn["base"] = c["implied"], c["base"]
    assert permutation_t1(tn, 30, 0)["p_value_one_sided"] > 0.05


def test_return_null_adds_distribution_without_changing_results(synth_res):
    t, tr = synth_res["_table"], synth_res["_trades"]
    a, b = permutation_t1(t, 20, 42), permutation_t1(t, 20, 42, return_null=True)
    assert "_null_corr_oos" not in a and len(b["_null_corr_oos"]) <= 20
    assert {k: v for k, v in b.items() if not k.startswith("_")} == a
    s, s2 = summarize(tr, 300, 42), summarize(tr, 300, 42, return_null=True)
    assert {k: v for k, v in s2.items() if not k.startswith("_")} == s and len(s2["_null"]) == 300


def test_run_all_has_ablation_and_keeps_its_trades(synth_res):
    assert synth_res["test3_ablation_no_satellite"]["n_trades"] == len(synth_res["_trades_no_satellite"]) > 0
    assert "pearson_without_satellite" in synth_res["test1b_predictive"]


def test_verdict_stops_when_test1_fails():
    res = {"test1_condition": {"corr_oos": 0.1}, "test1_permutation": {"p_value_one_sided": 0.26},
           "test1b_predictive": {}, "test3_backtest": {}}
    assert verdict(res).startswith("STOP")


def test_backtest_skips_non_trading_days_and_charges_costs():
    px = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=pd.to_datetime(["2020-06-08", "2020-06-09", "2020-06-10"]))
    sig = pd.DataFrame({"year": [2020, 2020], "week": [24, 25], "entry_date": pd.to_datetime(["2020-06-08", "2020-06-15"]),
                        "gap": [-5.0, -5.0], "side": [1, 1]})
    tr = run_backtest(sig, px, 1, 10.0)
    assert len(tr) == 1 and abs(tr["net_return"].iloc[0] - (0.01 - 0.001)) < 1e-12


def test_holdout_model_never_sees_holdout_ratings():
    ndvi, usda, _, prices = make_synthetic(n_seasons=12, start_year=HOLDOUT_YEAR - 11, edge=1.0, seed=4)
    a = run_holdout(ndvi, usda, prices, HOLDOUT_YEAR, FAST)
    poisoned = usda.copy()
    poisoned.loc[pd.to_datetime(poisoned["week_ending"]).dt.year == HOLDOUT_YEAR, "ge"] = 0.0
    b = run_holdout(ndvi, poisoned, prices, HOLDOUT_YEAR, FAST)
    assert np.allclose(a["_table"]["implied"], b["_table"]["implied"], equal_nan=True)


# ---------------------------------------------------------------- video chapters
def test_video_before_holdout_drops_2026():
    import video_story as v
    df = pd.DataFrame({"week_ending": pd.to_datetime(["2025-08-31", f"{HOLDOUT_YEAR}-06-07"]), "ge": [60, 70]})
    assert list(v.before_holdout(df, "week_ending")["ge"]) == [60]
    px = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.to_datetime(["2025-12-31", f"{HOLDOUT_YEAR}-01-02"]))
    assert list(v.before_holdout(px)["close"]) == [1.0]


def test_video_refuses_holdout_year(monkeypatch):
    import video_story as v
    monkeypatch.setattr(sys, "argv", ["video_story.py", "run", "7", "--year", str(HOLDOUT_YEAR)])
    with pytest.raises(SystemExit, match="holdout"):
        v.main()


def test_video_result_chapters_run_in_demo(tmp_path):
    import video_story as v
    v._RESULTS.clear()
    ctx = v.Ctx(demo=True, out=tmp_path)
    for n in (0, 7, 8, 9, 10, 11, 12):
        v.run_chapter(n, ctx)
    made = {f.name for f in tmp_path.glob("*.png")}
    assert {"00a_rules.png", "07a_satellite_vs_usda.png", "07b_luck_test.png", "08a_with_vs_without.png", "09a_money_curve.png",
            "09c_backtest_table.png", "10a_verdict.png", "10c_final_exam.png", "02c_report_day_moves.png", "03e_offset_bug.png",
            "07d_two_years_2019.png", "07e_two_years_2023.png", "07f_old_score_bias.png", "07g_leave_one_out.png",
            "03f_ndvi_math.png", "07i_what_is_r.png", "08c_one_week_math.png", "09d_two_ingredients.png", "09e_2025_streak.png",
            "11a_three_tests.png"} <= made
    assert "DEMO" in (tmp_path / "VIDEO_LOG.md").read_text()
    v._RESULTS.clear()
