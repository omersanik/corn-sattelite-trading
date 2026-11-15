"""Tests 1 and 2: compare the satellite signal with ACTUAL USDA data (before touching prices)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def test1_condition(table: pd.DataFrame) -> dict:
    """Does the out-of-sample satellite-implied rating track the published rating?

    corr_oos = corr(implied - base, actual - base): the satellite's contribution against what the rating did beyond the
               leave-one-season-out seasonal norm. Both sides share one baseline, which shrinks the leave-one-out bias a lot,
               but does not remove it entirely (simulated no-signal mean about -0.1 with 8 seasons). So judge it with the
               permutation p-value from test1_permutation, never on its own.
    corr_deseasonalised = the original metric. It is biased towards -1/(n_seasons-1) by the leave-one-out design, which
               made the first real run show a misleading -0.37. Kept only for transparency."""
    d = table.dropna(subset=["implied", "ge"]).copy()
    if len(d) < 10:
        return {"n": len(d), "note": "not enough data"}
    ge_anom = d["ge"] - d.groupby("week")["ge"].transform("mean")
    im_anom = d["implied"] - d.groupby("week")["implied"].transform("mean")
    if "base" in d:
        base = d["base"]
    else:   # older callers: rebuild the leave-one-season-out weekly mean
        base = pd.Series([d[(d["year"] != r["year"]) & (d["week"] == r["week"])]["ge"].mean() for _, r in d.iterrows()], index=d.index)
    rmse = float(np.sqrt(np.mean((d["implied"] - d["ge"]) ** 2)))
    rmse_base = float(np.sqrt(np.nanmean((base - d["ge"]) ** 2)))
    return {"n": int(len(d)), "corr_oos": _corr(d["implied"] - base, d["ge"] - base),
            "corr_level": _corr(d["implied"], d["ge"]), "corr_deseasonalised_BIASED": _corr(im_anom, ge_anom),
            "rmse_satellite": rmse, "rmse_no_satellite": rmse_base, "skill_vs_baseline": float(1 - rmse ** 2 / rmse_base ** 2)}


def test1_permutation(table: pd.DataFrame, n_perm: int = 300, seed: int = 0, min_train_seasons: int = 4,
                      return_null: bool = False) -> dict:
    """What would Test 1 show if there were NO relationship? Give each season the NDVI trajectory of a randomly chosen season
    (a shuffle of whole seasons), redo the entire leave-one-season-out analysis, repeat. The null distribution contains every
    artifact of the method, so the p-value is honest.
    return_null=True also returns the shuffled correlations under "_null_corr_oos" (for the video's histogram)."""
    from .features import loso_components

    def stat(t):
        c = loso_components(t, min_train_seasons)
        d = t.assign(implied=c["implied"], base=c["base"]).dropna(subset=["implied", "base", "ge"])
        if len(d) < 10:
            return float("nan"), float("nan")
        ge_anom = d["ge"] - d.groupby("week")["ge"].transform("mean")
        im_anom = d["implied"] - d.groupby("week")["implied"].transform("mean")
        return _corr(d["implied"] - d["base"], d["ge"] - d["base"]), _corr(im_anom, ge_anom)

    obs_oos, obs_old = stat(table)
    rng = np.random.default_rng(seed)
    years = sorted(table["year"].unique())
    by_year = {y: table[table["year"] == y].set_index("week")["ndvi"] for y in years}
    null_oos, null_old = [], []
    for _ in range(n_perm):
        mapping = dict(zip(years, rng.permutation(years)))
        t = table.copy()
        t["ndvi"] = [by_year[int(mapping[y])].get(w, np.nan) for y, w in zip(t["year"], t["week"])]
        o, ol = stat(t)
        null_oos.append(o); null_old.append(ol)
    no, nl = np.array(null_oos), np.array(null_old)
    valid = ~np.isnan(no)
    out = {"obs_corr_oos": obs_oos, "null_mean_corr_oos": float(np.nanmean(no)),
           "p_value_one_sided": float((np.sum(no[valid] >= obs_oos) + 1) / (valid.sum() + 1)),
           "obs_old_metric": obs_old, "null_mean_old_metric": float(np.nanmean(nl)), "n_perm": int(n_perm)}
    if return_null:
        out["_null_corr_oos"] = no[valid]
        out["_null_old_metric"] = nl[~np.isnan(nl)]
    return out


def test1b_predictive(table: pd.DataFrame, theta: float = 3.0) -> dict:
    """The key test: does (implied - last published) predict the NEXT published rating change?"""
    d = table.dropna(subset=["implied", "ge", "ge_prev"]).copy()
    pred = d["implied"] - d["ge_prev"]
    act = d["ge"] - d["ge_prev"]
    if len(d) < 10:
        return {"n": len(d), "note": "not enough data"}
    pear = stats.pearsonr(pred, act)
    spear = stats.spearmanr(pred, act)
    big = pred.abs() >= theta
    hit = float((np.sign(pred[big]) == np.sign(act[big])).mean()) if big.sum() else float("nan")
    out = {"n": int(len(d)), "pearson": float(pear[0]), "pearson_p": float(pear[1]),
           "spearman": float(spear[0]), "n_big_gaps": int(big.sum()), "direction_hit_rate_big_gaps": hit}
    if "base" in d:   # the same prediction WITHOUT the satellite = pure mean-reversion of the USDA rating towards its norm
        out["pearson_without_satellite"] = _corr(d["base"] - d["ge_prev"], act)
    return out


def season_features(table: pd.DataFrame, weeks=(26, 32)) -> pd.DataFrame:
    """Mean NDVI anomaly over the key weeks, one row per season (anomaly vs the other seasons)."""
    d = table[(table["week"] >= weeks[0]) & (table["week"] <= weeks[1])].dropna(subset=["ndvi"])
    rows = []
    for yr, g in d.groupby("year"):
        others = d[d["year"] != yr].groupby("week")["ndvi"].mean()
        anom = (g["ndvi"] - g["week"].map(others)).mean()
        rows.append((yr, float(anom)))
    return pd.DataFrame(rows, columns=["year", "ndvi_anom"])


def test2_yield(table: pd.DataFrame, yields: pd.DataFrame, min_train: int = 5) -> dict:
    """Leave-one-season-out yield model: trend + NDVI anomaly vs trend only."""
    f = season_features(table).merge(yields, on="year").sort_values("year").reset_index(drop=True)
    if len(f) < min_train + 1:
        return {"n": len(f), "note": "not enough seasons"}
    err_trend, err_sat = [], []
    for i in range(len(f)):
        tr = f.drop(index=i)
        te = f.loc[i]
        X1 = np.column_stack([np.ones(len(tr)), tr["year"]])
        b1 = np.linalg.lstsq(X1, tr["yield"], rcond=None)[0]
        p1 = b1[0] + b1[1] * te["year"]
        X2 = np.column_stack([np.ones(len(tr)), tr["year"], tr["ndvi_anom"]])
        b2 = np.linalg.lstsq(X2, tr["yield"], rcond=None)[0]
        p2 = b2[0] + b2[1] * te["year"] + b2[2] * te["ndvi_anom"]
        err_trend.append(te["yield"] - p1)
        err_sat.append(te["yield"] - p2)
    r_t = float(np.sqrt(np.mean(np.square(err_trend))))
    r_s = float(np.sqrt(np.mean(np.square(err_sat))))
    return {"n_seasons": int(len(f)), "rmse_trend_only": r_t, "rmse_trend_plus_ndvi": r_s,
            "improvement_pct": float(100 * (1 - r_s / r_t))}