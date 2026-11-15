"""Turn NDVI + USDA ratings into a 'satellite-implied rating' and a trading gap, without look-ahead."""
from __future__ import annotations
import numpy as np
import pandas as pd


def build_table(ndvi: pd.DataFrame, usda: pd.DataFrame) -> pd.DataFrame:
    """Left-join on NDVI weeks so the newest (not yet rated) week is kept.

    ndvi: [week_ending (Sunday), ndvi]  - imagery up to week_ending - latency
    usda: [week_ending (Sunday), ge]    - Good+Excellent %, published the following Monday ~4pm ET
    Adds: year, week (ISO), ge_prev (rating published for the previous week).
    """
    n = ndvi.copy()
    n["week_ending"] = pd.to_datetime(n["week_ending"])
    u = usda.copy()
    u["week_ending"] = pd.to_datetime(u["week_ending"])
    t = n.merge(u, on="week_ending", how="left").sort_values("week_ending").reset_index(drop=True)
    iso = t["week_ending"].dt.isocalendar()
    t["year"] = iso["year"].astype(int)
    t["week"] = iso["week"].astype(int)
    prev = u.rename(columns={"ge": "ge_prev"}).copy()
    prev["week_ending"] = prev["week_ending"] + pd.Timedelta(days=7)
    t = t.merge(prev, on="week_ending", how="left")
    return t


class ImpliedRatingModel:
    """ge ~ weekly_mean(ge) + slope * NDVI_anomaly_z. Fit on training seasons only."""

    def fit(self, df: pd.DataFrame) -> "ImpliedRatingModel":
        d = df.dropna(subset=["ndvi", "ge"])
        self.ndvi_base = d.groupby("week")["ndvi"].mean()
        self.ge_base = d.groupby("week")["ge"].mean()
        a = d["ndvi"] - d["week"].map(self.ndvi_base)
        self.sd = float(a.std(ddof=1))
        z = a / self.sd
        y = d["ge"] - d["week"].map(self.ge_base)
        self.slope = float((z * y).sum() / (z * z).sum())
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        z = (df["ndvi"] - df["week"].map(self.ndvi_base)) / self.sd
        return df["week"].map(self.ge_base) + self.slope * z


def loso_components(table: pd.DataFrame, min_train_seasons: int = 4) -> pd.DataFrame:
    """Leave-one-season-out, out-of-sample: columns `implied` (baseline + satellite part) and `base` (seasonal baseline only,
    i.e. what we would expect with NO satellite). Both computed from the OTHER seasons only."""
    out = pd.DataFrame(np.nan, index=table.index, columns=["implied", "base"], dtype=float)
    for yr in sorted(table["year"].unique()):
        train = table[table["year"] != yr]
        if train.dropna(subset=["ndvi", "ge"])["year"].nunique() < min_train_seasons:
            continue
        model = ImpliedRatingModel().fit(train)
        te = table[table["year"] == yr]
        out.loc[te.index, "implied"] = model.predict(te).astype(float)
        out.loc[te.index, "base"] = te["week"].map(model.ge_base).astype(float)
    return out


def loso_implied(table: pd.DataFrame, min_train_seasons: int = 4) -> pd.Series:
    """Leave-one-season-out out-of-sample implied rating for every row."""
    return loso_components(table, min_train_seasons)["implied"]


def make_signals(table: pd.DataFrame, theta: float, allow_short: bool = True) -> pd.DataFrame:
    """Gap = implied rating (known Monday morning) - last published rating.
    gap <= -theta : satellites see more stress than ratings show -> rating likely to fall -> LONG corn
    gap >= +theta : healthier than ratings show -> SHORT corn
    Entry = Monday close (before the ~4pm ET release)."""
    d = table.dropna(subset=["implied", "ge_prev"]).copy()
    d["gap"] = d["implied"] - d["ge_prev"]
    d["side"] = np.where(d["gap"] <= -theta, 1, np.where(d["gap"] >= theta, -1, 0))
    if not allow_short:
        d.loc[d["side"] < 0, "side"] = 0
    d["entry_date"] = d["week_ending"] + pd.Timedelta(days=1)
    return d[d["side"] != 0][["year", "week", "week_ending", "entry_date", "gap", "side"]].reset_index(drop=True)