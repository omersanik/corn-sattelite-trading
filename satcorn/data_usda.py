"""USDA NASS Quick Stats: weekly corn condition (Good + Excellent %) and annual national yield.

Free API key: https://quickstats.nass.usda.gov/api  -> set env NASS_API_KEY.
!! NOT TESTED against the live API (no network in the build sandbox). Parameter names follow the
!! Quick Stats documentation as I understand it; verify on one small request first.
Release timing: the Crop Progress report is published Monday afternoon (~4pm ET, i.e. after the regular
grain session). Holidays shift it - the bot treats the NEXT trading day as the entry day only if it exists.
"""
from __future__ import annotations
import os
import pandas as pd
import requests

from .config import DATA_DIR

URL = "https://quickstats.nass.usda.gov/api/api_GET/"


def _get(params: dict) -> pd.DataFrame:
    key = os.environ.get("NASS_API_KEY")
    if not key:
        raise RuntimeError("Set NASS_API_KEY (free key from quickstats.nass.usda.gov/api).")
    r = requests.get(URL, params={"key": key, "format": "JSON", **params}, timeout=90)
    r.raise_for_status()
    return pd.DataFrame(r.json()["data"])


def fetch_condition(start_year: int = 2010, cache: bool = True) -> pd.DataFrame:
    df = _get({"source_desc": "SURVEY", "sector_desc": "CROPS", "commodity_desc": "CORN",
               "statisticcat_desc": "CONDITION", "agg_level_desc": "NATIONAL", "freq_desc": "WEEKLY",
               "year__GE": str(start_year)})
    df = df[df["unit_desc"].isin(["PCT GOOD", "PCT EXCELLENT"])].copy()
    df["value"] = pd.to_numeric(df["Value"].astype(str).str.replace(",", ""), errors="coerce")
    wide = df.pivot_table(index="week_ending", columns="unit_desc", values="value", aggfunc="first")
    wide["ge"] = wide["PCT GOOD"] + wide["PCT EXCELLENT"]
    out = wide.reset_index()[["week_ending", "ge"]]
    out["week_ending"] = pd.to_datetime(out["week_ending"])
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        out.to_csv(DATA_DIR / "usda_condition.csv", index=False)
    return out


def fetch_yield(start_year: int = 2010, cache: bool = True) -> pd.DataFrame:
    df = _get({"source_desc": "SURVEY", "sector_desc": "CROPS", "commodity_desc": "CORN",
               "statisticcat_desc": "YIELD", "unit_desc": "BU / ACRE", "agg_level_desc": "NATIONAL",
               "freq_desc": "ANNUAL", "reference_period_desc": "YEAR", "year__GE": str(start_year)})
    df = df[df["short_desc"].str.contains("CORN, GRAIN - YIELD", na=False)].copy()
    out = pd.DataFrame({"year": df["year"].astype(int),
                        "yield": pd.to_numeric(df["Value"].astype(str).str.replace(",", ""), errors="coerce")})
    out = out.dropna().drop_duplicates("year").sort_values("year")
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        out.to_csv(DATA_DIR / "usda_yield.csv", index=False)
    return out


def fetch_condition_states(states=("IOWA", "ILLINOIS", "NEBRASKA"), start_year: int = 2016, cache: bool = True) -> pd.DataFrame:
    """EXPLORATORY (README log 19): weekly Good+Excellent % per state -> [week_ending, state, ge].
    Writes data/usda_condition_state.csv; never touches the national file used by the pre-registered test."""
    parts = []
    for st in states:
        df = _get({"source_desc": "SURVEY", "sector_desc": "CROPS", "commodity_desc": "CORN",
                   "statisticcat_desc": "CONDITION", "agg_level_desc": "STATE", "state_name": st, "freq_desc": "WEEKLY",
                   "year__GE": str(start_year)})
        df = df[df["unit_desc"].isin(["PCT GOOD", "PCT EXCELLENT"])].copy()
        df["value"] = pd.to_numeric(df["Value"].astype(str).str.replace(",", ""), errors="coerce")
        wide = df.pivot_table(index="week_ending", columns="unit_desc", values="value", aggfunc="first")
        wide["ge"] = wide["PCT GOOD"] + wide["PCT EXCELLENT"]
        o = wide.reset_index()[["week_ending", "ge"]]
        o["state"] = st
        parts.append(o)
    out = pd.concat(parts, ignore_index=True)
    out["week_ending"] = pd.to_datetime(out["week_ending"])
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        out.to_csv(DATA_DIR / "usda_condition_state.csv", index=False)
    return out
