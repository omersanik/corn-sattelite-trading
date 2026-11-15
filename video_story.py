"""VIDEO STORY: the viewer-facing 'how we got the data and what it looks like' chapters.

Kept separate from the research pipeline on purpose. Each chapter is a small function that
  1) prints the narration/code you can screen-record, and
  2) saves 1920x1080 'cards' (tables, charts, pictures) into outputs/video/ for your editor.

  python video_story.py list                         # chapters and what they produce
  python video_story.py run 1                        # one chapter
  python video_story.py run all                      # everything
  python video_story.py run 3 --live                 # re-download instead of using cached data (shows the real request)
  python video_story.py run all --demo               # synthetic, watermarked - safe to test the style, never publish
  python video_story.py log "re-recorded ch.3 with 2026 data"   # note in the evolution log
  python video_story.py status                       # what exists, and when it was last made

Options: --year 2025  --area iowa_central  --week 30  --pace 0.8 (seconds between printed lines, for recording)

HOW TO ADD A CHAPTER AS THE VIDEO GROWS: copy the template at the bottom, give it the next number, done.
Every run is appended to outputs/video/VIDEO_LOG.md so you can see how the video evolved.

NEVER show your real API keys on screen: the request lines below always print YOUR_KEY.
2026 (HOLDOUT_YEAR) is the untouched final exam: with real data every loader below drops it, and --year 2026 is refused.
Chapters 7-10 show the pre-registered test results; every number is computed by satcorn.pipeline.run_all with Params().
Not tested live (no network in the build sandbox): the live USDA/price/satellite steps. Demo mode is tested.
"""
from __future__ import annotations
import argparse
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from satcorn.config import (AOIS, DATA_DIR, OUT_DIR, PRICE_SYMBOL, NDVI_LATENCY_DAYS, DEFAULT_MASK, MASKS, HOLDOUT_YEAR,
                            Params, ndvi_path, ndvi_by_area_path)
from satcorn import visuals as V
from satcorn.features import build_table

VID = OUT_DIR / "video"
BG, FG, MUTED, GREEN, GOLD, BLUE = V.BG, V.FG, V.MUTED, "#58d36b", "#f2c14e", "#6cb4ff"
CHAPTERS: dict = {}


def chapter(num: int, title: str):
    def deco(fn):
        CHAPTERS[num] = (title, fn)
        return fn
    return deco


@dataclass
class Ctx:
    year: int = 2025
    area: str = "iowa_central"
    week: int = 30
    demo: bool = False
    live: bool = False
    pace: float = 0.0
    mask: str = ""          # cropland mask for the NDVI data ('' = best available)
    out: Path = VID
    files: list = field(default_factory=list)
    footer: str = ""        # small print on every card (chapters 7-10: data span + the fixed settings)


# ------------------------------------------------------------------ helpers (shared look)
def say(ctx: Ctx, text: str = "") -> None:
    print(text, flush=True)
    if ctx.pace:
        time.sleep(ctx.pace)


def code(ctx: Ctx, *lines: str) -> None:
    for ln in lines:
        say(ctx, f"  $ {ln}")


def _finish(fig, name: str, ctx: Ctx) -> Path:
    ctx.out.mkdir(parents=True, exist_ok=True)
    if ctx.footer:
        fig.text(0.96, 0.025, ctx.footer, fontsize=15, color=MUTED, ha="right", va="center")
    if ctx.demo:
        fig.text(0.5, 0.5, "DEMO - SYNTHETIC DATA", fontsize=70, color="#ff4d4d", alpha=0.3,
                 ha="center", va="center", rotation=20, weight="bold")
    p = ctx.out / name
    fig.savefig(p, facecolor=BG)
    plt.close(fig)
    ctx.files.append(name)
    say(ctx, f"  -> saved {name}")
    return p


def table_card(df: pd.DataFrame, title: str, subtitle: str, name: str, ctx: Ctx, fontsize: int | None = None) -> Path:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.text(0.05, 0.93, title, fontsize=36, color=FG, weight="bold", va="center")
    fig.text(0.05, 0.885, subtitle, fontsize=20, color=MUTED, va="center")
    ax = fig.add_axes([0.05, 0.08, 0.90, 0.76])
    ax.axis("off")
    cells = df.astype(str).values
    maxchars = max([len(str(c)) for c in df.columns] + [len(x) for x in cells.ravel()])
    col_in = 0.90 * 19.2 / len(df.columns)                       # inches per column
    fs = fontsize or int(np.clip(col_in * 72 / (0.62 * maxchars), 16, 40))
    height = min(0.95, (len(df) + 1) * 0.105)
    tbl = ax.table(cellText=cells, colLabels=list(df.columns), cellLoc="center", bbox=[0, 1 - height, 1, height])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fs)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#222831")
        if r == 0:
            cell.set_facecolor("#1f2630"); cell.get_text().set_color(GREEN); cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#131820" if r % 2 else BG); cell.get_text().set_color(FG)
    return _finish(fig, name, ctx)


def text_card(title: str, lines: list, name: str, ctx: Ctx, sub: str = "") -> Path:
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.text(0.06, 0.88, title, fontsize=38, color=FG, weight="bold", va="center")
    if sub:
        fig.text(0.06, 0.82, sub, fontsize=20, color=MUTED, va="center")
    y = 0.68
    for ln, colr, size in lines:
        fig.text(0.06, y, ln, fontsize=size, color=colr, va="center")
        y -= 0.10 if size < 40 else 0.15
    return _finish(fig, name, ctx)


def chart(title: str, subtitle: str):
    fig, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.83, bottom=0.10)
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=16)
    ax.grid(color="#222831", lw=1)
    for s in ax.spines.values():
        s.set_color("#222831")
    fig.text(0.08, 0.93, title, fontsize=32, color=FG, weight="bold", va="center")
    fig.text(0.08, 0.885, subtitle, fontsize=18, color=MUTED, va="center")
    return fig, ax


def season_overlay(ax, df: pd.DataFrame, col: str, year: int, color: str, label: str):
    d = df.copy()
    iso = pd.to_datetime(d["week_ending"]).dt.isocalendar()
    d["year"], d["week"] = iso["year"].astype(int), iso["week"].astype(int)
    cur, hist = d[d["year"] == year].dropna(subset=[col]), d[d["year"] != year]
    g = hist.groupby("week")[col].agg(["mean", "min", "max"]).dropna()
    ax.fill_between(g.index, g["min"], g["max"], color="#3a3f47", alpha=0.7, label="range of other years")
    ax.plot(g.index, g["mean"], color="#9aa4b2", lw=2.5, ls="--", label="average of other years")
    ax.plot(cur["week"], cur[col], color=color, lw=5, marker="o", ms=9, label=f"{year}")
    ax.set_xlabel("ISO week of the year (23 = early June, 35 = end of August)", color=MUTED, fontsize=16)
    ax.set_ylabel(label, color=FG, fontsize=18)
    ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=16)


# ------------------------------------------------------------------ data access (demo / cached / live)
def before_holdout(df: pd.DataFrame, col: str | None = None) -> pd.DataFrame:
    """Drop the untouched holdout season (HOLDOUT_YEAR and later). col=None filters on the index."""
    when = pd.DatetimeIndex(pd.to_datetime(df.index if col is None else df[col]))
    return df[np.asarray(when.year < HOLDOUT_YEAR)]


def _synthetic(ctx: Ctx):
    from satcorn.synthetic import make_synthetic
    return make_synthetic(n_seasons=12, start_year=2015, edge=1.0, seed=7)


USDA_PARAMS = {"source_desc": "SURVEY", "sector_desc": "CROPS", "commodity_desc": "CORN", "statisticcat_desc": "CONDITION",
               "agg_level_desc": "NATIONAL", "freq_desc": "WEEKLY", "year__GE": "2016"}   # keep in sync with satcorn/data_usda.py


def load_usda(ctx: Ctx):
    """-> (clean [week_ending, ge], raw preview DataFrame or None)"""
    if ctx.demo:
        _, usda, _, _ = _synthetic(ctx)
        d = usda[pd.to_datetime(usda["week_ending"]).dt.year == ctx.year].head(3)
        raw = pd.concat([pd.DataFrame({"week_ending": d["week_ending"].dt.strftime("%Y-%m-%d"), "unit_desc": "PCT GOOD", "Value": (d["ge"] * .78).round().astype(int).astype(str)}),
                         pd.DataFrame({"week_ending": d["week_ending"].dt.strftime("%Y-%m-%d"), "unit_desc": "PCT EXCELLENT", "Value": (d["ge"] * .22).round().astype(int).astype(str)})]).sort_values("week_ending")
        return usda, raw
    f = DATA_DIR / "usda_condition.csv"
    if ctx.live or not f.exists():
        from satcorn.data_usda import _get, fetch_condition
        raw_all = _get(USDA_PARAMS)
        raw = raw_all[raw_all["year"].astype(str) == str(ctx.year)][["week_ending", "unit_desc", "Value"]]
        raw = raw[raw["unit_desc"].isin(["PCT GOOD", "PCT EXCELLENT"])].sort_values(["week_ending", "unit_desc"]).head(6)
        return before_holdout(fetch_condition(2016), "week_ending"), raw
    return before_holdout(pd.read_csv(f, parse_dates=["week_ending"]), "week_ending"), None


def load_prices(ctx: Ctx):
    if ctx.demo:
        return _synthetic(ctx)[3]
    f = DATA_DIR / f"prices_{PRICE_SYMBOL.replace('=', '_')}.csv"
    if ctx.live or not f.exists():
        from satcorn.data_prices import fetch_prices
        return before_holdout(fetch_prices(start="2016-01-01"))
    return before_holdout(pd.read_csv(f, index_col=0, parse_dates=True))


def pick_mask(ctx: Ctx) -> str:
    """Explicit --mask wins; otherwise the default mask if downloaded, else the unmasked data."""
    if ctx.mask:
        return ctx.mask
    return DEFAULT_MASK if ndvi_path(DEFAULT_MASK).exists() else "none"


def load_ndvi(ctx: Ctx, mask: str | None = None):
    """-> (weekly mean series [week_ending, ndvi], per-area wide frame or None)"""
    mask = mask or pick_mask(ctx)
    if ctx.demo:
        ndvi = _synthetic(ctx)[0].copy()
        if mask != "none":
            ndvi["ndvi"] = ndvi["ndvi"] + 0.06            # fake: crop-only pixels are greener than the all-land average
        wide = pd.DataFrame({a: ndvi.set_index("week_ending")["ndvi"] + off for a, off in zip(AOIS, (0.02, -0.02, 0.0))})
        return ndvi, wide
    f = ndvi_path(mask)
    if not f.exists():
        raise SystemExit(f"No NDVI data for mask '{mask}'. Run `python run_real.py fetch --mask {mask}` first (slow download).")
    g = ndvi_by_area_path(mask)
    wide = before_holdout(pd.read_csv(g, index_col=0, parse_dates=True)) if g.exists() else None
    return before_holdout(pd.read_csv(f, parse_dates=["week_ending"]), "week_ending"), wide


# ------------------------------------------------------------------ chapters
@chapter(1, "The official answer: USDA's weekly crop rating")
def ch_usda(ctx: Ctx):
    say(ctx, "Every Monday the USDA publishes what % of US corn is rated 'good' or 'excellent'.")
    say(ctx, "It's free. We ask the USDA Quick Stats API for it:")
    code(ctx, "GET https://quickstats.nass.usda.gov/api/api_GET/?key=YOUR_KEY&commodity_desc=CORN&statisticcat_desc=CONDITION&freq_desc=WEEKLY&agg_level_desc=NATIONAL")
    usda, raw = load_usda(ctx)
    if raw is not None and len(raw):
        say(ctx, "What comes back: one row per rating category per week:")
        table_card(raw.rename(columns={"unit_desc": "category", "Value": "% of corn"}).reset_index(drop=True),
                   "Step 1a - The raw answer", "USDA Quick Stats API, as received (a few rows)", "01a_usda_raw.png", ctx)
    say(ctx, "We add 'good' + 'excellent' into one number per week:")
    y = usda[pd.to_datetime(usda["week_ending"]).dt.year == ctx.year].sort_values("week_ending").head(8).copy()
    y["week_ending"] = pd.to_datetime(y["week_ending"]).dt.strftime("%b %d, %Y")
    y["ge"] = y["ge"].round(0).astype(int).astype(str) + "%"
    table_card(y.rename(columns={"week_ending": "week ending (Sunday)", "ge": "good + excellent"}).reset_index(drop=True),
               f"Step 1b - One number per week ({ctx.year})", "Published the following Monday at about 4pm ET", "01b_usda_clean.png", ctx)
    fig, ax = chart(f"{ctx.year}: how the USDA rated the corn crop", "Good + excellent %, against every other year in our data")
    season_overlay(ax, usda, "ge", ctx.year, GOLD, "% of corn rated good/excellent")
    _finish(fig, "01c_usda_chart.png", ctx)


@chapter(2, "The market's reaction: the corn price")
def ch_prices(ctx: Ctx):
    say(ctx, "Prices move when the USDA numbers come out. We use the daily close of a corn fund:")
    code(ctx, f"yfinance.download('{PRICE_SYMBOL}', start='2016-01-01')")
    px = load_prices(ctx)
    s = px[(px.index >= f"{ctx.year}-06-01") & (px.index <= f"{ctx.year}-09-01")]
    t = s.head(8).copy()
    t.index = t.index.strftime("%a %b %d")
    t["close"] = t["close"].map(lambda v: f"${v:,.2f}")
    table_card(t.reset_index().rename(columns={"index": "day", "Date": "day"}), "Step 2 - Daily corn price",
               f"Closing price of the {PRICE_SYMBOL} fund, {ctx.year} (first trading days of June)", "02a_prices_table.png", ctx)
    fig, ax = chart(f"{ctx.year}: corn price through the growing season", "Dotted lines = Mondays, when the USDA report is released (about 4pm ET, after the close)")
    ax.plot(s.index, s["close"], color=BLUE, lw=4)
    first = True
    for d in s.index[s.index.dayofweek == 0]:
        ax.axvline(d, color="#6e7681", ls=":", lw=1.5, label="USDA report day" if first else None)
        first = False
    ax.set_ylabel("Corn fund close ($)", color=FG, fontsize=18)
    ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=16)
    _finish(fig, "02b_prices_chart.png", ctx)


def search_scenes(bbox, year: int, week: int) -> pd.DataFrame:
    """The live STAC search a viewer should see: what scenes exist for that week?"""
    import planetary_computer, pystac_client
    end = date.fromisocalendar(year, week, 7) - timedelta(days=NDVI_LATENCY_DAYS)
    start = end - timedelta(days=6)
    cat = pystac_client.Client.open(V.STAC_URL, modifier=planetary_computer.sign_inplace)
    items = cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}").item_collection()
    rows = [{"date": it.datetime.date().isoformat(), "satellite": it.properties.get("platform", "Sentinel-2"),
             "cloud cover": f"{it.properties.get('eo:cloud_cover', float('nan')):.0f}%",
             "tile": it.properties.get("s2:mgrs_tile", it.id[:22])} for it in items]
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


@chapter(3, "The satellite: finding and reading the pictures")
def ch_satellite(ctx: Ctx):
    bbox = AOIS[ctx.area]
    say(ctx, f"We pick a farming area ({ctx.area.replace('_', ' ')}) and ask for every free Sentinel-2 picture of it that week:")
    code(ctx, "pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1')",
         f"search(collections=['sentinel-2-l2a'], bbox={tuple(bbox)}, datetime='<that week>')")
    if ctx.demo:
        d0 = date.fromisocalendar(ctx.year, ctx.week, 7) - timedelta(days=8)
        scenes = pd.DataFrame({"date": [(d0 + timedelta(days=k)).isoformat() for k in (0, 2, 5)], "satellite": ["Sentinel-2A", "Sentinel-2B", "Sentinel-2A"],
                               "cloud cover": ["71%", "8%", "35%"], "tile": ["15TUG"] * 3})
    else:
        scenes = search_scenes(bbox, ctx.year, ctx.week)
    if len(scenes):
        table_card(scenes.head(8), "Step 3a - Which pictures exist?", f"Scenes found for one week over {ctx.area.replace('_', ' ')}. We keep the least cloudy day.", "03a_scenes.png", ctx)
    say(ctx, "Each picture has several colour bands. Plants absorb red light and reflect near-infrared (NIR):")
    text_card("Step 3b - From light to one number",
              [("NDVI  =  (NIR - Red) / (NIR + Red)", GREEN, 60), ("", FG, 20),
               ("Healthy, growing crops reflect lots of NIR and absorb red  ->  NDVI close to 0.8", FG, 30),
               ("Bare soil reflects both about equally  ->  NDVI close to 0.1-0.2", FG, 30),
               ("Clouds are removed using the picture's own cloud/shadow map", MUTED, 26)],
              "03b_ndvi_formula.png", ctx, "The same pixel-by-pixel maths for every picture")
    fr = V.demo_frame(ctx.year, ctx.week, seed=7) if ctx.demo else V.fetch_week_frame(ctx.area, bbox, ctx.year, ctx.week)
    if fr is None:
        say(ctx, "  no usable (cloud-light) scene for that week - try another --week")
        return
    V.render_frame(fr, ctx.area, ctx.out / "03c_picture_and_ndvi.png", demo=ctx.demo)
    ctx.files.append("03c_picture_and_ndvi.png")
    say(ctx, "  -> saved 03c_picture_and_ndvi.png")
    v = np.isfinite(fr["ndvi"])
    nd = np.where(v, fr["ndvi"], np.nan)
    describe = lambda x: "healthy crops" if x >= 0.6 else ("some vegetation" if x >= 0.3 else "bare or sparse")
    rows = []
    for label, pct in (("greenest 5%", 95), ("least green 5%", 5)):
        target = np.nanpercentile(nd, pct)
        i = np.unravel_index(np.nanargmin(np.abs(nd - target)), nd.shape)
        rows.append({"pixel": label, "red (raw value)": f"{float(fr['rgb'][i][0]):.3g}", "NDVI": f"{float(fr['ndvi'][i]):.2f}", "what it means": describe(float(fr["ndvi"][i]))})
    table_card(pd.DataFrame(rows), "Step 3c - Two pixels from this picture", "Same picture, two spots: the satellite turns light into a greenness score", "03d_two_pixels.png", ctx)
    say(ctx, f"  {fr['valid_frac']:.0%} of this picture was clear enough to use")


@chapter(4, "From pictures to one number per week")
def ch_series(ctx: Ctx):
    say(ctx, "We do that for every week of the season and average over the farm areas:")
    ndvi, wide = load_ndvi(ctx)
    y = ndvi[pd.to_datetime(ndvi["week_ending"]).dt.year == ctx.year].head(8).copy()
    y["week_ending"] = pd.to_datetime(y["week_ending"]).dt.strftime("%b %d, %Y")
    y["ndvi"] = y["ndvi"].map(lambda v: f"{v:.2f}")
    table_card(y.rename(columns={"week_ending": "week ending", "ndvi": "average greenness (NDVI)"}).reset_index(drop=True),
               f"Step 4 - One greenness number per week ({ctx.year})", f"Average across our farming areas, from the pictures (cropland mask: {pick_mask(ctx)})", "04a_ndvi_table.png", ctx)
    fig, ax = chart(f"{ctx.year}: the crop turning green", "Each thin line is one farming area; the thick line is their average")
    if wide is not None:
        w = wide[wide.index.year == ctx.year]
        for c in w.columns:
            ax.plot(w.index, w[c], lw=2, alpha=0.6, label=c.replace("_", " "))
    m = ndvi[pd.to_datetime(ndvi["week_ending"]).dt.year == ctx.year]
    ax.plot(m["week_ending"], m["ndvi"], color=GREEN, lw=6, marker="o", ms=9, label="average")
    ax.set_ylabel("Greenness (NDVI)", color=FG, fontsize=18)
    ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=16)
    _finish(fig, "04b_ndvi_chart.png", ctx)


@chapter(5, "Putting the two together")
def ch_join(ctx: Ctx):
    say(ctx, "Now we line up the satellite's number with the USDA's number, week by week:")
    usda, _ = load_usda(ctx)
    ndvi, _w = load_ndvi(ctx)
    t = build_table(ndvi, usda)
    y = t[t["year"] == ctx.year][["week_ending", "ndvi", "ge", "ge_prev"]].head(8).copy()
    y["week_ending"] = y["week_ending"].dt.strftime("%b %d")
    y["ndvi"] = y["ndvi"].map(lambda v: f"{v:.2f}")
    for c in ("ge", "ge_prev"):
        y[c] = y[c].map(lambda v: "-" if pd.isna(v) else f"{v:.0f}%")
    table_card(y.rename(columns={"week_ending": "week ending", "ndvi": "satellite greenness", "ge": "USDA rating", "ge_prev": "last week's USDA rating"}).reset_index(drop=True),
               f"Step 5a - Satellite vs USDA ({ctx.year})", "One row per week: what the satellite saw, and what the USDA reported", "05a_joined_table.png", ctx, fontsize=20)
    d = t.dropna(subset=["ndvi", "ge"]).copy()
    d["ndvi_anom"] = d["ndvi"] - d.groupby("week")["ndvi"].transform("mean")
    d["ge_anom"] = d["ge"] - d.groupby("week")["ge"].transform("mean")
    r = float(np.corrcoef(d["ndvi_anom"], d["ge_anom"])[0, 1])
    fig, ax = chart("Greener than normal ... rated better than normal?", f"Each dot is one week. In-sample look only (r = {r:.2f}, n = {len(d)}) - the real test comes next.")
    ax.scatter(d["ndvi_anom"], d["ge_anom"], s=60, color=GREEN, alpha=0.65)
    k = np.polyfit(d["ndvi_anom"], d["ge_anom"], 1)
    xs = np.linspace(d["ndvi_anom"].min(), d["ndvi_anom"].max(), 50)
    ax.plot(xs, np.polyval(k, xs), color=GOLD, lw=4)
    ax.axhline(0, color="#6e7681", lw=1); ax.axvline(0, color="#6e7681", lw=1)
    ax.set_xlabel("Satellite greenness vs normal for that week (NDVI)", color=MUTED, fontsize=16)
    ax.set_ylabel("USDA rating vs normal for that week (% points)", color=FG, fontsize=18)
    _finish(fig, "05b_relationship.png", ctx)


@chapter(6, "Counting only farmland (the cropland mask)")
def ch_mask(ctx: Ctx):
    say(ctx, "Our first greenness number averaged EVERYTHING in the box: corn, soybeans, towns, roads, grass.")
    say(ctx, "The USDA's Cropland Data Layer shows land where corn is regularly grown, so we leave out towns, forest and water.")
    say(ctx, "Honest limit: it cannot tell this year's corn from this year's soybeans - fields rotate between them.")
    code(ctx, "usda-cdl (Planetary Computer)  ->  how many of the 14 years 2008-2021 was each 30 m pixel corn?")
    code(ctx, "mask = corn planted in at least 3 of those 14 years")
    masked_name = DEFAULT_MASK if ctx.mask in ("", "none") else ctx.mask
    if not ctx.demo and not (ndvi_path("none").exists() and ndvi_path(masked_name).exists()):
        say(ctx, f"  (needs both the unmasked and the '{masked_name}' downloads: python run_real.py fetch --mask none / --mask {masked_name})")
        return
    plain, _ = load_ndvi(ctx, "none")
    masked, _ = load_ndvi(ctx, masked_name)
    fig, ax = chart(f"{ctx.year}: all land vs farmland only", "Average greenness (NDVI) by week, same satellite pictures, different pixels counted")
    for df, label, colr in ((plain, "everything in the box", "#9aa4b2"), (masked, "farmland only (cropland mask)", GREEN)):
        d = df[pd.to_datetime(df["week_ending"]).dt.year == ctx.year]
        ax.plot(d["week_ending"], d["ndvi"], color=colr, lw=5, marker="o", ms=9, label=label)
    ax.set_ylabel("Greenness (NDVI)", color=FG, fontsize=18)
    ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=18)
    _finish(fig, "06a_mask_before_after.png", ctx)
    try:                                              # the map of what the mask keeps (needs the picture + mask; cached after first use)
        import numpy as _np
        if ctx.demo:
            fr = V.demo_frame(ctx.year, ctx.week, seed=7)
            mk = ~(_np.isfinite(fr["ndvi"]) & (fr["ndvi"] < 0.3))
        else:
            from satcorn.data_cdl import load_cdl_mask
            from satcorn.data_ndvi import utm_epsg
            fr = V.fetch_week_frame(ctx.area, AOIS[ctx.area], ctx.year, ctx.week, resolution=60)
            mk = load_cdl_mask(ctx.area, AOIS[ctx.area], masked_name, 60, utm_epsg(AOIS[ctx.area]))
        if fr is not None:
            V.render_mask_map(fr, mk, ctx.area, masked_name, ctx.out / "06b_mask_map.png", demo=ctx.demo)
            ctx.files.append("06b_mask_map.png")
            say(ctx, "  -> saved 06b_mask_map.png")
    except Exception as e:                            # never lose the chart because the map failed
        say(ctx, f"  (mask map skipped: {type(e).__name__}: {str(e)[:100]})")
    say(ctx, "Next: does the farmland-only number track the USDA better?   python run_real.py compare")


# ------------------------------------------------------------------ the result (chapters 7-10)
# Every number below comes from satcorn.pipeline.run_all with the pre-registered Params() on seasons BEFORE the holdout.
# Nothing is typed in by hand, so the cards always match `python run_real.py test`.
_RESULTS: dict = {}


def results(ctx: Ctx) -> dict:
    """Run the pre-registered tests once per session (cached) + the shuffle distributions for the histograms."""
    from satcorn.pipeline import run_all, verdict
    from satcorn.validate import test1_permutation
    from satcorn.backtest import summarize
    key = (ctx.demo, pick_mask(ctx))
    if key in _RESULTS:
        return _RESULTS[key]
    if ctx.demo:
        ndvi, usda, yields, prices = _synthetic(ctx)
        p = Params(n_perm=500, n_perm_t1=30)           # fewer shuffles: demo cards are for checking the style only
    else:
        ndvi, _ = load_ndvi(ctx)
        usda, _ = load_usda(ctx)
        prices = load_prices(ctx)
        yields = pd.read_csv(DATA_DIR / "usda_yield.csv")
        yields = yields[yields["year"] < HOLDOUT_YEAR]
        p = Params()                                    # the pre-registered settings, unchanged
    say(ctx, "  (running the tests: about 10 seconds)")
    res = run_all(ndvi, usda, yields, prices, p)
    t = res["_table"]
    perm = test1_permutation(t, p.n_perm_t1, p.seed, p.min_train_seasons, return_null=True)
    bt = summarize(res["_trades"], p.n_perm, p.seed, return_null=True)
    bt0 = summarize(res["_trades_no_satellite"], p.n_perm, p.seed, return_null=True)
    # same seed -> exactly the numbers run_all reported; fail loudly if the histogram would ever disagree with the test
    assert perm["p_value_one_sided"] == res["test1_permutation"]["p_value_one_sided"]
    assert bt["permutation_p_value"] == res["test3_backtest"]["permutation_p_value"]
    yrs = t.dropna(subset=["implied", "ge"])["year"]
    span = f"{yrs.min()}-{yrs.max()}"
    import satcorn.config as _cfg
    data = "" if ctx.demo else (" | cloud-leak fix applied" if _cfg.NDVI_VERSION == "v3" else " | original data (no cloud fix)")
    sub = (f"{'DEMO data' if ctx.demo else span} | settings fixed in advance (gap {p.theta:g} pts, hold {p.hold_days} day, "
           f"costs {p.cost_bps:g} bps){data}")
    vsub = ("Trading settings fixed in advance. The cloud-leak fix was added later; the original data gave the same verdict."
            if not ctx.demo and _cfg.NDVI_VERSION == "v3" else "The pre-registered test: settings fixed before we saw any results")
    out = {"res": res, "perm": perm, "bt": bt, "bt0": bt0, "p": p, "span": span, "sub": sub, "verdict": verdict(res), "verdict_sub": vsub}
    _RESULTS[key] = out
    return out


def _style_legend(ax, size: int = 16):
    ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=size)


def _shuffle_hist(ax, null, obs, color, xlabel):
    ax.hist(null, bins=30, color="#3a3f47", edgecolor=BG, label="shuffled (no real link)")
    ax.axvline(obs, color=color, lw=6, label="our real result")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=16)
    ax.set_ylabel("how many shuffles", color=FG, fontsize=18)
    _style_legend(ax, 18)


@chapter(7, "The test: does the satellite see what the USDA sees?")
def ch_test1(ctx: Ctx):
    R = results(ctx)
    ctx.footer = R['sub']
    t, t1, perm = R["res"]["_table"], R["res"]["test1_condition"], R["perm"]
    say(ctx, "The fair test: for each season, we build the satellite model from the OTHER seasons only,")
    say(ctx, "then ask: when the satellite said 'better than a normal week', was the USDA rating better than normal too?")
    code(ctx, "python run_real.py test")
    d = t.dropna(subset=["implied", "base", "ge"])
    x, y = d["implied"] - d["base"], d["ge"] - d["base"]
    r = t1["corr_oos"]
    fig, ax = chart("Did the satellite see what the USDA saw?",
                    f"Each dot = one week, predicted from other seasons only. r = {r:.2f} (1 = perfect, 0 = no link)")
    ax.scatter(x, y, s=70, color=GREEN, alpha=0.65)
    k = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, np.polyval(k, xs), color=GOLD, lw=4)
    ax.axhline(0, color="#6e7681", lw=1); ax.axvline(0, color="#6e7681", lw=1)
    ax.set_xlabel("Satellite's guess: rating vs a normal week (% points)", color=MUTED, fontsize=16)
    ax.set_ylabel("Actual USDA rating vs a normal week (% points)", color=FG, fontsize=18)
    _finish(fig, "07a_satellite_vs_usda.png", ctx)

    null = perm["_null_corr_oos"]
    n_hi = int(np.sum(null >= perm["obs_corr_oos"]))
    say(ctx, f"Is r = {r:.2f} better than luck? We gave every season ANOTHER season's satellite data and re-ran everything, {len(null)} times.")
    fig, ax = chart("Could plain luck do this well?",
                    f"{n_hi} of {len(null)} shuffled versions scored as high as the real data (p = {perm['p_value_one_sided']:.2f}; "
                    f"we needed below 0.05)")
    _shuffle_hist(ax, null, perm["obs_corr_oos"], GREEN, "Correlation with the USDA rating (r)")
    _finish(fig, "07b_luck_test.png", ctx)

    s = t[(t["year"] == ctx.year)].dropna(subset=["implied"])
    if len(s):
        fig, ax = chart(f"{ctx.year}, week by week: satellite's guess vs the USDA",
                        f"The satellite model for {ctx.year} was built only from the other seasons")
        ax.plot(s["week"], s["base"], color="#9aa4b2", lw=3, ls="--", label="a normal year (no satellite)")
        ax.plot(s["week"], s["implied"], color=GREEN, lw=5, marker="o", ms=9, label="satellite's guess")
        ax.plot(s["week"], s["ge"], color=GOLD, lw=5, marker="s", ms=9, label="actual USDA rating")
        ax.set_xlabel("ISO week of the year (23 = early June, 35 = end of August)", color=MUTED, fontsize=16)
        ax.set_ylabel("% of corn rated good/excellent", color=FG, fontsize=18)
        _style_legend(ax)
        _finish(fig, "07c_one_season.png", ctx)


@chapter(8, "The trading question: can it see NEXT week's change?")
def ch_test1b(ctx: Ctx):
    R = results(ctx)
    ctx.footer = R['sub']
    t, t1b, p = R["res"]["_table"], R["res"]["test1b_predictive"], R["p"]
    say(ctx, "To trade, the satellite must tell us something the market doesn't know yet: the NEXT rating change.")
    say(ctx, "We compare it with a version that has NO satellite: it just assumes ratings drift back towards normal.")
    w, wo = t1b["pearson"], t1b.get("pearson_without_satellite", float("nan"))
    fig, ax = chart("Can the satellite see next week's rating change?",
                    f"How well each version predicts the change in the next USDA report (r: 0 = no link)")
    bars = ax.bar(["with the satellite", "satellite switched off"], [w, wo], color=[GREEN, "#9aa4b2"], width=0.5)
    for b, v in zip(bars, [w, wo]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"r = {v:.2f}", ha="center", va="bottom", color=FG, fontsize=28, weight="bold")
    ax.tick_params(axis="x", labelsize=22, colors=FG)
    ax.set_ylim(min(0, w, wo) - 0.05, max(0.3, w, wo) + 0.08)
    ax.set_ylabel("Correlation with the next rating change (r)", color=FG, fontsize=18)
    ax.text(0.5, 0.93, f"When the satellite disagreed by {p.theta:g}+ points ({t1b['n_big_gaps']} weeks), it called the direction right "
            f"{t1b['direction_hit_rate_big_gaps']:.0%} of the time. A coin flip: 50%.",
            transform=ax.transAxes, ha="center", color=GOLD, fontsize=20)
    _finish(fig, "08a_with_vs_without.png", ctx)

    d = t.dropna(subset=["implied", "ge", "ge_prev"])
    gap, chg = d["implied"] - d["ge_prev"], d["ge"] - d["ge_prev"]
    fig, ax = chart("The gap vs what happened next",
                    f"Each dot = one week. Right of the gold lines = satellite says 'better than last report'")
    ax.scatter(gap, chg, s=70, color=GREEN, alpha=0.65)
    for v in (-p.theta, p.theta):
        ax.axvline(v, color=GOLD, ls="--", lw=2)
    ax.axhline(0, color="#6e7681", lw=1)
    ax.set_xlabel("Satellite's guess minus last published rating (% points)", color=MUTED, fontsize=16)
    ax.set_ylabel("Actual change in the next report (% points)", color=FG, fontsize=18)
    _finish(fig, "08b_gap_vs_change.png", ctx)


@chapter(9, "The backtest: would it have made money?")
def ch_backtest(ctx: Ctx):
    R = results(ctx)
    ctx.footer = R['sub']
    res, bt, bt0, p = R["res"], R["bt"], R["bt0"], R["p"]
    tr, tr0 = res["_trades"], res["_trades_no_satellite"]
    say(ctx, f"The rule: if the satellite's guess is {p.theta:g}+ points away from the last USDA rating, buy (or short) corn at")
    say(ctx, f"Monday's close, before the report, and sell {p.hold_days} trading day later. Costs: {p.cost_bps:g} bps per trade.")
    if tr.empty:
        say(ctx, "  no trades - nothing to show")
        return
    fig, ax = chart("Would it have made money?",
                    f"Running total after costs, trade by trade ({len(tr)} trades)")
    cost = p.cost_bps / 1e4
    lines = [(tr["net_return"], GREEN, 5, "the satellite strategy"),
             (tr0["net_return"] if not tr0.empty else None, "#9aa4b2", 3, "same rule, satellite switched off"),
             (tr["asset_return"] - cost, BLUE, 3, "always buy on those same Mondays")]
    for r, colr, lw, label in lines:
        if r is not None:
            ax.plot(np.arange(1, len(r) + 1), 100 * (np.cumprod(1 + r.to_numpy()) - 1), color=colr, lw=lw, label=label)
    for i in np.flatnonzero(tr["year"].diff().fillna(1).to_numpy() != 0):
        ax.axvline(i + 1, color="#3a3f47", lw=1)
        ax.text(i + 1.5, 0.97, str(tr["year"].iloc[i]), transform=ax.get_xaxis_transform(), color=MUTED, fontsize=14, va="top")
    ax.axhline(0, color="#6e7681", lw=1.5)
    ax.set_xlabel("Trade number (thin lines = start of each season)", color=MUTED, fontsize=16)
    ax.set_ylabel("Total return so far (%)", color=FG, fontsize=18)
    _style_legend(ax)
    _finish(fig, "09a_money_curve.png", ctx)

    null = 100 * bt["_null"]
    n_hi = int(np.sum(bt["_null"] >= bt["_obs_gross"]))
    fig, ax = chart("Better than random up/down guesses?",
                    f"{len(null)} versions that buy or short at random on the same {len(tr)} days: {n_hi} did as well "
                    f"(p = {bt['permutation_p_value']:.2f})")
    _shuffle_hist(ax, null, 100 * bt["_obs_gross"], GREEN, "Average return per trade before costs (%)")
    _finish(fig, "09b_luck_test_trades.png", ctx)

    def col(b):
        if not b.get("n_trades"):
            return ["0"] + ["-"] * 6
        lo, hi = b["bootstrap_95ci_pct"]
        return [str(b["n_trades"]), f"{b['hit_rate']:.0%}", f"{b['mean_net_per_trade_pct']:+.2f}%", f"{lo:+.2f}% to {hi:+.2f}%",
                f"{b['total_return_pct']:+.1f}%", f"{b['max_drawdown_pct']:.1f}%", f"{b['permutation_p_value']:.2f}"]
    tbl = pd.DataFrame({"": ["trades", "winning trades", "average per trade (after costs)", "likely range of that average (95%)",
                             "total return", "worst drop from a peak", "luck test p (need < 0.05)"],
                        "with the satellite": col(bt), "satellite switched off": col(bt0)})
    table_card(tbl, "The backtest in numbers", "Every trade the rule made, after costs, next to the same rule without the satellite", "09c_backtest_table.png", ctx, fontsize=24)


@chapter(10, "The verdict (and what's next)")
def ch_verdict(ctx: Ctx):
    R = results(ctx)
    ctx.footer = R['sub']
    res, p = R["res"], R["p"]
    t1, perm, t1b, bt = res["test1_condition"], R["perm"], res["test1b_predictive"], R["bt"]
    say(ctx, "Three questions, three answers:")
    promising = R["verdict"].startswith("Promising")
    title = "Verdict: promising on paper (not proven)" if promising else "Verdict: no tradable edge"
    bottom = ("Promising in the backtest - only the untouched final exam can confirm it." if promising else
              "In three small farming areas, satellite greenness added nothing the USDA didn't have.")
    text_card(title, [
        (f"1. Tracks the USDA rating?      r = {t1['corr_oos']:.2f}, and luck does that often (p = {perm['p_value_one_sided']:.2f})", FG, 28),
        (f"2. Sees next week's change?      r = {t1b['pearson']:.2f} with the satellite, {t1b.get('pearson_without_satellite', float('nan')):.2f} without", FG, 28),
        (f"3. Makes money?      {bt.get('mean_net_per_trade_pct', float('nan')):+.2f}% per trade after costs, {bt.get('n_trades', 0)} trades (p = {bt.get('permutation_p_value', float('nan')):.2f})", FG, 28),
        ("", FG, 20),
        (bottom, GOLD, 28),
        (f"Pipeline verdict: {R['verdict'].split('. ')[0]}.", MUTED, 20)],
        "10a_verdict.png", ctx, R["verdict_sub"])

    t2 = res["test2_yield"]
    if "rmse_trend_only" in t2:
        say(ctx, "One thing did look interesting - but we can't trust it yet:")
        fig, ax = chart("Interesting, but NOT proven: end-of-season yield",
                        f"Average miss predicting each season's US corn yield from the other seasons. Only {t2['n_seasons']} seasons. "
                        f"Not part of the trading test.")
        vals = [t2["rmse_trend_only"], t2["rmse_trend_plus_ndvi"]]
        bars = ax.bar(["long-term trend only", "trend + satellite greenness"], vals, color=["#9aa4b2", GREEN], width=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f} bu/acre", ha="center", va="bottom", color=FG, fontsize=28, weight="bold")
        ax.tick_params(axis="x", labelsize=22, colors=FG)
        ax.set_ylim(0, max(vals) * 1.3)
        ax.set_ylabel("Average miss (bushels per acre, lower = better)", color=FG, fontsize=18)
        ax.text(0.5, 0.93, f"{t2['n_seasons']} seasons is too few to tell a real effect from luck. It needs many more seasons before we believe it.",
                transform=ax.transAxes, ha="center", color=GOLD, fontsize=20)
        _finish(fig, "10b_yield_maybe.png", ctx)

    say(ctx, f"And the final exam: {HOLDOUT_YEAR}.")
    text_card(f"Next: the final exam ({HOLDOUT_YEAR})", [
        (f"No test, model or setting in this video has used the {HOLDOUT_YEAR} season.", FG, 30),
        (f"Settings frozen: trade when the gap is {p.theta:g}+ points, hold {p.hold_days} day, {p.cost_bps:g} bps costs.", FG, 30),
        ("We run it once. Whatever it says goes in the video.", GOLD, 30),
        ("(One season gives only a handful of trades: it can embarrass the idea, not prove it.)", MUTED, 24)],
        "10c_final_exam.png", ctx, "Paper trading only - not financial advice")

    # --- the exam result (only once it has been run: outputs/holdout_2026.json, written from the single holdout run)
    import json
    f = OUT_DIR / f"holdout_{HOLDOUT_YEAR}.json"
    if ctx.demo or not f.exists():
        return
    H = json.loads(f.read_text())
    t1, t1b, bt, bt0 = H["test1_condition"], H["test1b_predictive"], H["backtest"], H["backtest_no_satellite"]
    ctx.footer = f"{HOLDOUT_YEAR} only, run once | settings frozen (gap {p.theta:g} pts, hold {p.hold_days} day, costs {p.cost_bps:g} bps) | cloud-leak fix applied"
    say(ctx, f"The final exam: the {HOLDOUT_YEAR} season, never seen by any model or setting. Run once.")
    wins = sum(1 for t in H["trades"] if t["net_return"] > 0)
    text_card(f"Final exam ({HOLDOUT_YEAR}): it didn't rescue the idea", [
        (f"1. Tracks the USDA rating?   Direction partly (r = {t1['corr_oos']:.2f}), but further off than a normal year", FG, 26),
        (f"      (average miss {t1['rmse_satellite']:.1f} points with the satellite vs {t1['rmse_no_satellite']:.1f} without)", MUTED, 22),
        (f"2. Sees next week's change?   r = {t1b['pearson']:.2f} vs {t1b['pearson_without_satellite']:.2f} without - {t1b['n']} weeks, could be luck (p = {t1b['pearson_p']:.2f})", FG, 26),
        (f"3. Makes money?   {bt['n_trades']} trades, {wins} winner, {bt['total_return_pct']:+.1f}% total after costs (satellite off: {bt0['total_return_pct']:+.1f}%)", FG, 26),
        ("", FG, 20),
        ("Same answer as 2018-2025. And 3 trades can't prove anything either way.", GOLD, 28)],
        "10d_exam_result.png", ctx, f"{HOLDOUT_YEAR}: a season the model had never seen")
    rows = [{"Monday (entry)": t["entry_date"], "satellite saw": "healthier" if t["side"] < 0 else "worse",
             "trade": "short corn" if t["side"] < 0 else "buy corn", "gap (points)": f"{abs(t['gap']):.1f}",
             "corn next day": f"{100 * t['asset_return']:+.2f}%", "result after costs": f"{100 * t['net_return']:+.2f}%"} for t in H["trades"]]
    table_card(pd.DataFrame(rows), f"The {len(rows)} trades of {HOLDOUT_YEAR}", "Every trade the frozen rule made in the final exam. 'healthier' = the satellite rated the crop above the USDA's last report", "10e_exam_trades.png", ctx, fontsize=22)
    ctx.footer = R["sub"]


# ------------------------------------------------------------------ extra cards from NARRATION_SCRIPT.md (build list)
def two_panel(title: str, subtitle: str):
    fig, axes = plt.subplots(1, 2, figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.10, wspace=0.18)
    for ax in axes:
        ax.set_facecolor(BG)
        ax.tick_params(colors=MUTED, labelsize=15)
        ax.grid(color="#222831", lw=1)
        for s in ax.spines.values():
            s.set_color("#222831")
    fig.text(0.06, 0.93, title, fontsize=32, color=FG, weight="bold", va="center")
    fig.text(0.06, 0.885, subtitle, fontsize=18, color=MUTED, va="center")
    return fig, axes


@chapter(0, "Cold open: the question and the rules")
def ch_rules(ctx: Ctx):
    p = Params()
    say(ctx, "Before looking at any results, the rules were written down and frozen:")
    text_card("The rules, written before the test", [
        ("Question: can free satellite photos predict the USDA's weekly corn rating, and the price?", FG, 28),
        (f"Trade only when the satellite disagrees with the last rating by {p.theta:g}+ points", FG, 28),
        (f"Buy or short at Monday's close, sell {p.hold_days} trading day later, {p.cost_bps:g} bps costs per trade", FG, 28),
        ("Every model is judged only on seasons it has never seen", FG, 28),
        (f"The {HOLDOUT_YEAR} season stays locked away for one final exam", GOLD, 28),
        ("Paper trading only - not financial advice", MUTED, 22)],
        "00a_rules.png", ctx, "Changing them after seeing results would be cheating")


@chapter(11, "Extra cards: report-day moves, the 2022 bug, two years, old score, leave-one-out")
def ch_extras(ctx: Ctx):
    """Visuals the narration script asked for. Files are named by the chapter they belong to (02c, 03e, 07d-07g)."""
    # --- 02c: is there anything to trade? price move the day after a report vs other days (season weeks only)
    px = load_prices(ctx)["close"].sort_index()
    ret = px.pct_change().abs() * 100
    d = pd.DataFrame({"ret": ret})
    iso = d.index.isocalendar()
    d = d[(iso["week"] >= 23).to_numpy() & (iso["week"] <= 36).to_numpy() & (d.index.year >= 2018)].dropna()
    report_next = d.index.dayofweek == 1                     # Tuesday close vs Monday close = the move across the Monday 4pm report
    a, b = d.loc[report_next, "ret"].mean(), d.loc[~report_next, "ret"].mean()
    fig, ax = chart("Does the price move more after a crop report?",
                    f"Average size of the daily move, June-August {d.index.year.min()}-{d.index.year.max()} ({PRICE_SYMBOL} fund)")
    bars = ax.bar(["day after a report (Tuesday)", "all other days"], [a, b], color=[GOLD, "#9aa4b2"], width=0.5)
    for bar, v in zip(bars, [a, b]):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.02, f"{v:.2f}%", ha="center", va="bottom", color=FG, fontsize=28, weight="bold")
    ax.tick_params(axis="x", labelsize=22, colors=FG)
    ax.set_ylim(0, max(a, b) * 1.3)
    ax.set_ylabel("Average move, up or down (%)", color=FG, fontsize=18)
    _finish(fig, "02c_report_day_moves.png", ctx)
    say(ctx, f"  report day {a:.2f}% vs other days {b:.2f}% ({int(report_next.sum())} vs {int((~report_next).sum())} days)")

    # --- 03e: the 2022 offset bug, one real 2023 picture computed with and without the correction
    if ctx.demo:
        fr = V.demo_frame(2023, 30, seed=7)
    else:
        fr = V.fetch_week_frame(ctx.area, AOIS[ctx.area], 2023, 30)
    if fr is not None:
        ok = np.isfinite(fr["ndvi"])
        red = fr["rgb"][..., 0].astype("float64")
        nd = fr["ndvi"].astype("float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            nir = red * (1 + nd) / (1 - nd)                       # invert NDVI = (nir-red)/(nir+red)
        broken = np.where(ok, ((nir + 0.1) - (red + 0.1)) / (nir + red + 0.2), np.nan)   # what we got WITHOUT removing the +0.1
        fig, axes = two_panel(f"The bug: same picture ({fr['date']}), two answers",
                              "From 2022 the data carries a hidden +1000 in every pixel. Forget to remove it and the crop looks sick.")
        cmap = plt.get_cmap("RdYlGn")
        for ax, img, label in ((axes[0], broken, "WITHOUT the fix"), (axes[1], np.where(ok, nd, np.nan), "WITH the fix")):
            ax.imshow(img, cmap=cmap, vmin=0.1, vmax=0.9)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"{label}: average greenness {np.nanmean(img):.2f}", color=FG, fontsize=24, pad=14)
        fig.text(0.5, 0.04, "Fix: brightness = raw value x 0.0001, minus 0.1 for pictures processed from 25 Jan 2022", ha="center", color=GOLD, fontsize=20)
        _finish(fig, "03e_offset_bug.png", ctx)

    # --- 07d / 07e: two years that tell the story
    ndvi, _ = load_ndvi(ctx)
    usda, _ = load_usda(ctx)
    for year, name, line in ((2019, "07d_two_years_2019.png", "Late planting: the satellite saw it, but the USDA had already rated it low."),
                             (2023, "07e_two_years_2023.png", "The USDA rated the crop low; our three areas looked normal from space.")):
        fig, axes = two_panel(f"{year}: what the satellite saw vs what the USDA said", line)
        season_overlay(axes[0], ndvi, "ndvi", year, GREEN, "Satellite greenness (NDVI), our 3 areas")
        season_overlay(axes[1], usda[(pd.to_datetime(usda["week_ending"]).dt.year >= 2018)], "ge", year, GOLD, "USDA: % rated good/excellent (US)")
        for ax in axes:
            ax.set_xlim(22.5, 35.5)
            ax.xaxis.label.set_fontsize(13)
            ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=13)
        _finish(fig, name, ctx)

    # --- 07f: the old score was biased: its luck test
    R = results(ctx)
    ctx.footer = R["sub"]
    perm = R["perm"]
    old = perm["_null_old_metric"]
    fig, ax = chart("My first score said 'worse than useless'. The score was wrong.",
                    f"The old score on {len(old)} shuffled (meaningless) versions averages {np.mean(old):.2f}: the method itself pushes it negative")
    _shuffle_hist(ax, old, perm["obs_old_metric"], GOLD, "Old score (correlation after removing each week's average)")
    _finish(fig, "07f_old_score_bias.png", ctx)

    # --- 07g: leave-one-season-out diagram
    yrs = sorted(R["res"]["_table"].dropna(subset=["implied", "ge"])["year"].unique())
    fig, ax = chart("The fair test: never grade on a year the model has seen",
                    "Each row is one round. Grey years teach the model; the gold year is the exam.")
    ax.grid(False)
    for i, test_year in enumerate(yrs):
        for j, y in enumerate(yrs):
            ax.add_patch(plt.Rectangle((j, -i), 0.9, 0.8, color=GOLD if y == test_year else "#3a3f47"))
            ax.text(j + 0.45, -i + 0.4, str(y), ha="center", va="center", fontsize=15, color=BG if y == test_year else FG, weight="bold")
    ax.set_xlim(-0.2, len(yrs)); ax.set_ylim(-len(yrs) + 0.6, 1)
    ax.set_xticks([]); ax.set_yticks([])
    _finish(fig, "07g_leave_one_out.png", ctx)
    ctx.footer = ""


# ------------------------------------------------------------------ chapter 12: explainer cards for script draft 2
@chapter(12, "Explainer cards: NDVI maths, cloud rule, what r means, one week, the twist, 2025, three tests")
def ch_explainers(ctx: Ctx):
    """Cards named by where they play (03f, 04c, 07i, 08c, 09d, 09e, 11a). Numbers come from the data, except 03f
    (round teaching numbers, labelled) and 07i (made-up example scatters, labelled)."""
    from satcorn.features import ImpliedRatingModel
    R = results(ctx)
    res, p = R["res"], R["p"]
    t = res["_table"]

    # --- 03f: NDVI worked examples (illustrative reflectances)
    text_card("NDVI: the greenness score, worked out", [
        ("NDVI = (infrared - red) / (infrared + red)", GREEN, 44),
        ("Healthy corn:  infrared 40%, red 5%   ->  (40 - 5) / (40 + 5)  =  35 / 45  =  0.78", FG, 28),
        ("Bare soil:      infrared 25%, red 20%  ->  (25 - 20) / (25 + 20)  =  5 / 45  =  0.11", FG, 28),
        ("The 2022 bug:  add 10 to both  ->  (50 - 15) / (50 + 15)  =  35 / 65  =  0.54  (same field!)", GOLD, 28),
        ("Round example numbers for teaching; real pixels vary.", MUTED, 20)],
        "03f_ndvi_math.png", ctx, "One formula, three examples")

    # --- 04c: original data vs cloud rule (real numbers; needs both data versions)
    if not ctx.demo:
        import glob
        import satcorn.config as _c
        from satcorn.pipeline import run_all
        if _c.ndvi_path("corn_freq", "v2").exists():
            ndvi2 = before_holdout(pd.read_csv(_c.ndvi_path("corn_freq", "v2"), parse_dates=["week_ending"]), "week_ending")
            usda, _ = load_usda(ctx)
            yields = pd.read_csv(DATA_DIR / "usda_yield.csv")
            r2 = run_all(ndvi2, usda, yields[yields["year"] < HOLDOUT_YEAR], load_prices(ctx), p)
            def empty(v):
                fs = [f for f in glob.glob(str(_c.ndvi_cache_dir(v) / "corn_freq_*_20??.csv"))]
                d = pd.concat(pd.read_csv(f, parse_dates=["week_ending"]) for f in fs)
                d = d[d["week_ending"].dt.year < HOLDOUT_YEAR]
                return int(d["ndvi"].isna().sum()), len(d)
            sc = pd.concat(pd.read_csv(f) for f in glob.glob(str(_c.ndvi_cache_dir("v3") / "corn_freq_*_scenes.csv")))
            sc = sc[pd.to_datetime(sc["week_ending"]).dt.year < HOLDOUT_YEAR]
            (e2, n2), (e3, _) = empty("v2"), empty("v3")
            def col(r, e, rej):
                a, b, c = r["test1_condition"], r["test1_permutation"], r["test3_backtest"]
                return [rej, f"{e} of {n2}", f"r {a['corr_oos']:.2f} (luck p {b['p_value_one_sided']:.2f})",
                        f"{c['n_trades']} trades, {c['mean_net_per_trade_pct']:+.2f}% each", "STOP"]
            tbl = pd.DataFrame({"": ["pictures thrown away", "empty area-weeks", "tracks the USDA rating?", "backtest", "verdict"],
                                "original data": col(r2, e2, "0"),
                                "with the cloud rule": col(res, e3, f"{(~sc['kept']).mean():.0%}")})
            table_card(tbl, "Did the cloud fix change the answer?", "Rule: a picture counts only if at least half of what it saw is clear (fixed before re-running)",
                       "04c_cloud_rule.png", ctx, fontsize=24)

    # --- 07i: what r looks like (made-up examples)
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.78, bottom=0.12, wspace=0.12)
    fig.text(0.04, 0.93, "What the correlation r looks like", fontsize=32, color=FG, weight="bold", va="center")
    fig.text(0.04, 0.885, "Made-up examples, 100 dots each. Our fair test scored r = "
             f"{res['test1_condition']['corr_oos']:.2f}: the right-hand picture.", fontsize=18, color=MUTED, va="center")
    for ax, target in zip(axes, (0.9, 0.4, 0.0)):
        x = rng.normal(size=100); x = (x - x.mean()) / x.std()
        e = rng.normal(size=100); e = e - e.mean(); e = e - (e @ x) / (x @ x) * x; e = e / e.std()   # noise with r = 0 to x exactly
        y = target * x + np.sqrt(1 - target ** 2) * e                                                 # so r equals target exactly
        r = float(np.corrcoef(x, y)[0, 1])
        ax.set_facecolor(BG); ax.scatter(x, y, s=45, color=GREEN, alpha=0.7)
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color("#222831")
        ax.set_title(f"r = {r:.1f}", color=FG, fontsize=30, pad=12)
        ax.set_xlabel({0.9: "strong link", 0.4: "weak link", 0.0: "no link"}[target], color=GOLD, fontsize=24)
    _finish(fig, "07i_what_is_r.png", ctx)

    # --- 08c: one week worked through (the last full week of July in ctx.year, model built WITHOUT that year)
    yr = ctx.year if ctx.year in set(t["year"]) else int(t["year"].max())
    rows = t[(t["year"] == yr) & (t["week"] == 30)].dropna(subset=["implied", "ge_prev"])
    if len(rows):
        w = rows.iloc[0]
        m = ImpliedRatingModel().fit(t[t["year"] != yr])
        nb, gap = float(m.ndvi_base[w["week"]]), float(w["implied"] - w["ge_prev"])
        per = m.slope / m.sd * 0.01
        text_card(f"One week, worked through: {pd.Timestamp(w['week_ending']):%d %B %Y}", [
            (f"Greenness this week:  {w['ndvi']:.2f}     normal for this week:  {nb:.2f}     ->  {w['ndvi'] - nb:+.2f}", FG, 28),
            (f"Normal rating for this week:  {w['base']:.1f}%     each +0.01 greenness  =  {per:+.2f} points", FG, 28),
            (f"Satellite's guess:  {w['implied']:.1f}%", GREEN, 32),
            (f"Last USDA report:  {w['ge_prev']:.0f}%     gap:  {w['implied']:.1f} - {w['ge_prev']:.0f}  =  {gap:+.1f} points", FG, 28),
            (f"Gap bigger than {p.theta:g} points  ->  {'BUY corn (rating should fall)' if gap <= -p.theta else ('SELL corn short (rating should rise)' if gap >= p.theta else 'no trade')}", GOLD, 30),
            (f"The model for {yr} was built from the other years only.", MUTED, 20)],
            "08c_one_week_math.png", ctx, "Step 1: the normal rating. Step 2: the satellite's adjustment.")

    # --- 09d: the two ingredients of the gap
    d = t.dropna(subset=["implied", "base", "ge_prev"])
    shout = float((d["base"] - d["ge_prev"]).abs().median())
    whisper = float((d["implied"] - d["base"]).abs().median())
    tr, tr0 = res["_trades"], res["_trades_no_satellite"]
    same = len(set(zip(tr["entry_date"], tr["side"])) & set(zip(tr0["entry_date"], tr0["side"])))
    ctx.footer = R["sub"]
    fig, ax = chart("The twist: what the trades were really based on",
                    f"{same} of {len(tr)} trades were identical with the satellite switched off. Typical size of each part of the gap:")
    bars = ax.bar(["last report vs a normal week", "the satellite's adjustment"], [shout, whisper], color=["#9aa4b2", GREEN], width=0.5)
    for b, v in zip(bars, [shout, whisper]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f} points", ha="center", va="bottom", color=FG, fontsize=30, weight="bold")
    ax.tick_params(axis="x", labelsize=22, colors=FG)
    ax.set_ylim(0, shout * 1.35)
    ax.set_ylabel("Typical size (rating points)", color=FG, fontsize=18)
    ax.axhline(p.theta, color=GOLD, ls="--", lw=2)
    ax.text(0.98, p.theta + 0.1, f"trade threshold: {p.theta:g} points", color=GOLD, fontsize=18, ha="right",
            transform=ax.get_yaxis_transform())
    _finish(fig, "09d_two_ingredients.png", ctx)

    # --- 09e: the 2025 streak
    s = tr[tr["year"] == yr].merge(t[["year", "week", "ge", "ge_prev", "implied"]], on=["year", "week"], how="left")
    if len(s):
        wins = int((s["net_return"] > 0).sum())
        rows = [{"Monday": f"{pd.Timestamp(r.entry_date):%b %d}", "last report": f"{r.ge_prev:.0f}%", "satellite guess": f"{r.implied:.1f}%",
                 "trade": "buy" if r.side > 0 else "short", "report that day": f"{r.ge:.0f}%" if pd.notna(r.ge) else "-",
                 "corn next day": f"{100 * r.asset_return:+.2f}%", "result": f"{100 * r.net_return:+.2f}%"} for r in s.itertuples()]
        table_card(pd.DataFrame(rows), f"{yr}: {len(s)} trades, {wins} winners",
                   f"The rating stayed far above normal, so the rule kept buying. Total {100 * (np.prod(1 + s['net_return']) - 1):+.1f}% after costs.",
                   "09e_2025_streak.png", ctx, fontsize=20)
    ctx.footer = ""

    # --- 11a: the three tests
    text_card("Three tests for any trading idea", [
        ("1. Hide the answers", GREEN, 34),
        ("    Grade the idea only on data it has never seen.", FG, 26),
        ("2. The luck test", GREEN, 34),
        ("    Shuffle the data into nonsense. Does nonsense do just as well?", FG, 26),
        ("3. Switch it off", GREEN, 34),
        ("    Remove the clever part. Does anything change?", FG, 26)],
        "11a_three_tests.png", ctx, "What this project taught me")


# ---- TEMPLATE: copy this to add the next chapter as the video grows -----------------------------------
# @chapter(6, "The gap: where satellite and USDA disagree")
# def ch_gap(ctx: Ctx):
#     say(ctx, "Narration the viewer hears / sees printed...")
#     code(ctx, "the exact command or line of code you want on screen")
#     ... build a DataFrame -> table_card(df, title, subtitle, "06a_name.png", ctx)
#     ... or a chart:  fig, ax = chart(title, subtitle); ax.plot(...); _finish(fig, "06b_name.png", ctx)


# ------------------------------------------------------------------ log, status, CLI
def log_line(text: str, out: Path = VID) -> None:
    out.mkdir(parents=True, exist_ok=True)
    f = out / "VIDEO_LOG.md"
    if not f.exists():
        f.write_text("# Video evolution log\n\nEvery chapter run and note, newest at the bottom.\n\n")
    with f.open("a") as fh:
        fh.write(f"- {datetime.now():%Y-%m-%d %H:%M} | {text}\n")


def run_chapter(num: int, ctx: Ctx) -> None:
    title, fn = CHAPTERS[num]
    print(f"\n=== Chapter {num}: {title} ===", flush=True)
    ctx.files.clear()
    ctx.footer = ""
    fn(ctx)
    ctx.footer = ""
    mode = "DEMO" if ctx.demo else ("live" if ctx.live else "cached/auto")
    log_line(f"chapter {num} '{title}' [{mode}, {ctx.area} {ctx.year} wk{ctx.week}] -> {', '.join(ctx.files)}", ctx.out)


def status(out: Path = VID) -> None:
    print("Chapter  Title" + " " * 44 + "Files made (last modified)")
    for n, (title, _) in sorted(CHAPTERS.items()):
        fs = sorted(out.glob(f"{n:02d}*.png")) if out.exists() else []
        last = max((datetime.fromtimestamp(f.stat().st_mtime) for f in fs), default=None)
        print(f"{n:>5}    {title[:48]:<48} {len(fs)} file(s)" + (f"  ({last:%Y-%m-%d %H:%M})" if last else "  (not made yet)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "run", "log", "status"])
    ap.add_argument("arg", nargs="?", help="chapter number or 'all' (run) / note text (log)")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--area", default="iowa_central", choices=list(AOIS))
    ap.add_argument("--week", type=int, default=30)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--pace", type=float, default=0.0)
    ap.add_argument("--mask", default="", choices=["", *MASKS], help="cropland mask for NDVI (default: best available)")
    a = ap.parse_args()
    if a.cmd == "run" and not a.demo and a.year >= HOLDOUT_YEAR:
        raise SystemExit(f"--year {a.year} is the untouched holdout season. Use a year before {HOLDOUT_YEAR} (or --demo).")
    ctx = Ctx(a.year, a.area, a.week, a.demo, a.live, a.pace, a.mask)
    if a.cmd == "list":
        for n, (t, _) in sorted(CHAPTERS.items()):
            print(f"{n}. {t}")
    elif a.cmd == "status":
        status()
    elif a.cmd == "log":
        log_line(f"NOTE | {a.arg or ''}")
        print("logged.")
    else:
        nums = sorted(CHAPTERS) if a.arg in (None, "all") else [int(a.arg)]
        for n in nums:
            run_chapter(n, ctx)


if __name__ == "__main__":
    main()