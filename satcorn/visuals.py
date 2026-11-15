"""Video-ready visuals: true-colour + NDVI maps, season time-lapse, 'vs normal' anomaly map, story chart.

All images are 1920x1080 on a dark background (drop straight into a video editor).

!! fetch_week_frame() talks to the live Planetary Computer service and is NOT tested live (the build sandbox
!! has no network). Everything else (rendering, time-lapse, anomaly, chart) was tested on synthetic imagery
!! via `python make_visuals.py ... --demo`. Demo output is watermarked and must never be shown as real data.
"""
from __future__ import annotations
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .config import DATA_DIR, OUT_DIR, NDVI_LATENCY_DAYS

IMG_DIR = DATA_DIR / "imagery"
VIS_DIR = OUT_DIR / "visuals"
BG, FG, MUTED = "#0e1117", "#e8e8e8", "#8b949e"
NDVI_CMAP = LinearSegmentedColormap.from_list("ndvi", ["#6b4423", "#b98d52", "#e9d98a", "#a6d96a", "#33a02c", "#0b5d1e"])
NDVI_CMAP.set_bad("#2b2f36")
ANOM_CMAP = plt.get_cmap("BrBG").copy()
ANOM_CMAP.set_bad("#2b2f36")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def pretty(area: str) -> str:
    return area.replace("_", " ").title()


# ----------------------------------------------------------------------------- real imagery (untested live)
def _utm_epsg(bbox) -> int:
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def _save(f: Path, fr: dict) -> None:
    np.savez_compressed(f, rgb=fr["rgb"].astype("float16"), ndvi=fr["ndvi"].astype("float16"),
                        valid_frac=fr["valid_frac"], date=fr["date"], week=fr["week"], year=fr["year"])


def _load(f: Path) -> dict:
    z = np.load(f, allow_pickle=False)
    return {"rgb": z["rgb"].astype("float32"), "ndvi": z["ndvi"].astype("float32"), "valid_frac": float(z["valid_frac"]),
            "date": str(z["date"]), "week": int(z["week"]), "year": int(z["year"])}


def fetch_week_frame(area: str, bbox, year: int, week: int, resolution: int = 40, max_cloud: int = 60, force: bool = False):
    """Least-cloudy Sentinel-2 acquisition day in the pipeline's weekly window -> {rgb, ndvi, valid_frac, date}.
    Cached in data/imagery/. Use resolution=20 for a sharper hero still (slower, bigger)."""
    from collections import defaultdict
    from .data_ndvi import VALID_SCL
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    f = IMG_DIR / f"{area}_{year}_w{week:02d}_r{resolution}_v2.npz"   # v2 = reflectance-corrected
    if f.exists() and not force:
        return _load(f)
    import planetary_computer, pystac_client
    from .data_ndvi import item_reflectance, utm_epsg, NotGeoreferencedWarning
    end = date.fromisocalendar(year, week, 7) - timedelta(days=NDVI_LATENCY_DAYS)
    start = end - timedelta(days=6)
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
                           query={"eo:cloud_cover": {"lt": max_cloud}}).item_collection()
    if len(items) == 0:
        return None
    by_day = defaultdict(list)
    for it in items:
        by_day[it.datetime.date()].append(it)
    best = min(by_day, key=lambda d: np.mean([i.properties.get("eo:cloud_cover", 100) for i in by_day[d]]))
    epsg = utm_epsg(bbox)
    bands = ("B04", "B03", "B02", "B08")
    layers = {b: None for b in bands}
    scl = None
    for it in by_day[best]:                      # tiles of the same day: mosaic, first usable pixel wins
        try:
            refl, s_ = item_reflectance(it, bbox, epsg, resolution, bands=bands)
        except NotGeoreferencedWarning:
            print(f"  skipped scene {it.id}: a band has no georeferencing", flush=True)
            continue
        fill = (s_ != 0) if scl is None else ((s_ != 0) & (scl == 0))
        if scl is None:
            scl = np.zeros_like(s_)
            layers = {b: np.zeros_like(refl[b]) for b in bands}
        for b in bands:
            layers[b][fill] = refl[b][fill]
        scl[fill] = s_[fill]
    if scl is None:                              # every scene of the best day was unusable
        return None
    red, nir = layers["B04"], layers["B08"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    valid = np.isin(scl, VALID_SCL)
    ndvi = np.where(valid, ndvi, np.nan)
    rgb = np.stack([layers["B04"], layers["B03"], layers["B02"]], axis=-1).astype("float32")
    rgb[scl == 0] = np.nan
    fr = {"rgb": rgb, "ndvi": ndvi.astype("float32"), "valid_frac": float(valid.mean()), "date": str(best), "week": week, "year": year}
    _save(f, fr)
    return fr


# ----------------------------------------------------------------------------- rendering
def stretch_params(frames, lo: float = 1, hi: float = 99):
    """ONE shared brightness stretch (same for R, G, B so colours stay true) for a whole sequence, measured on
    clear (non-cloud) pixels only so bright clouds don't wash out the fields, and so brightness doesn't flicker."""
    vals = []
    for fr in frames:
        clear = np.isfinite(fr["ndvi"]) & np.isfinite(fr["rgb"]).all(axis=-1)
        px = fr["rgb"][clear]
        if len(px) > 60000:
            px = px[:: len(px) // 60000]
        vals.append(px.ravel())
    v = np.concatenate(vals)
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def to_display_rgb(rgb, stretch, gamma: float = 0.7):
    lo, hi = stretch
    out = np.clip((rgb - lo) / max(hi - lo, 1e-9), 0, 1) ** gamma
    out[np.isnan(out).any(axis=-1)] = 0.17
    return out


def _canvas():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    return fig


def _text(fig, x, y, s, size=18, color=FG, ha="left", weight="normal"):
    fig.text(x, y, s, fontsize=size, color=color, ha=ha, va="center", weight=weight)


def render_frame(fr: dict, area: str, out_png: Path, stretch=None, demo: bool = False) -> Path:
    stretch = stretch or stretch_params([fr])
    fig = _canvas()
    ax1 = fig.add_axes([0.03, 0.14, 0.45, 0.70]); ax2 = fig.add_axes([0.52, 0.14, 0.45, 0.70])
    ax1.imshow(to_display_rgb(fr["rgb"], stretch)); ax1.axis("off")
    im = ax2.imshow(fr["ndvi"], cmap=NDVI_CMAP, vmin=0.1, vmax=0.9); ax2.axis("off")
    _text(fig, 0.03, 0.93, f"{pretty(area)} · {fr['date']}", 34, weight="bold")
    _text(fig, 0.03, 0.88, "What the satellite sees", 18, MUTED)
    _text(fig, 0.52, 0.88, "Crop greenness (NDVI)", 18, MUTED)
    cax = fig.add_axes([0.58, 0.085, 0.33, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=13); cb.set_ticks([0.1, 0.3, 0.5, 0.7, 0.9])
    _text(fig, 0.56, 0.095, "bare", 13, MUTED, "right"); _text(fig, 0.93, 0.095, "lush", 13, MUTED)
    _text(fig, 0.03, 0.04, f"Sentinel-2 (ESA, free) · {fr['valid_frac']:.0%} of pixels clear · grey = cloud/shadow", 14, MUTED)
    if demo:
        _text(fig, 0.5, 0.5, "DEMO - SYNTHETIC DATA", 60, "#ff4d4d", "center", "bold"); fig.texts[-1].set_alpha(0.35); fig.texts[-1].set_rotation(20)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BG); plt.close(fig)
    return out_png


def render_mask_map(fr: dict, mask: np.ndarray, area: str, mode: str, out_png: Path, demo: bool = False) -> dict:
    """Left: the satellite picture. Right: same picture with the pixels the cropland mask EXCLUDES painted red."""
    if mask.shape != fr["ndvi"].shape:
        raise ValueError(f"mask {mask.shape} and picture {fr['ndvi'].shape} are on different grids - use the same --resolution (60) for both")
    stretch = stretch_params([fr])
    base = to_display_rgb(fr["rgb"], stretch)
    over = base.copy()
    over[~mask] = 0.45 * over[~mask] + 0.55 * np.array([0.95, 0.15, 0.2])
    share = float(mask.mean())
    fig = _canvas()
    ax1 = fig.add_axes([0.03, 0.14, 0.45, 0.70]); ax2 = fig.add_axes([0.52, 0.14, 0.45, 0.70])
    ax1.imshow(base); ax1.axis("off"); ax2.imshow(over); ax2.axis("off")
    _text(fig, 0.03, 0.93, f"{pretty(area)} · which land we count", 34, weight="bold")
    _text(fig, 0.03, 0.88, f"Satellite picture · {fr['date']}", 18, MUTED)
    _text(fig, 0.52, 0.88, f"Red = left out (not regular corn-growing land) · {share:.0%} kept", 18, MUTED)
    _text(fig, 0.03, 0.06, f"Mask: USDA Cropland Data Layer ({mode}) - land where corn was grown in several of the years 2008-2021.", 14, MUTED)
    _text(fig, 0.03, 0.03, "It removes towns, forest and water; it can NOT tell this year's corn from soybeans.", 14, MUTED)
    if demo:
        _text(fig, 0.5, 0.5, "DEMO - SYNTHETIC DATA", 60, "#ff4d4d", "center", "bold"); fig.texts[-1].set_alpha(0.35); fig.texts[-1].set_rotation(20)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BG); plt.close(fig)
    return {"png": out_png, "share_kept": share}


def make_timelapse(frames: list, area: str, out_dir: Path, demo: bool = False, fps: float = 2.0) -> dict:
    """PNG sequence (1920x1080, for the video editor) + a small preview GIF."""
    from PIL import Image
    out_dir.mkdir(parents=True, exist_ok=True)
    stretch = stretch_params(frames)
    pngs = [render_frame(fr, area, out_dir / f"frame_{i:02d}.png", stretch, demo) for i, fr in enumerate(frames)]
    imgs = [Image.open(p).convert("P", palette=Image.ADAPTIVE).resize((960, 540)) for p in pngs]
    gif = out_dir / "timelapse_preview.gif"
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
    return {"frames": pngs, "gif": gif,
            "mp4_command": f'ffmpeg -framerate {fps} -i "{out_dir}/frame_%02d.png" -c:v libx264 -pix_fmt yuv420p -vf "scale=1920:1080" "{out_dir}/timelapse.mp4"'}


def _crop_to_common(arrs):
    h = min(a.shape[0] for a in arrs); w = min(a.shape[1] for a in arrs)
    return [a[:h, :w] for a in arrs]


def render_anomaly(fr: dict, baseline: list, area: str, out_png: Path, demo: bool = False) -> dict:
    """This week's NDVI minus the average of the same week in other years: brown = worse than normal."""
    ndvis = _crop_to_common([fr["ndvi"]] + [b["ndvi"] for b in baseline])
    rgb = _crop_to_common([fr["rgb"]])[0] if fr["rgb"].shape[:2] == ndvis[0].shape else fr["rgb"][: ndvis[0].shape[0], : ndvis[0].shape[1]]
    with np.errstate(all="ignore"):
        base = np.nanmean(np.stack(ndvis[1:]), axis=0)
    anom = ndvis[0] - base
    years = sorted(b["year"] for b in baseline)
    fig = _canvas()
    ax1 = fig.add_axes([0.03, 0.14, 0.45, 0.70]); ax2 = fig.add_axes([0.52, 0.14, 0.45, 0.70])
    ax1.imshow(to_display_rgb(rgb, stretch_params([fr]))); ax1.axis("off")
    im = ax2.imshow(anom, cmap=ANOM_CMAP, vmin=-0.2, vmax=0.2); ax2.axis("off")
    _text(fig, 0.03, 0.93, f"{pretty(area)} · {fr['year']} vs normal", 34, weight="bold")
    _text(fig, 0.03, 0.88, f"Satellite view · {fr['date']}", 18, MUTED)
    _text(fig, 0.52, 0.88, f"Greenness vs the {years[0]}-{years[-1]} average for this week", 18, MUTED)
    cax = fig.add_axes([0.58, 0.085, 0.33, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_visible(False); cb.ax.tick_params(colors=MUTED, labelsize=13)
    _text(fig, 0.56, 0.095, "browner", 13, MUTED, "right"); _text(fig, 0.93, 0.095, "greener", 13, MUTED)
    clear = anom[np.isfinite(anom)]                      # only pixels clear in BOTH this week and the baseline
    share = float((clear < -0.05).mean()) if clear.size else float('nan')
    _text(fig, 0.03, 0.04, f"{share:.0%} of clear pixels are noticeably less green than normal (NDVI more than 0.05 below) · grey = cloud", 14, MUTED)
    if demo:
        _text(fig, 0.5, 0.5, "DEMO - SYNTHETIC DATA", 60, "#ff4d4d", "center", "bold"); fig.texts[-1].set_alpha(0.35); fig.texts[-1].set_rotation(20)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BG); plt.close(fig)
    return {"png": out_png, "share_less_green": share}


def season_chart(year: int, ndvi: pd.DataFrame, usda: pd.DataFrame, prices: pd.DataFrame, out_png: Path, demo: bool = False) -> Path:
    """Story chart: greenness vs normal, USDA rating vs normal, corn price. Needs only the cached CSV data."""
    from .features import build_table
    t = build_table(ndvi, usda)
    cur, hist = t[t["year"] == year], t[t["year"] != year]
    sun = {int(w): d for w, d in zip(cur["week"], cur["week_ending"])}
    fig, axes = plt.subplots(3, 1, figsize=(19.2, 10.8), dpi=100, sharex=True, facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.08, hspace=0.18)
    for ax, col, label, color in [(axes[0], "ndvi", "Satellite greenness (NDVI)", "#58d36b"), (axes[1], "ge", "USDA: % of corn good/excellent", "#f2c14e")]:
        g = hist.groupby("week")[col].agg(["mean", "min", "max"]).reindex(list(sun)).dropna()
        x = [sun[w] for w in g.index]
        ax.fill_between(x, g["min"], g["max"], color="#3a3f47", alpha=0.7, label="range of other years")
        ax.plot(x, g["mean"], color="#9aa4b2", lw=2, ls="--", label="average of other years")
        c = cur.dropna(subset=[col])
        ax.plot(c["week_ending"], c[col], color=color, lw=4, marker="o", ms=7, label=str(year))
        ax.set_ylabel(label, color=FG, fontsize=15)
    p = prices[(prices.index >= cur["week_ending"].min()) & (prices.index <= cur["week_ending"].max() + pd.Timedelta(days=7))]
    axes[2].plot(p.index, p["close"], color="#6cb4ff", lw=3); axes[2].set_ylabel("Corn fund price ($)", color=FG, fontsize=15)
    for ax in axes:
        ax.set_facecolor(BG); ax.tick_params(colors=MUTED, labelsize=13); ax.grid(color="#222831", lw=1)
        for s in ax.spines.values(): s.set_color("#222831")
    axes[0].legend(loc="lower left", facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=13, ncol=3)
    fig.text(0.07, 0.95, f"{year} corn season: did the satellite see it before the USDA?", fontsize=30, color=FG, weight="bold", va="center")
    fig.text(0.07, 0.915, "Sentinel-2 NDVI · USDA weekly Crop Progress · corn fund close", fontsize=16, color=MUTED, va="center")
    if demo:
        fig.text(0.5, 0.5, "DEMO - SYNTHETIC DATA", fontsize=70, color="#ff4d4d", alpha=0.3, ha="center", va="center", rotation=20, weight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BG); plt.close(fig)
    return out_png


# ----------------------------------------------------------------------------- synthetic demo imagery (fake!)
def demo_frame(year: int, week: int, seed: int = 0, size=(520, 600)) -> dict:
    """Fake fields that green up over the season. Only for previewing the visual style/layout."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    H, W = size
    n = 80
    pts = rng.uniform(0, 1, (n, 2)) * [W, H]
    yy, xx = np.mgrid[0:H, 0:W]
    _, lab = cKDTree(pts).query(np.c_[xx.ravel(), yy.ravel()])
    lab = lab.reshape(H, W)
    is_corn = rng.random(n) < 0.55
    off = rng.normal(0, 7, n)
    vigor = rng.normal(0, 0.05, n)
    shock = np.random.default_rng(year).normal(0, 1)
    doy = week * 7 - 3
    centre = np.where(is_corn, 172, 188) + off
    green = 1 / (1 + np.exp(-(doy - centre) / 9.0))
    senes = 1 / (1 + np.exp((doy - 238 - off) / 8.0))
    peak = np.where(is_corn, 0.86, 0.80) + vigor + 0.03 * shock
    f_ndvi = 0.18 + (peak - 0.18) * green * senes
    ndvi = f_ndvi[lab]
    road = ((xx % 97) < 2) | ((yy % 131) < 2)
    town = ((xx - 430) ** 2 + (yy - 120) ** 2) < 40 ** 2
    ndvi = np.where(road | town, 0.12, ndvi) + rng.normal(0, 0.015, (H, W))
    soil = np.array([0.30, 0.22, 0.16]); leaf = np.array([0.06, 0.24, 0.07])
    mix = np.clip((ndvi - 0.15) / 0.7, 0, 1)[..., None]
    rgb = soil * (1 - mix) + leaf * mix + rng.normal(0, 0.01, (H, W, 3))
    cloud = gaussian_filter(np.random.default_rng(year * 100 + week).normal(0, 1, (H, W)), 28)
    cmask = cloud > (1.0 * cloud.std() if week % 4 else 0.3 * cloud.std())
    rgb[cmask] = 0.85
    ndvi = np.where(cmask, np.nan, ndvi)
    return {"rgb": rgb.astype("float32"), "ndvi": ndvi.astype("float32"), "valid_frac": float(np.mean(~cmask)),
            "date": str(date.fromisocalendar(year, week, 7) - timedelta(days=3)), "week": week, "year": year}