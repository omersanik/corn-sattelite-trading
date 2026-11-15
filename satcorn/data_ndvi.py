"""Weekly regional NDVI from free Sentinel-2 L2A imagery (Microsoft Planetary Computer STAC), optionally masked
to cropland (see data_cdl.py).

RADIOMETRIC CORRECTION (important, found the hard way): Planetary Computer Sentinel-2 items carry no raster:bands
metadata and keep a +1000 digital-number offset for products with processing baseline >= 04.00 (from 2022-01-25).
Nothing applies it automatically, so NDVI computed from raw numbers is biased low for 2022+ scenes but correct before
2022 - a fake break in the time series. We convert every item to reflectance (DN * 0.0001, minus 0.1 when the
item's baseline >= 04.00) before computing NDVI. Output files carry a "v2" name so pre-fix data is never reused.

CLOUD LEAK (v3): the scene classification (SCL) misses cloud edges. A mostly-cloudy scene can leave a few 'clear' pixels
that are really cloud (NDVI ~0.1) - Illinois 2026-07-28 read 0.31 between 0.84 and 0.81. v3 keeps a scene only if at
least MIN_CLEAR_SHARE of the land it actually imaged (inside the mask) is clear. Partial coverage (tile edges) is not
penalised, only cloud/shadow. Each scene's numbers are saved next to the weekly cache (*_scenes.csv).

!! The live loading (per-item loads, mask, correction) is NOT tested against the live service (no network in the
!! build sandbox); the maths, the offset rule, the day aggregation and the caching are unit-tested.

Look-ahead rule: the composite for week_ending S only uses imagery acquired up to S - NDVI_LATENCY_DAYS.
"""
from __future__ import annotations
from datetime import date, timedelta
import warnings
import numpy as np
import pandas as pd

from . import config as _cfg
from .config import (AOIS, SEASON_WEEKS, NDVI_LATENCY_DAYS, DATA_DIR, MIN_VALID_PIXELS, HOLDOUT_YEAR, ndvi_path, ndvi_by_area_path)
from .data_cdl import load_cdl_mask

SCALE = 1e-4
OFFSET_START = date(2022, 1, 25)   # processing baseline 04.00 went live

try:
    from rasterio.errors import NotGeoreferencedWarning
except ImportError:                                   # rasterio not installed (e.g. bare test environment)
    class NotGeoreferencedWarning(UserWarning):
        pass

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
VALID_SCL = (4, 5)   # 4 = vegetation, 5 = bare soil. Everything else (cloud, shadow, snow, water, no data) is masked.


def utm_epsg(bbox) -> int:
    lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def masked_scene_means(red, nir, scl, mask=None, min_px: int = MIN_VALID_PIXELS):
    """red/nir/scl: (time, y, x) arrays; mask: (y, x) bool or None. -> (mean NDVI per scene, valid pixel count per scene).
    A scene with fewer than min_px clear (and masked-in) pixels gets NaN instead of a noisy mean."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
    valid = np.isin(scl, VALID_SCL)
    if mask is not None:
        valid = valid & mask[None, :, :]
    means, counts = [], []
    for n, v in zip(ndvi, valid):
        k = int(v.sum())
        counts.append(k)
        means.append(float(np.nanmean(n[v])) if k >= min_px else np.nan)
    return np.array(means), np.array(counts)


def scene_clear_share(scl, mask=None) -> tuple[float, int, int]:
    """-> (clear share, clear pixels, imaged pixels). Imaged = SCL != 0 (inside the mask); clear = SCL in VALID_SCL.
    Pixels outside the satellite's footprint (SCL 0) do not count, so a clear scene that covers only part of the box passes."""
    scl = np.asarray(scl)
    imaged = scl != 0
    if mask is not None:
        imaged = imaged & mask
    n_img = int(imaged.sum())
    n_clear = int((np.isin(scl, VALID_SCL) & imaged).sum())
    return (n_clear / n_img if n_img else 0.0), n_clear, n_img


def keep_scene(clear_share: float, min_share: float | None = None) -> bool:
    """v3 rule. With NDVI_VERSION 'v2' every scene is kept (the original behaviour)."""
    if _cfg.NDVI_VERSION == "v2":
        return True
    return clear_share >= (_cfg.MIN_CLEAR_SHARE if min_share is None else min_share)


def reflectance_offset(baseline, acquired: date) -> float:
    """-0.1 for products with processing baseline >= 04.00, else 0. Falls back to the acquisition date if the item
    has no baseline property."""
    try:
        return -0.1 if float(str(baseline)) >= 4.0 else 0.0
    except (TypeError, ValueError):
        return -0.1 if acquired >= OFFSET_START else 0.0


def to_reflectance(dn, offset: float):
    """Raw digital numbers -> surface reflectance. Negative values are clipped to 0 (DN 0 = no data stays 0)."""
    return np.clip(np.asarray(dn).astype("float32") * SCALE + offset, 0.0, None)


def item_reflectance(item, bbox, epsg: int, resolution: int, bands=("B04", "B08")):
    """Load ONE item (so its own processing baseline decides the offset) -> ({band: reflectance (y,x)}, scl (y,x)).

    Each band is loaded in its OWN odc-stac call. Loading B04+B08+SCL in a single call made rasterio emit a spurious
    "no geotransform" warning for ~40% of scenes (verified with check_scenes.py: the same scenes, loaded band by band,
    never warned and matched clean scenes pixel-for-pixel). With STRICT_GEOREF on, a band that DOES warn is still
    turned into an error so the caller skips the scene instead of averaging a misplaced raster."""
    import warnings
    import odc.stac

    def one(band):
        with warnings.catch_warnings():
            warnings.simplefilter("error" if _cfg.STRICT_GEOREF else "ignore", NotGeoreferencedWarning)
            ds = odc.stac.load([item], bands=[band], bbox=bbox, crs=f"EPSG:{epsg}", resolution=resolution, chunks={}).compute()
        return ds[band].isel(time=0).values

    off = reflectance_offset(item.properties.get("s2:processing_baseline"), item.datetime.date())
    refl = {b: to_reflectance(one(b), off) for b in bands}
    return refl, one("SCL")


def aggregate_days(records, min_px: int = MIN_VALID_PIXELS):
    """records: [(day, mean_ndvi, n_pixels)] one per image (tiles of the same day are combined, weighted by pixels).
    -> (median NDVI over usable days, number of usable days, median pixels per usable day)."""
    per_day = {}
    for day, mean, k in records:
        if k >= 1 and not np.isnan(mean):
            s_, c_ = per_day.get(day, (0.0, 0))
            per_day[day] = (s_ + mean * k, c_ + k)
    good = [(s_ / c_, c_) for s_, c_ in per_day.values() if c_ >= min_px]
    if not good:
        return np.nan, 0, 0
    return float(np.median([g[0] for g in good])), len(good), int(np.median([g[1] for g in good]))


def weekly_ndvi_for_bbox(bbox, year: int, weeks=SEASON_WEEKS, resolution: int = 60, max_cloud: int = 60,
                         mask: str = "none", area: str = "area", scene_log: list | None = None) -> pd.DataFrame:
    import planetary_computer
    import pystac_client

    epsg = utm_epsg(bbox)
    crop = load_cdl_mask(area, bbox, mask, resolution, epsg)
    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    rows = []
    for w in weeks:
        wk_end = date.fromisocalendar(year, w, 7)
        end = wk_end - timedelta(days=NDVI_LATENCY_DAYS)
        start = end - timedelta(days=6)
        items = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
                               query={"eo:cloud_cover": {"lt": max_cloud}}).item_collection()
        records, skipped, cloudy = [], 0, 0
        for it in items:
            try:
                refl, scl = item_reflectance(it, bbox, epsg, resolution)
            except NotGeoreferencedWarning:
                skipped += 1
                print(f"  skipped scene {it.id}: a band has no georeferencing", flush=True)
                continue
            if crop is not None and crop.shape != scl.shape:
                raise RuntimeError(f"Mask grid {crop.shape} != image grid {scl.shape}. Delete data/cdl/ and retry.")
            m, c = masked_scene_means(refl["B04"][None], refl["B08"][None], scl[None], crop, min_px=1)
            share, _, n_img = scene_clear_share(scl, crop)
            kept = keep_scene(share)
            if scene_log is not None:
                scene_log.append({"week_ending": wk_end.isoformat(), "scene": it.id, "date": it.datetime.date().isoformat(),
                                  "ndvi": float(m[0]), "clear_px": int(c[0]), "imaged_px": n_img, "clear_share": round(share, 4), "kept": kept})
            if not kept:
                cloudy += 1
                continue
            records.append((it.datetime.date(), float(m[0]), int(c[0])))
        ndvi, n_scenes, n_px = aggregate_days(records)
        rows.append((pd.Timestamp(wk_end), ndvi, n_scenes, n_px, skipped, cloudy))
    return pd.DataFrame(rows, columns=["week_ending", "ndvi", "n_scenes", "n_px", "n_skipped", "n_cloudy"])


def sanity_check(df: pd.DataFrame) -> None:
    v = df["ndvi"].dropna()
    if v.empty:
        warnings.warn("No NDVI values at all - check the date range, bbox, cloud filter and mask.")
        return
    if v.min() < -0.1 or v.max() > 1.0:
        warnings.warn(f"NDVI outside [-0.1, 1.0] ({v.min():.2f}..{v.max():.2f}) - probably a scale/offset problem.")
    peak = df.loc[df["week_ending"].dt.month.isin([7, 8]), "ndvi"].mean()
    if not np.isnan(peak) and peak < 0.4:
        warnings.warn(f"Mid-summer NDVI is only {peak:.2f}; expected well above 0.5 over crops. Check the mask/scaling.")


def balanced_regional_mean(wide: pd.DataFrame, fit_before_year: int | None = None, iters: int = 30) -> pd.Series:
    """Regional NDVI = average over areas AFTER removing each area's typical level for that week of the season.

    Why: the areas sit at different levels (e.g. Illinois ~0.05 below Iowa in some weeks). A plain mean over the areas that happen to
    have data makes the regional number JUMP whenever one area is cloud-covered (~1 week in 4 here) - noise as big as the signal.
    Model: x[area, t] = mu[t] + offset[area, ISO week], fitted by alternating averages on the available cells. The offsets only
    use years < fit_before_year (default: none excluded) so the untouched holdout season never influences them.
    Interannual differences are NOT touched: offsets are constant across years."""
    import warnings
    d = wide.copy()
    d.index = pd.to_datetime(d.index)
    iso = d.index.isocalendar()
    year, week = iso["year"].to_numpy(), iso["week"].to_numpy()
    fit = np.ones(len(d), bool) if fit_before_year is None else (year < fit_before_year)
    X = d.to_numpy(float)
    off = np.zeros((54, X.shape[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows/columns are expected
        for _ in range(iters):
            mu = np.nanmean(X - off[week], axis=1)
            resid = X - mu[:, None]
            for w in np.unique(week):
                rows = fit & (week == w)
                if rows.any():
                    m = np.nanmean(resid[rows], axis=0)
                    off[w] = np.where(np.isnan(m), 0.0, m)
                    off[w] -= off[w].mean()                       # offsets sum to zero within a week -> mu stays on the average-area scale
        out = np.nanmean(X - off[week], axis=1)
    return pd.Series(out, index=d.index, name="ndvi")


def build_region_series(years, aois=AOIS, cache: bool = True, retries: int = 3, mask: str = "none",
                        fit_before_year: int | None = HOLDOUT_YEAR) -> pd.DataFrame:
    """Equal-weight mean across AOIs. RESUMABLE: every (mask, area, year) is saved to data/ndvi_cache/ as soon as it
    finishes, so an interruption loses at most one area-year. Re-run the same command to continue.
    (v2 = reflectance-corrected; pre-fix downloads in data/ndvi_cache/ are intentionally ignored.)"""
    import time
    years = list(years)
    cache_dir = _cfg.ndvi_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    total, done, t0 = len(aois) * len(years), 0, time.time()
    parts = []
    for y in years:
        cols = []
        for name, bbox in aois.items():
            f = cache_dir / (f"{name}_{y}.csv" if mask == "none" else f"{mask}_{name}_{y}.csv")
            done += 1
            if f.exists():
                df = pd.read_csv(f, parse_dates=["week_ending"])
                print(f"[{done}/{total}] {name} {y} ({mask}): cached", flush=True)
            else:
                for attempt in range(1, retries + 1):
                    try:
                        log = []
                        df = weekly_ndvi_for_bbox(bbox, y, mask=mask, area=name, scene_log=log)
                        break
                    except Exception as e:      # network hiccups happen; retry, then give up loudly
                        print(f"  {name} {y} attempt {attempt}/{retries} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
                        if attempt == retries:
                            raise
                        time.sleep(5 * attempt)
                pd.DataFrame(log).to_csv(f.with_name(f.stem + "_scenes.csv"), index=False)   # per-scene details (written first)
                df.to_csv(f, index=False)
                print(f"[{done}/{total}] {name} {y} ({mask}): done ({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
            cols.append(df.set_index("week_ending")["ndvi"].rename(name))
        parts.append(pd.concat(cols, axis=1))
    wide = pd.concat(parts).sort_index()
    out = balanced_regional_mean(wide, fit_before_year).rename("ndvi").reset_index().rename(columns={"index": "week_ending"})
    out["ndvi_naive"] = wide.mean(axis=1).to_numpy()              # plain mean of the available areas, kept for comparison
    sanity_check(out)
    if cache:
        DATA_DIR.mkdir(exist_ok=True)
        wide.to_csv(ndvi_by_area_path(mask))
        out.to_csv(ndvi_path(mask), index=False)
    return out