"""Cropland masks from the USDA Cropland Data Layer (CDL) on Microsoft Planetary Computer.

IMPORTANT (checked against the live catalog metadata): the 'usda-cdl' collection there only runs 2008-2021, so we
cannot use "last year's CDL" for recent seasons. Instead we use its CROP FREQUENCY layers (how many of the 14 years
2008-2021 each 30 m pixel was corn / soybeans) to build a STATIC mask of land where corn is regularly grown.

- Static => the identical rule works in the backtest AND live in 2027, and is robust to corn-soy rotation.
- For seasons 2022+ it only uses past information. For 2018-2021 it uses crop LOCATIONS from a window that includes
  those years (no yield or crop-condition information) - mild, but say so on camera.

Two ways to build the same masks (CDL_SOURCE below, default "auto" = try 1, fall back to 2 with a printed notice):
  1. frequency       the collection's crop-frequency layers (how many of 14 years, 2008-2021, each pixel was corn/soy)
  2. cropland_years  the yearly crop maps 2016-2021 (checked: georeferenced), counted ourselves (corn/soy in N of 6 years)
Modes:  none           no mask (everything the satellite sees)
        corn_freq      corn planted in >= MIN_CORN_YEARS of the 14 years
        rowcrop_freq   corn + soybeans planted in >= MIN_ROWCROP_YEARS of the 14 years

!! load_cdl_mask() is NOT tested against the live service (no network in the build sandbox). The pure logic
!! (mask_from_frequency) is tested. Asset names (corn, soybeans) and the 'usda_cdl:type' property come from the
!! collection metadata; if the catalog layout changes you will get a clear error.
"""
from __future__ import annotations
import numpy as np

from .config import DATA_DIR

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
MIN_CORN_YEARS = 3
MIN_ROWCROP_YEARS = 8
NODATA = 255
CDL_SOURCE = "auto"                      # "auto" | "frequency" | "cropland_years"
CROPLAND_YEARS = range(2016, 2022)       # yearly maps available on Planetary Computer (collection ends 2021)
CORN, SOY = 1, 5                         # CDL class codes
MIN_CORN_YEARS_6 = 2                     # corn in >= 2 of the 6 years
MIN_ROWCROP_YEARS_6 = 4                  # corn+soy in >= 4 of the 6 years


def mask_from_frequency(corn, soy, mode: str) -> np.ndarray:
    c = np.asarray(corn).astype("int32")
    s = np.asarray(soy).astype("int32")
    c = np.where(c == NODATA, 0, c)
    s = np.where(s == NODATA, 0, s)
    if mode == "corn_freq":
        return c >= MIN_CORN_YEARS
    if mode == "rowcrop_freq":
        return (c + s) >= MIN_ROWCROP_YEARS
    raise ValueError(f"unknown mask mode: {mode!r}")


def mask_from_cropland_years(stack, mode: str) -> np.ndarray:
    """stack: (n_years, y, x) CDL class codes (0 = no data). Count corn / soy years ourselves."""
    stack = np.asarray(stack)
    corn = (stack == CORN).sum(axis=0)
    soy = (stack == SOY).sum(axis=0)
    if mode == "corn_freq":
        return corn >= MIN_CORN_YEARS_6
    if mode == "rowcrop_freq":
        return (corn + soy) >= MIN_ROWCROP_YEARS_6
    raise ValueError(f"unknown mask mode: {mode!r}")


def _check(mask: np.ndarray, area: str, mode: str, source: str) -> np.ndarray:
    frac = float(mask.mean())
    if frac > 0.995 or frac < 0.01:
        raise RuntimeError(f"CDL mask ({source}) looks degenerate ({frac:.1%} of pixels selected) - not used. Run `python check_cdl.py`.")
    print(f"  mask '{mode}' for {area} [{source}]: {frac:.0%} of pixels selected", flush=True)
    return mask


def _load_frequency(bbox, mode, resolution, epsg, area):
    import warnings
    import planetary_computer, pystac_client, odc.stac
    from rasterio.errors import NotGeoreferencedWarning
    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = [it for it in cat.search(collections=["usda-cdl"], bbox=bbox).item_collection()
             if it.properties.get("usda_cdl:type") == "frequency" and "corn" in it.assets and "soybeans" in it.assets]
    if not items:
        raise RuntimeError("No CDL 'frequency' items with corn+soybeans assets found for this area.")
    with warnings.catch_warnings():
        # A raster without a geotransform would be reprojected to the wrong place and give a garbage mask: fail loudly.
        warnings.simplefilter("error", NotGeoreferencedWarning)
        ds = odc.stac.load(items, bands=["corn", "soybeans"], bbox=bbox, crs=f"EPSG:{epsg}", resolution=resolution,
                           resampling="nearest", chunks={}).compute()
    if "time" in ds.dims:
        ds = ds.isel(time=0)
    return _check(mask_from_frequency(ds["corn"].values, ds["soybeans"].values, mode), area, mode, "frequency")


def _year_of(item) -> int:
    try:
        return int(item.id.split("_")[1])
    except (IndexError, ValueError):
        return item.datetime.year


def _load_cropland_years(bbox, mode, resolution, epsg, area):
    import warnings
    import planetary_computer, pystac_client, odc.stac
    from rasterio.errors import NotGeoreferencedWarning
    cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
    items = [it for it in cat.search(collections=["usda-cdl"], bbox=bbox).item_collection()
             if it.properties.get("usda_cdl:type") == "cropland" and "cropland" in it.assets]
    layers = []
    for y in CROPLAND_YEARS:
        its = [it for it in items if _year_of(it) == y]
        if not its:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", NotGeoreferencedWarning)
            ds = odc.stac.load(its, bands=["cropland"], bbox=bbox, crs=f"EPSG:{epsg}", resolution=resolution,
                               resampling="nearest", chunks={}).compute()
        arr = ds["cropland"].isel(time=0).values
        for t in range(1, ds.sizes.get("time", 1)):           # tiles with different timestamps: first non-empty pixel wins
            arr = np.where(arr == 0, ds["cropland"].isel(time=t).values, arr)
        layers.append(arr)
    if len(layers) < 3:
        raise RuntimeError(f"Only {len(layers)} yearly CDL maps found for this area (need >= 3).")
    return _check(mask_from_cropland_years(np.stack(layers), mode), area, mode, f"cropland_years x{len(layers)}")


def load_cdl_mask(area: str, bbox, mode: str, resolution: int, epsg: int, cache: bool = True, source: str | None = None):
    """Boolean (y, x) mask on the SAME grid (bbox, crs, resolution) as the Sentinel-2 loads, or None for mode 'none'."""
    if mode == "none":
        return None
    source = source or CDL_SOURCE
    f = DATA_DIR / "cdl" / f"{area}_{mode}_{source}_r{resolution}.npy"
    if cache and f.exists():
        return np.load(f)
    if source == "frequency":
        mask = _load_frequency(bbox, mode, resolution, epsg, area)
    elif source == "cropland_years":
        mask = _load_cropland_years(bbox, mode, resolution, epsg, area)
    else:   # auto
        try:
            mask = _load_frequency(bbox, mode, resolution, epsg, area)
        except Exception as e:
            print(f"  frequency layers unusable ({type(e).__name__}: {str(e)[:90]}) -> using yearly crop maps instead", flush=True)
            mask = _load_cropland_years(bbox, mode, resolution, epsg, area)
    if cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, mask)
    return mask