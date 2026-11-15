"""Is the 'no georeferencing' warning real? Needs internet; prints no keys.   python check_scenes.py
For central Iowa, July 2022: for each scene, which band triggers the warning, and - the real test - does that scene's NDVI
map line up pixel-for-pixel with a scene that has NO warning? Correctly placed scenes correlate strongly (r ~ 0.7-0.95)
even on different days; a misplaced scene would not (r near 0)."""
import warnings
import numpy as np
import planetary_computer, pystac_client, odc.stac
from rasterio.errors import NotGeoreferencedWarning
from satcorn.config import AOIS
from satcorn.data_ndvi import STAC_URL, utm_epsg, reflectance_offset, to_reflectance, VALID_SCL
from satcorn.diagnostics import valid_pair_correlation

bbox, res = AOIS["iowa_central"], 60
epsg = utm_epsg(bbox)
cat = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)
items = list(cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime="2022-07-10/2022-08-07",
                        query={"eo:cloud_cover": {"lt": 60}}).item_collection())
print(f"{len(items)} scenes. Loading each band separately (a couple of minutes)...")


def load(item, band):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", NotGeoreferencedWarning)
        ds = odc.stac.load([item], bands=[band], bbox=bbox, crs=f"EPSG:{epsg}", resolution=res, chunks={}).compute()
    return ds[band].isel(time=0).values, any(issubclass(x.category, NotGeoreferencedWarning) for x in w)


rows = []
for it in items:
    out, warned = {}, []
    for b in ("B04", "B08", "SCL"):
        out[b], flag = load(it, b)
        if flag:
            warned.append(b)
    off = reflectance_offset(it.properties.get("s2:processing_baseline"), it.datetime.date())
    red, nir = to_reflectance(out["B04"], off), to_reflectance(out["B08"], off)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(np.isin(out["SCL"], VALID_SCL), (nir - red) / (nir + red), np.nan)
    rows.append({"id": it.id[:44], "date": it.datetime.date().isoformat(), "warns_on": ",".join(warned) or "-",
                 "valid_px": int(np.isfinite(ndvi).sum()), "mean_ndvi": float(np.nanmean(ndvi)) if np.isfinite(ndvi).any() else np.nan, "ndvi": ndvi})

clean = [r for r in rows if r["warns_on"] == "-" and r["valid_px"] > 20000]
ref = max(clean, key=lambda r: r["valid_px"]) if clean else None
print(f"\nreference scene (no warning): {ref['id'] if ref else 'NONE FOUND'}\n")
print(f"{'date':10s} {'warns_on':10s} {'valid_px':>9s} {'mean_ndvi':>9s} {'r_vs_ref':>9s}  id")
for r in rows:
    corr = valid_pair_correlation(r["ndvi"], ref["ndvi"])[0] if ref and r is not ref else float("nan")
    print(f"{r['date']:10s} {r['warns_on']:10s} {r['valid_px']:9d} {r['mean_ndvi']:9.3f} {corr:9.2f}  {r['id']}")
print("\nRead it: if scenes that warn have r_vs_ref similar to scenes that don't, the warning is harmless -> set STRICT_GEOREF = False in satcorn/config.py.")
print("If warned scenes have r near 0 (or NaN with many pixels), they ARE misplaced -> keep STRICT_GEOREF = True.")