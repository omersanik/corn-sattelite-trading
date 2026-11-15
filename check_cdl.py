"""Diagnostic for the cropland mask. Run:  python check_cdl.py   (needs internet; prints no keys)
Shows, per layer type, whether the Cropland Data Layer rasters covering the first area are properly georeferenced."""
import collections
import planetary_computer, pystac_client, rasterio
from satcorn.config import AOIS

bbox = AOIS["iowa_central"]
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
items = list(cat.search(collections=["usda-cdl"], bbox=bbox).item_collection())
by_type = collections.defaultdict(list)
for it in items:
    by_type[it.properties.get("usda_cdl:type", "?")].append(it)
print(f"{len(items)} CDL items cover {bbox}: " + ", ".join(f"{k}={len(v)}" for k, v in by_type.items()))
for t, its in by_type.items():
    for it in its[:2]:                                   # two examples per type
        for key, asset in it.assets.items():
            if key in ("tilejson", "rendered_preview", "thumbnail"):
                continue
            try:
                with rasterio.open(asset.href) as ds:
                    ok = ds.transform != rasterio.Affine.identity()
                    print(f"{t:10s} {it.id[:38]:38s} asset={key:10s} crs={ds.crs} georeferenced={ok} shape={ds.shape} dtype={ds.dtypes[0]}")
            except Exception as e:
                print(f"{t:10s} {it.id[:38]:38s} asset={key:10s} could not open: {type(e).__name__}")