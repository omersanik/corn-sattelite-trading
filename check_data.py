"""How much data did the download keep? (no internet needed)   python check_data.py
Shows per area-year: weeks with no data at all, scenes used vs skipped, and the July NDVI so you can eyeball consistency."""
import pandas as pd
from satcorn.config import ndvi_cache_dir
from satcorn.diagnostics import summarize_cache

d = summarize_cache(ndvi_cache_dir())
if d.empty:
    raise SystemExit(f"No cached downloads found in {ndvi_cache_dir()}")
pd.set_option("display.width", 160)
print(d.to_string(index=False))
used, skipped = d["scenes_used"].sum(), d["scenes_skipped"].sum()
print(f"\nTOTAL: {used} scenes used, {skipped} skipped ({100 * skipped / max(used + skipped, 1):.0f}% skipped); "
      f"{int(d['weeks_no_data'].sum())} of {int(d['weeks'].sum())} area-weeks have NO data")
print("\nJuly NDVI by year (mean over areas) - should be smooth, no step:")
print(d.groupby("year")["july_ndvi"].mean().round(3).to_string())