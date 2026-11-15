"""Helpers for the data-quality checks (check_data.py, check_scenes.py)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def valid_pair_correlation(a, b, min_px: int = 5000):
    """Pixel-by-pixel correlation of two NDVI maps over pixels valid in both. Two correctly georeferenced scenes of the
    same area (even on different days) correlate strongly; a misplaced one does not. -> (r, n_pixels) or (nan, n)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("nan"), 0
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < min_px or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan"), n
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), n


def summarize_cache(cache_dir: Path) -> pd.DataFrame:
    """One row per cached (mask, area, year): weeks with data, scenes used vs skipped, July mean NDVI."""
    rows = []
    for f in sorted(Path(cache_dir).glob("*.csv")):
        if f.stem.endswith("_scenes"):                      # v3 per-scene logs
            continue
        df = pd.read_csv(f, parse_dates=["week_ending"])
        stem = f.stem
        year = int(stem.rsplit("_", 1)[1])
        head = stem.rsplit("_", 1)[0]
        mask = "none"
        for m in ("corn_freq", "rowcrop_freq"):
            if head.startswith(m + "_"):
                mask, head = m, head[len(m) + 1:]
        wk = df["week_ending"].dt.isocalendar().week.astype(int)
        july = df.loc[wk.between(28, 31), "ndvi"]
        used = int(df["n_scenes"].sum())
        skipped = int(df["n_skipped"].sum()) if "n_skipped" in df else 0
        cloudy = int(df["n_cloudy"].sum()) if "n_cloudy" in df else 0
        rows.append({"mask": mask, "area": head, "year": year, "weeks": len(df), "weeks_no_data": int(df["ndvi"].isna().sum()),
                     "scenes_used": used, "scenes_skipped": skipped, "scenes_too_cloudy": cloudy,
                     "pct_skipped": round(100 * skipped / (used + skipped), 0) if used + skipped else float("nan"),
                     "july_ndvi": round(float(july.mean()), 3) if july.notna().any() else float("nan")})
    return pd.DataFrame(rows)