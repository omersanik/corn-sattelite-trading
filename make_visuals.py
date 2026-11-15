"""Make video-ready pictures. Add --demo to preview the style on SYNTHETIC imagery (no network, watermarked).

  python make_visuals.py frame     --area iowa_central --year 2025 --week 30     # one RGB + NDVI picture
  python make_visuals.py timelapse --area iowa_central --year 2025               # whole season: PNG frames + GIF
  python make_visuals.py anomaly   --area iowa_central --year 2026 --week 30 --baseline 2020-2025   # vs normal
  python make_visuals.py chart     --year 2026                                   # NDVI vs USDA vs price (needs fetched CSVs)
  python make_visuals.py mask      --area iowa_central --year 2025 --week 30     # which land the cropland mask keeps (red = left out)

Output goes to outputs/visuals/. Real imagery downloads are cached in data/imagery/.
"""
import argparse
import pandas as pd
from satcorn.config import AOIS, DATA_DIR, PRICE_SYMBOL, SEASON_WEEKS, MASKS, DEFAULT_MASK
from satcorn import visuals as V


def get_frame(area, year, week, demo, resolution):
    if demo:
        return V.demo_frame(year, week, seed=7)
    fr = V.fetch_week_frame(area, AOIS[area], year, week, resolution=resolution)
    if fr is None:
        print(f"  no usable scene for {area} {year} week {week} (clouds?)")
    return fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["frame", "timelapse", "anomaly", "chart", "mask"])
    ap.add_argument("--area", default="iowa_central", choices=list(AOIS))
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--week", type=int, default=30, help="ISO week (23-35 = June-August)")
    ap.add_argument("--baseline", default="2020-2025", help="years for 'normal', e.g. 2020-2025")
    ap.add_argument("--resolution", type=int, default=40, help="metres per pixel (40 fast, 20 sharp)")
    ap.add_argument("--mask", default=DEFAULT_MASK, choices=[m for m in MASKS if m != "none"], help="cropland mask for the `mask` command")
    ap.add_argument("--demo", action="store_true", help="synthetic demo imagery/data, watermarked")
    a = ap.parse_args()
    tag = "_DEMO" if a.demo else ""

    if a.cmd == "frame":
        fr = get_frame(a.area, a.year, a.week, a.demo, a.resolution)
        if fr:
            print("saved", V.render_frame(fr, a.area, V.VIS_DIR / f"{a.area}_{a.year}_w{a.week}{tag}.png", demo=a.demo))

    elif a.cmd == "timelapse":
        frames = []
        for w in SEASON_WEEKS:
            fr = get_frame(a.area, a.year, w, a.demo, a.resolution)
            if fr and fr["valid_frac"] >= 0.35:       # skip mostly-cloudy weeks
                frames.append(fr)
            elif fr:
                print(f"  week {w}: only {fr['valid_frac']:.0%} clear, skipped")
        out = V.make_timelapse(frames, a.area, V.VIS_DIR / f"timelapse_{a.area}_{a.year}{tag}", demo=a.demo)
        print(f"{len(frames)} frames ->", out["gif"])
        print("MP4 for YouTube (needs ffmpeg: brew install ffmpeg):\n ", out["mp4_command"])

    elif a.cmd == "anomaly":
        y0, y1 = (int(x) for x in a.baseline.split("-"))
        fr = get_frame(a.area, a.year, a.week, a.demo, a.resolution)
        base = [b for y in range(y0, y1 + 1) if y != a.year and (b := get_frame(a.area, y, a.week, a.demo, a.resolution))]
        if fr and base:
            r = V.render_anomaly(fr, base, a.area, V.VIS_DIR / f"anomaly_{a.area}_{a.year}_w{a.week}{tag}.png", demo=a.demo)
            print("saved", r["png"], f"| {r['share_less_green']:.0%} of clear pixels less green than normal")

    elif a.cmd == "mask":
        res = 60                                   # the mask and the picture must be on the same grid
        fr = get_frame(a.area, a.year, a.week, a.demo, res)
        if fr:
            if a.demo:
                import numpy as np
                mask = ~(np.isfinite(fr["ndvi"]) & (fr["ndvi"] < 0.3))
            else:
                from satcorn.data_cdl import load_cdl_mask
                from satcorn.data_ndvi import utm_epsg
                mask = load_cdl_mask(a.area, AOIS[a.area], a.mask, res, utm_epsg(AOIS[a.area]))
            r = V.render_mask_map(fr, mask, a.area, a.mask, V.VIS_DIR / f"mask_{a.area}_{a.year}_w{a.week}{tag}.png", demo=a.demo)
            print("saved", r["png"], f"| {r['share_kept']:.0%} of pixels kept")

    elif a.cmd == "chart":
        if a.demo:
            from satcorn.synthetic import make_synthetic
            ndvi, usda, _, prices = make_synthetic(n_seasons=12, start_year=2015, edge=1.0, seed=7)
        else:
            ndvi = pd.read_csv(DATA_DIR / "ndvi_weekly.csv", parse_dates=["week_ending"])
            usda = pd.read_csv(DATA_DIR / "usda_condition.csv", parse_dates=["week_ending"])
            prices = pd.read_csv(DATA_DIR / f"prices_{PRICE_SYMBOL.replace('=', '_')}.csv", index_col=0, parse_dates=True)
        print("saved", V.season_chart(a.year, ndvi, usda, prices, V.VIS_DIR / f"season_chart_{a.year}{tag}.png", demo=a.demo))


if __name__ == "__main__":
    main()