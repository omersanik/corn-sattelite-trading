from __future__ import annotations
"""Central settings. Decide these BEFORE looking at the test season (2026) and don't change them after."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Minimal .env loader (no extra package). Lines like KEY=value or export KEY="value".
    Real environment variables win over the file."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
OUT_DIR = ROOT / "outputs"

# Example areas of interest (lon_min, lat_min, lon_max, lat_max). REPLACE with real county boxes
# and add a cropland mask (USDA Cropland Data Layer) so you only average corn pixels.
AOIS = {
    "iowa_central": (-93.9, 41.8, -93.2, 42.3),
    "illinois_central": (-88.6, 40.0, -88.0, 40.5),
    "nebraska_east": (-97.7, 40.7, -97.1, 41.2),
}

SEASON_WEEKS = range(23, 36)     # ISO weeks ~ June-August (the window we trade)
NDVI_LATENCY_DAYS = 2            # imagery must be this old before we may use it (no look-ahead)
PRICE_SYMBOL = "CORN"            # ETF for Alpaca paper trading; "ZC=F" for continuous corn futures (roll gaps!)


@dataclass(frozen=True)
class Params:
    theta: float = 3.0           # min gap (rating points) between satellite-implied and last published rating
    hold_days: int = 1           # trading days to hold (1 = Monday close -> Tuesday close)
    cost_bps: float = 10.0       # round-trip cost assumption, basis points
    min_train_seasons: int = 4   # seasons needed before the model may produce out-of-sample predictions
    allow_short: bool = True
    n_perm: int = 5000
    n_perm_t1: int = 300         # permutations for the Test 1 null distribution
    seed: int = 42


# --- cropland masks (see satcorn/data_cdl.py) ---
MASKS = ("none", "corn_freq", "rowcrop_freq")
DEFAULT_MASK = "corn_freq"
MIN_VALID_PIXELS = 200          # a weekly scene needs at least this many clear, masked pixels or it is ignored


# NDVI data versions. v2 = the pre-registered original (reflectance fix, no cloud-share rule).
# v3 = v2 + MIN_CLEAR_SHARE (decided 2026-11-13, before seeing any v3 result; see README log 15).
NDVI_VERSIONS = ("v2", "v3")
NDVI_VERSION = "v3"
MIN_CLEAR_SHARE = 0.5           # v3: a scene counts only if >= 50% of the (masked) land it actually imaged is clear (SCL 4/5)


def ndvi_path(mask: str = "none", version: str | None = None) -> Path:
    v = version or NDVI_VERSION
    return DATA_DIR / (f"ndvi_{v}_weekly.csv" if mask == "none" else f"ndvi_{v}_weekly_{mask}.csv")


def ndvi_by_area_path(mask: str = "none", version: str | None = None) -> Path:
    v = version or NDVI_VERSION
    return DATA_DIR / (f"ndvi_{v}_by_area.csv" if mask == "none" else f"ndvi_{v}_by_area_{mask}.csv")


def ndvi_cache_dir(version: str | None = None) -> Path:
    return DATA_DIR / f"ndvi_cache_{version or NDVI_VERSION}"


# True: skip any Sentinel-2 scene that triggers rasterio's "no geotransform" warning (safe but may discard good scenes).
# False: ignore that warning (use if `python check_scenes.py` shows the flagged scenes are NOT misplaced).
STRICT_GEOREF = True


# The untouched final-exam season. Anything "fitted" on the whole dataset (e.g. the area-balancing offsets) uses years BEFORE this only.
HOLDOUT_YEAR = 2026