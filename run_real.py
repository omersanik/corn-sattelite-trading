"""Real-data workflow. Needs network access and API keys; run on your own machine.

  python run_real.py fetch                       # USDA ratings + yields + prices (fast), then satellite NDVI (slow)
  python run_real.py fetch --mask none           # satellite NDVI with NO cropland mask (what you may already have)
  python run_real.py test                        # Tests 1, 1b, 2, 3 on seasons <= TRAIN_END (2026 is NOT touched)
  python run_real.py test --mask none            # same, on the unmasked data
  python run_real.py compare                     # Test 1/1b side by side for every mask you have downloaded
  python run_real.py test --ndvi-version v2      # the original pre-registered data (no clear-pixel rule)
  python run_real.py holdout                     # the final exam on 2026 - run ONCE with frozen params

Masks: none | corn_freq (default) | rowcrop_freq   - see satcorn/data_cdl.py. Downloads for different masks are
cached separately, so you can keep the unmasked data and add masked data later (it never re-downloads what it has).
"""
import argparse
import pandas as pd
import satcorn.config as cfg
from satcorn.config import Params, DATA_DIR, PRICE_SYMBOL, MASKS, DEFAULT_MASK, HOLDOUT_YEAR, NDVI_VERSIONS, ndvi_path
from satcorn.pipeline import run_all, run_holdout, verdict

START_YEAR, TRAIN_END, HOLDOUT = 2016, HOLDOUT_YEAR - 1, HOLDOUT_YEAR   # USDA + prices from 2016
NDVI_START = 2018   # satellite years: both Sentinel-2 satellites operating (denser coverage)


def load(mask: str):
    f = ndvi_path(mask)
    if not f.exists():
        raise SystemExit(f"No NDVI file for mask '{mask}' ({f.name}). Run: python run_real.py fetch --mask {mask}")
    ndvi = pd.read_csv(f, parse_dates=["week_ending"])
    usda = pd.read_csv(DATA_DIR / "usda_condition.csv", parse_dates=["week_ending"])
    yields = pd.read_csv(DATA_DIR / "usda_yield.csv")
    prices = pd.read_csv(DATA_DIR / f"prices_{PRICE_SYMBOL.replace('=', '_')}.csv", index_col=0, parse_dates=True)
    return ndvi, usda, yields, prices


def show(d):
    for k, v in d.items():
        if k.startswith("_"):
            continue
        print(f"\n{k}")
        print(v if not isinstance(v, dict) else "\n".join(f"  {a}: {round(b, 3) if isinstance(b, float) else b}" for a, b in v.items()))


def train_only(ndvi, usda, yields, prices):
    cut = pd.Timestamp(f"{TRAIN_END}-12-31")
    return ndvi[ndvi.week_ending <= cut], usda[usda.week_ending <= cut], yields[yields.year <= TRAIN_END], prices[prices.index <= cut]


def compare():
    rows = []
    for m in MASKS:
        if not ndvi_path(m).exists():
            continue
        r = run_all(*train_only(*load(m)), Params(n_perm_t1=100))
        t1, t1b, t3 = r["test1_condition"], r["test1b_predictive"], r["test3_backtest"]
        rows.append({"mask": m, "n weeks": t1.get("n"), "corr vs USDA": round(t1.get("corr_oos", float("nan")), 3),
                     "skill vs baseline": round(t1.get("skill_vs_baseline", float("nan")), 3),
                     "predicts next change (r)": round(t1b.get("pearson", float("nan")), 3), "p": round(t1b.get("pearson_p", float("nan")), 4),
                     "trades": t3.get("n_trades", 0)})
    if not rows:
        raise SystemExit("No NDVI files found. Run: python run_real.py fetch")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nHigher 'corr vs USDA' and 'skill' = the satellite tracks the USDA better. Judge by the out-of-sample columns, not by hope.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "test", "compare", "holdout"])
    ap.add_argument("--mask", default=DEFAULT_MASK, choices=MASKS)
    ap.add_argument("--ndvi-version", default=cfg.NDVI_VERSION, choices=NDVI_VERSIONS,
                    help="v3 = with the clear-pixel rule (default); v2 = the original pre-registered data")
    a = ap.parse_args()
    cfg.NDVI_VERSION = a.ndvi_version
    if a.cmd == "fetch":
        from satcorn.data_ndvi import build_region_series
        from satcorn.data_usda import fetch_condition, fetch_yield
        from satcorn.data_prices import fetch_prices
        fetch_condition(START_YEAR); fetch_yield(START_YEAR); fetch_prices(start=f"{START_YEAR}-01-01")
        build_region_series(range(NDVI_START, HOLDOUT + 1), mask=a.mask)
    elif a.cmd == "test":
        res = run_all(*train_only(*load(a.mask)), Params())
        print(f"(mask: {a.mask}, NDVI data {a.ndvi_version})"); show(res); print("\nVERDICT:", verdict(res))
    elif a.cmd == "compare":
        compare()
    elif a.cmd == "holdout":
        ndvi, usda, _, prices = load(a.mask)
        print(f"(mask: {a.mask}, NDVI data {a.ndvi_version})"); show(run_holdout(ndvi, usda, prices, HOLDOUT, Params()))