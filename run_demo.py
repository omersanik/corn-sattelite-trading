"""End-to-end demo on SYNTHETIC data (no network). Shows what the three tests and the charts look like.
Change EDGE to 0.0 to see the honest 'nothing there' outcome."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from satcorn.config import Params, OUT_DIR
from satcorn.synthetic import make_synthetic
from satcorn.pipeline import run_all, run_holdout, verdict

EDGE = 1.0
ndvi, usda, yields, prices = make_synthetic(n_seasons=12, edge=EDGE, seed=7)
res = run_all(ndvi, usda, yields, prices, Params())
for k in ["test1_condition", "test1b_predictive", "test2_yield", "test3_backtest"]:
    print(f"\n{k}")
    for a, b in res[k].items():
        print(f"  {a}: {round(b, 3) if isinstance(b, float) else b}")
print("\nVERDICT:", verdict(res))

OUT_DIR.mkdir(exist_ok=True)
t, tr = res["_table"].dropna(subset=["implied", "ge"]), res["_trades"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].scatter(t["implied"], t["ge"], s=12, alpha=.6)
ax[0].plot([50, 80], [50, 80], "k--", lw=1)
ax[0].set(xlabel="Satellite-implied rating (out-of-sample)", ylabel="Published USDA Good+Excellent %", title="SYNTHETIC DATA - Test 1: satellite vs USDA")
eq = (1 + tr["net_return"]).cumprod()
ax[1].plot(range(1, len(eq) + 1), eq.values)
ax[1].set(xlabel="Trade #", ylabel="Growth of $1", title="SYNTHETIC DATA - Test 3: equity after costs")
fig.tight_layout()
fig.savefig(OUT_DIR / "demo_charts.png", dpi=140)
print("\nsaved", OUT_DIR / "demo_charts.png")
