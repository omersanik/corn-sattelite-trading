"""EXPLORATORY - not part of the pre-registered test (README log 19).

Question: does each satellite box match ITS OWN STATE's USDA rating better than the national rating?
Same method as Test 1 / 1b (leave-one-season-out model, corr_oos, 300-shuffle permutation test), seasons 2018-2025,
NDVI data v3 (cloud rule), corn_freq mask. Params unchanged. Nothing here can change the project verdict.

  python explore_states.py          # table -> outputs/exploratory/state_check.csv, card -> outputs/video/07h_state_check.png
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from satcorn.config import DATA_DIR, OUT_DIR, Params, ndvi_by_area_path
from satcorn.features import build_table, loso_components
from satcorn.validate import test1_condition, test1b_predictive
from satcorn.validate import test1_permutation as permutation_t1

STATE_OF = {"iowa_central": "IOWA", "illinois_central": "ILLINOIS", "nebraska_east": "NEBRASKA"}
LAST_SEASON = 2025


def analyse(ndvi: pd.DataFrame, usda: pd.DataFrame, p: Params) -> dict:
    t = build_table(ndvi, usda)
    t = t[t["year"] <= LAST_SEASON]
    c = loso_components(t, p.min_train_seasons)
    t["implied"], t["base"] = c["implied"], c["base"]
    t1, t1b = test1_condition(t), test1b_predictive(t, p.theta)
    perm = permutation_t1(t, p.n_perm_t1, p.seed, p.min_train_seasons)
    return {"weeks": t1.get("n"), "corr_oos": t1.get("corr_oos"), "perm_p": perm["p_value_one_sided"],
            "skill_vs_normal_year": t1.get("skill_vs_baseline"), "next_change_r": t1b.get("pearson"),
            "next_change_r_no_satellite": t1b.get("pearson_without_satellite")}


def main():
    p = Params()
    wide = pd.read_csv(ndvi_by_area_path("corn_freq"), index_col=0, parse_dates=True)
    national = pd.read_csv(DATA_DIR / "usda_condition.csv", parse_dates=["week_ending"])
    states = pd.read_csv(DATA_DIR / "usda_condition_state.csv", parse_dates=["week_ending"])
    rows = []
    for area, state in STATE_OF.items():
        nd = wide[area].rename("ndvi").rename_axis("week_ending").reset_index().dropna()
        for label, u in (("national rating", national), (f"own state ({state.title()})", states[states["state"] == state][["week_ending", "ge"]])):
            r = analyse(nd, u, p)
            rows.append({"area": area, "compared with": label, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    out = OUT_DIR / "exploratory"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "state_check.csv", index=False)
    print("\n" + res.to_string(index=False))
    card(res, OUT_DIR / "video" / "07h_state_check.png")


def card(res: pd.DataFrame, path):
    from video_story import chart, BG, FG, MUTED, GREEN, GOLD
    fig, ax = chart("EXPLORATORY: does each area match its OWN state better?",
                    "Same fair test as before (other years only), 2018-2025. Grey = vs the national rating, green = vs its own state")
    areas = list(STATE_OF)
    x = np.arange(len(areas))
    for k, (label_start, colr) in enumerate((("national", "#9aa4b2"), ("own state", GREEN))):
        vals = [res[(res.area == a) & res["compared with"].str.startswith(label_start)]["corr_oos"].iloc[0] for a in areas]
        ps = [res[(res.area == a) & res["compared with"].str.startswith(label_start)]["perm_p"].iloc[0] for a in areas]
        bars = ax.bar(x + (k - 0.5) * 0.36, vals, width=0.34, color=colr, label=f"vs {label_start} rating")
        for b, v, pv in zip(bars, vals, ps):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.015, f"r {v:.2f}\np {pv:.2f}", ha="center", va="bottom", color=FG, fontsize=17)
    ax.axhline(0, color="#6e7681", lw=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", " ").title() for a in areas], fontsize=22, color=FG)
    ax.set_ylabel("Fair-test correlation (r): 0 = no link", color=FG, fontsize=18)
    lo = min(0, res["corr_oos"].min()) - 0.1
    ax.set_ylim(lo, max(0.4, res["corr_oos"].max() + 0.15))
    ax.legend(facecolor=BG, edgecolor="#222831", labelcolor=FG, fontsize=18, loc="upper left")
    fig.text(0.96, 0.025, "Exploratory - not part of the pre-registered test | p < 0.05 needed | cloud-leak fix applied",
             fontsize=15, color=MUTED, ha="right", va="center")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    print(f"-> saved {path}")


if __name__ == "__main__":
    main()
