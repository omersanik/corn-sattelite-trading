# Satellite → Corn: does free satellite data beat the USDA's crop ratings?

A research pipeline + paper-trading bot for the video *"Trading Corn With Free Satellite Photos."*

**Idea:** estimate what the USDA's weekly corn rating *should* be from free Sentinel-2 greenness (NDVI), compare it with the
last published rating, and trade the gap around the Monday ~4pm ET release. Test it against real USDA data first.

**Answer so far (2018–2025): no** – with the original data and with the cloud-leak fix. See "Current result" below.

## Status — read this first
| Part | Status |
|---|---|
| Real data: USDA ratings + yields, CORN prices, Sentinel-2 NDVI (3 areas, 2018–2026, corn_freq mask) | Downloaded and verified on the author's Mac |
| Tests 1, 1b, 2, 3 + Test 1 permutation + satellite-off ablation | Run on 2018–2025, data v2 and v3. Verdict: **STOP** both |
| Video chapters 1–10 (`video_story.py`) | Real-data cards in `outputs/video/` (ch. 6 before/after needs the unmasked download) |
| 2026 holdout | Run once (log 17–18): 3 trades, -1.5%. Verdict stays STOP |
| Alpaca bot | Paper only (`paper=True` hard-coded); live trading deliberately not implemented |
| `pytest` | 25 tests, ~15 s |

## Current result: v2 (original, pre-registered) vs v3 (cloud-leak fix, log 15–16), 2018–2025, corn_freq, Params unchanged
| | v2 original | v3 cloud rule (default) |
|---|---|---|
| Test 1 corr_oos (perm p) | 0.105 (0.259) | 0.032 (0.352) |
| Test 1b r (without satellite) | 0.127 (0.137) | 0.138 (0.138) |
| Test 2 yield rmse trend → +NDVI | 5.49 → 2.43 | 5.49 → 2.15 |
| Test 3 trades, net/trade, perm p | 74, -0.04%, 0.365 | 71, +0.00%, 0.292 |
| Ablation (no satellite) | -0.05%/trade, p 0.369 | same (uses no NDVI) |
| Verdict | STOP | STOP |

v2 detail (the original pre-registered numbers):
- **Test 1** (does the satellite track the rating?): corr_oos 0.105, permutation p 0.259; skill vs seasonal baseline -0.01 → no.
- **Test 1b** (does it predict the next rating change?): r 0.127 (p 0.20) vs 0.137 *without* the satellite → adds nothing.
- **Test 2** (yield, 8 seasons): rmse 5.49 trend-only → 2.43 with NDVI. Interesting, too few seasons to trust. Exploratory.
- **Test 3** (backtest): 74 trades, -0.04%/trade after costs, p 0.365; satellite-off ablation -0.05%/trade, p 0.369.
- **Verdict:** STOP – no tradable edge in this setup.
- Illinois 2026 low July NDVI: explained (log entry 12) - one cloud-covered scene, not crop stress. Not for camera before the holdout.

## Ground rules
- Never print/commit `.env` (NASS_API_KEY, APCA_API_KEY_ID, APCA_API_SECRET_KEY). On-screen request lines use `YOUR_KEY`.
- 2026 (`HOLDOUT_YEAR`) is untouched: don't run `run_real.py holdout` or fit anything on 2026 until the decision is made.
  `video_story.py` drops 2026 from all real data and refuses `--year 2026`.
- `Params` (theta 3.0, hold 1 day, cost 10 bps) are frozen. Exploratory work is labelled and kept separate.
- Paper trading only. Run `pytest` after every change and log decisions below.

## Setup and workflow
```
pip install -r requirements.txt
pytest                                   # 25 tests, ~15 s, offline
python run_real.py fetch                 # USDA + prices (fast), then NDVI (~23 min for 27 area-years; resumable)
python run_real.py test                  # Tests 1, 1b, 2, 3 on 2018-2025 (2026 not touched)
python run_real.py compare               # Test 1/1b for every mask downloaded
python video_story.py run all            # video cards 1-10 -> outputs/video/ (log in outputs/video/VIDEO_LOG.md)
python video_story.py run all --demo     # synthetic + watermarked, for style checks only
python run_real.py holdout               # the final exam on 2026 - run ONCE, frozen settings (NOT run yet)
```
Keys: copy `.env.example` to `.env` and fill it in. Diagnostics: `check_data.py`, `check_scenes.py`, `check_cdl.py`.

## Layout
- `satcorn/config.py` settings, 3 areas (iowa_central, illinois_central, nebraska_east), Params, masks, STRICT_GEOREF, HOLDOUT_YEAR, `ndvi_v2_*` paths
- `satcorn/data_ndvi.py` Sentinel-2 weekly NDVI (Planetary Computer; cache `data/ndvi_cache_v2/`; area-balanced regional mean)
- `satcorn/data_cdl.py` cropland mask (CDL frequency layers, fallback to yearly maps) · `data_usda.py` · `data_prices.py`
- `satcorn/features.py`, `validate.py`, `backtest.py`, `pipeline.py` the tests and the verdict · `bot.py` paper bot
- `satcorn/visuals.py`, `make_visuals.py` frame/timelapse/anomaly/mask visuals · `video_story.py` chapters 1–10
- `tests/test_pipeline.py` synthetic end-to-end · `tests/test_core.py` guards for the lessons below, holdout, paper-only, video

## The tests (in order — stop if one fails)
1. **Condition:** leave-one-season-out satellite-implied rating vs published Good+Excellent %. Judged by corr_oos + permutation p
   (whole seasons' NDVI shuffled, entire analysis redone). **1b:** does (implied − last published) predict the *next* change,
   compared with the same prediction without the satellite?
2. **Yield:** leave-one-season-out, trend vs trend + NDVI, against USDA final yield.
3. **Price:** Monday close → next close, costs included, sign-flip permutation p + bootstrap CI, plus a satellite-off ablation.

## No-look-ahead rules
- NDVI for week ending Sunday S uses imagery only up to S − 2 days.
- The signal uses the *previously published* rating, never the one about to be released.
- Models train on other seasons only (leave-one-season-out); area-balancing offsets use years before 2026 only.
- Entry only if Monday is a real trading day.

## Honest limits
- 8 seasons × ~13 weeks: few independent observations. One season gives a handful of trades, so the 2026 holdout can
  embarrass the idea but cannot prove it.
- The corn_freq mask (CDL ends 2021 on Planetary Computer) removes towns/forest/water but can't separate this year's corn
  from soybeans. National ratings vs 3 small boxes is a big mismatch.
- `CORN` (ETF) has roll/tracking costs. Educational only, not financial advice. Paper trade only.

## Decision log (in order)
Entries 1–9 were reconstructed on 2026-11-13 from the project brief: the earlier copy of this log and the 36-test suite were
not on this machine (this folder had the Nov 11 README and 5 tests). Code and results matched the brief.

1. Built the pipeline, tests, backtest and bot on synthetic data (5 tests). Planted edge detected; no-edge world ~5% false positives.
2. Real data verified: USDA and price downloads work; NDVI full fetch 27 area-years 2018–2026, ~23 min, 566 scenes, 0 skipped,
   34/351 area-weeks without data (clouds). July NDVI ~0.76–0.83 every year.
3. **Fix – reflectance offset:** Planetary Computer S2 needs DN×0.0001 − 0.1 for processing baseline ≥ 04.00 (from 2022-01-25),
   per item. Without it 2022+ NDVI read ~0.2 too low. Output files renamed `v2` so pre-fix data is never reused.
4. **Fix – georeferencing warnings:** loading B04+B08+SCL in one odc.stac call gave spurious "no geotransform" warnings on ~40%
   of scenes. Bands now load separately; `check_scenes.py` proved those scenes were correctly placed. STRICT_GEOREF stays on.
5. **Area-balanced regional mean:** removes each area's typical weekly level so a cloud-covered area doesn't make the mean jump.
   Offsets fitted on years before 2026 only.
6. **Cropland mask:** CDL on Planetary Computer ends 2021; corn_freq (corn in ≥3 of 14 years) keeps ~96% of pixels in these
   boxes and moves NDVI by ~0.003. Default mask = corn_freq.
7. **Fix – biased Test 1 metric:** corr_deseasonalised is biased negative by leave-one-season-out (null mean ~-0.55 with 8
   seasons; the first real run showed a misleading -0.37). Replaced by corr_oos + permutation p; old metric kept, labelled BIASED.
8. Added the satellite-off ablation (Test 1b and Test 3) to separate the satellite from plain USDA mean-reversion.
9. **Pre-registered result (2018–2025): STOP** – numbers above.
10. **2026-11-13 – restored a working test suite.** The old 5 tests failed (renamed metric) and took many minutes (300-shuffle
    permutation on 40 synthetic seasons per run). Fixed the metric name, cut their Test 1 shuffles to 10, added
    `tests/test_core.py` (20 tests: reflectance offset, mask/min-pixel rule, day aggregation, balanced mean incl. holdout
    isolation, permutation test signal vs noise, ablation, verdict, backtest costs/trading days, holdout blindness, frozen
    Params, paper-only bot, .env ignored, video chapters). 25 pass in ~15 s.
11. **2026-11-13 – video wrap-up (option a).** `video_story.py` gained chapters 7–10 (Test 1 scatter + luck test + one season;
    Test 1b with vs without satellite; backtest money curve + luck test + table; verdict, yield "not proven", 2026 teaser).
    Every number is computed live by `run_all` with `Params()` (asserted equal to the pipeline's p-values), never typed in.
    Real-data loaders now drop 2026 and `--year 2026` is refused. Core change, output-neutral: `test1_permutation` and
    `summarize` take `return_null=True` (for histograms) and `run_all` keeps the satellite-off trades. `run_real.py test`
    output verified identical before/after.
12. **2026-11-13 – Illinois check (option b).** The low July 2026 average (0.70) is ONE bad week: week ending 2026-08-02 reads
    0.31 between 0.84 and 0.81, from a single scene (2026-07-28) that is ~95% cloud; the cloud mask (SCL) let cloud edges through
    as "clear" (cloud NDVI ~0.1). Without it Illinois July 2026 is ~0.80, normal. Scan of all 27 area-years for one-week dips
    >0.1 (weeks 27+): only this one, plus a small one (Nebraska 2019-08-25, 0.70 between 0.82/0.83, 1 scene, 54k px).
    So 2018–2025 results are not affected. Illinois 2019 low values are real: a smooth 2–3 week delay (2019 late planting);
    the USDA also rated July 2019 low (57%). Pictures: `outputs/diagnostics/illinois_2026_w30.png`, `..._w31.png`.
    **Open decision (before the holdout):** add a data-quality rule (e.g. minimum clear-pixel share per scene, or reject
    implausible one-week dips), knowing it would also re-run 2018–2025 – or keep the pipeline frozen and accept the glitch.
    Nothing changed yet.
13. **2026-11-13 – narration script.** `outputs/video/NARRATION_SCRIPT.md`: two-column voiceover/visual script for all chapters,
    each line tagged HAVE / BUILD / RECORD, a build list, and genre notes with sources. Unmasked NDVI download started for
    chapter 6 (`logs/fetch_none.log`; writes only `ndvi_v2_*` files without mask suffix, USDA/price files not re-downloaded).
14. **2026-11-13 – visuals from the script's build list.** New `video_story.py` chapter 0 (`00a_rules.png`) and chapter 11
    (extra cards named by where they play: `02c_report_day_moves` - day-after-report move 1.26% vs 1.11% other days;
    `03e_offset_bug` - one 2023 scene with/without the fix, 0.56 vs 0.82, reconstructed by adding the +0.1 back;
    `07d/07e_two_years_2019/2023`; `07f_old_score_bias` - old metric null mean -0.55 vs real -0.37; `07g_leave_one_out`).
    Chapter 6 made from the new unmasked download (mask barely moves NDVI, as expected). Season timelapse Iowa 2025:
    `outputs/visuals/timelapse_iowa_central_2025/timelapse.mp4`. Output-neutral core change: `test1_permutation(return_null=True)`
    also returns the old metric's shuffled values. `run_real.py test` output verified identical; 25 tests pass.
15. **2026-11-13 – clear-pixel rule (data version v3), decided by the author BEFORE any v3 result was computed.**
    Rule: a scene counts only if >= 50% of the land it actually imaged (inside the mask; no-data/off-footprint pixels
    excluded) is clear (SCL 4/5). 50% = "more than half clear", a round conventional cut-off, fixed in advance and not to
    be tuned afterwards. Motivation: the Illinois 2026-07-28 cloud leak (entry 12). Params unchanged. All 27 area-years
    re-downloaded into `data/ndvi_cache_v3/` (with per-scene `*_scenes.csv`); v2 files kept untouched so the original
    pre-registered run stays reproducible: `python run_real.py test --ndvi-version v2`.
16. **2026-11-13 – v3 result.** Verdict unchanged: STOP (table above). The rule is costly: 349 of 801 scenes (44%) in
    2018–2025 rejected, empty area-weeks 30 → 73 of 312; rejected scenes mostly read normally (median NDVI 0.78, same as
    kept), only 38 below 0.4. So 50% removes the leaks but also much good data. Per the advance commitment the threshold
    was NOT tuned. The 2019/2023 claims in the video hold on v3 (regional July NDVI 2019 0.694 lowest; 2023 0.762 mid).
    v3 is the default for the 2026 holdout. Video cards regenerated on v3 (footer says "cloud-leak fix applied"; the
    verdict card says the fix was added after the first result). `NARRATION_SCRIPT.md` numbers updated + optional
    "cloud that fooled the satellite" beat. Unmasked v3 download done (it hung once for ~1 h on a network request with
    no timeout; killed and resumed from cache). Chapter 6 regenerated on v3. All video cards are now on v3.
17. **2026-11-13 – 2026 holdout authorised by the author and run ONCE** (data v3, corn_freq, Params unchanged). Just before
    running, `run_holdout` gained the same comparisons as 2018–2025 (Test 1 on the season, no-satellite Test 1b and
    backtest ablation); the trading rule itself was not touched. Output saved to `outputs/holdout_2026.txt`.
18. **2026-11-13 – holdout result.** Test 1 (13 weeks): corr_oos 0.40 but rmse 3.21 with satellite vs 2.89 without
    (skill -0.24). Test 1b: r 0.26 (p 0.39) vs 0.09 without. Backtest: 3 trades (all shorts), 1 winner, -0.49%/trade,
    -1.5% total, perm p 0.88; satellite-off -1.2%. **The final exam did not rescue the idea; the project verdict stays
    STOP.** Video cards `10d_exam_result.png`, `10e_exam_trades.png` read `outputs/holdout_2026.json` (a deterministic
    copy of the single run in `outputs/holdout_2026.txt`). The project is complete.
19. **2026-11-13 – EXPLORATORY state check (after the holdout; cannot change the verdict).** Coverage note: the 3 boxes
    are ~8,800 km² in total, roughly 1% of US corn area, compared with a national rating. New: `fetch_condition_states`
    (data/usda_condition_state.csv, IA/IL/NE) and `explore_states.py` (same LOSO Test 1/1b + 300-shuffle permutation,
    2018–2025, v3 data). corr_oos vs national -> vs own state: Iowa -0.37 -> -0.23; Illinois 0.20 -> 0.40 (p 0.09,
    skill +0.16); Nebraska 0.17 -> 0.24 (p 0.10). None p < 0.05; next-change r still equals the no-satellite version
    (Illinois 0.37 vs 0.39). Reading: geography is part of the mismatch, not all of it. Card `07h_state_check.png`;
    table `outputs/exploratory/state_check.csv`. Verdict card and script reworded to "in three small farming areas"
    (the old line claimed more than was tested). Suggested follow-up: many boxes across the corn belt or MODIS, vs
    state ratings.
20. **2026-11-14 – script draft 2 + explainer cards.** `NARRATION_SCRIPT.md` rewritten as a story for a general
    audience (draft 1 kept as `NARRATION_SCRIPT_draft1.md`): three traps, worked maths (NDVI, the two-step model,
    correlation, leave-one-out, luck test, costs), the twist (68 of 71 trades identical with the satellite off; gap
    parts 7.1 vs 0.9 points), the 2025 streak (11 buys, 2 winners, -8.8%), and three takeaway tests. The 2026 cloud
    picture is now on camera with an explicit note that it was seen before the exam (pictures only). New chapter 12
    cards: 03f, 04c, 07i, 08c, 09d, 09e, 11a. `VOICEOVER.txt` regenerated.
21. **2026-11-14 – final script chosen by the author.** The 10-minute cut written with the author's script tool (from
    `outputs/video/SCRIPT_BRIEF.md`) is the script: `outputs/video/NARRATION_SCRIPT.md` (said + screen) and
    `outputs/video/VOICEOVER.txt` (voice only). Earlier drafts deleted at the author's request.
