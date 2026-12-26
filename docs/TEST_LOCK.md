# Lock file for the final test (2010-2019)

**State: LOCKED. The owner's decisions are in; the 2010-2019 extra fields are downloaded and built, with no source gap. The test was run once, on 2026-12-26. The result is in section 10.**

Everything below was chosen on 2006-2009. Once the state line says LOCKED, only the table below and the result may be filled in.

| Item to fill in before unlocking | Value |
|---|---|
| Commit ID | 5c9d0de6c732352e7d2325e9036166065b927660 |
| Owner's decisions | Given on 2026-12-26, see section 7 |
| Date of the test and result | 2026-12-26, started 17:05 on commit aeec711 (same code as 5c9d0de). IMD, 64.5 mm: the main model clearly beat both the corrected forecast and climatology. 10% target: met against IMD (9.6%); above target, not clearly, against IMERG (10.1%). See section 10 |

## 1. What is tested

| Item | Fixed value |
|---|---|
| Task | Lead 2: forecast hours 27-51, June to September, 14 Kerala districts |
| Main threshold | 64.5 mm, gridded district maximum |
| Secondary | 115.6 mm, always marked "limited evidence". 204.5 mm: counts only |
| Records | IMD (main) and IMERG, scored separately, never blended. IMERG event limits come from each split's training years |
| Episode | Event dates anywhere in Kerala, joined when at most 2 days apart |
| Splits | For each year 2010-2019: train on 2000 up to 4 years before, set the alert level on the 3 years before, evaluate that year (`splits.test_splits`) |
| Seed | 42 |

## 2. Main model

LightGBM, Kerala rows only, IMD yes/no labels, plus moisture, CAPE and 850 hPa wind. **`trust` = 0 and no `tau`: soft labels and borrowing are off**, because neither clearly helped on 2006-2009 (`reports/borrowing_choice.csv`).

- **Features:** every group in `model_table.FEATURES`, plus `fc2_pwat_mm`, `fc2_cape_jkg` and `fc2_u850_ms` (hour 39, district average, then average of 5 members).
- **Lead 3 (previous day's forecast):** offered as a group. Each split picks "today" or "today+previous" with its setting.
- **Setting:** in each split, the lowest held-out Brier score inside the training years among the 12 in `baselines.LGBM_SETTINGS`, chosen without the three extra fields, on every date with a rain forecast (as in Phases 5 to 7). Other options are fixed in `baselines.lightgbm_options`.
- **Calibration:** logistic, on year-by-year held-out predictions inside the training years.
- **Order:** the 115.6 mm chance is lowered to the 64.5 mm chance where needed, last of all.
- **Fallback:** none is expected. The shortest training period, 2000-2002, already has enough episodes for both limits, and 2010-2019 trains on more years. If it ever happens, the script stops.

## 3. Alert level

| Item | Fixed value |
|---|---|
| Main target | 10% average miss rate per episode |
| Also shown | 5%, 20% and 30%. The 20% target is shown beside the main one, not instead of it |
| Weights | Equal. Recency (0.8 a year) was not clearly better (`reports/alert_weights_choice.csv`), but is shown once as a planned comparison |
| Set on | IMD events of the 3 calibration years, never the evaluated year |
| Too little evidence | Below the larger of 10 and `min_episodes(target)` episodes: write "always alert: too little evidence" and give no result |
| Judged on | The miss rate per episode, with the plain share of missed events beside it |

## 4. Models that are run

1. **Main model** (section 2)
2. **"Neither"**: the same LightGBM without the three extra fields. It is also the LightGBM baseline
3. Climatology, raw forecast, corrected forecast, simplified CSGD
4. **Borrowing, secondary only:** LightGBM without the extra fields, `tau` 1, once with and once without the 550 mm value (Uttara Kannada, 11 Aug 2007). "Without" also removes that district's rows for the next 9 days, whose observed-rain inputs contain it. The pretest and its fallback stay on; count the fallbacks

Soft labels, soft labels with borrowing, and "all 33 equal" are **not** run. The final test therefore says nothing new about them.

## 5. Planned comparisons, and no others

| # | Comparison | Role |
|---|---|---|
| 1 | Main model against the corrected forecast, and against climatology: Brier score, 64.5 mm | **Main** |
| 2 | Measured miss rate against the 10% target, against IMD and against IMERG | **Main** |
| 3 | Main model against "neither" | Secondary: did the narrow gain from the extra fields hold? |
| 4 | 20% target against 10% (5% and 30% complete the trade-off) | Secondary: cost of the target |
| 5 | Borrowing with `tau` 1 against "neither", with and without the 550 mm value, and the two against each other | Secondary: does borrowing help or hurt, and does it depend on that value? |
| 6 | Main alert rule against "neither" and the corrected forecast at 10%, "chance at least 50%", "raw forecast average passes the limit" and "alert every day" | Secondary: simple rules |
| 7 | Recency weights against equal weights, 10% target | Secondary: changing climate |
| 8 | Does the best model change between IMD and IMERG? | SPEC question 2 |

**No secondary result can change the main model, the main target or the alert weights.**

### How the results will be judged (owner's rules, 2026-12-26, before any 2010-2019 result)

**Rule 1. IMD decides comparison 1.** The main verdict on the Brier score at 64.5 mm comes from IMD. The IMERG result is always reported beside it, whatever it shows, as a check on whether the conclusion holds.

**Rule 2. Wording for the 10% target,** given separately for IMD and for IMERG:

| Wording | When | Label in `alert_targets.csv` |
|---|---|---|
| **met** | The measured miss rate is 10% or less | at or below target |
| **above target, not clearly** | It is over 10%, but the 95% interval includes 10% | above target, but not clearly |
| **clearly missed** | The whole 95% interval is above 10% | clearly above target |

The measured miss rate is the one per episode (section 3), over 2010-2019, and the interval is the wider of the 1-week and 2-week ones (section 6). Alert days and false alarms are always shown beside the wording. "Met" describes these years; it is not a guarantee.

**Rule 3. Everything planned is reported,** even if the main model loses or misses the target. Nothing is retuned or rerun because of a disappointing result.

## 6. Measures and tables

- Brier skill against climatology and the corrected forecast; average precision beside the event rate; reliability with counts (fewer than 20 cases = weak evidence)
- Miss rate per episode and plain, false alarm ratio, CSI, alerts and false alarms per district per season
- Misses for events seen by both records, by IMD only and by IMERG only
- Relative value for cost-loss ratios 0.01 to 0.5, with no real Kerala costs claimed
- Every table: overall, by year, without 2018 and 2019, and alerts for 2013-2019 alone (levels for 2010-2012 use 2007-2009, which also guided model choices)
- **Intervals:** 95%, 2,000 repeats, once with 1-week and once with 2-week blocks (`scoring.block_numbers`, paired from each season's first week). If the verdicts differ, the wider interval decides. An interval that includes 0 is "no clear difference"
- Never accuracy

**Dates left out:** known source gaps are listed in `gefs.KNOWN_GAPS` and `extra_fields.EXTRA_GAPS`. If NOAA lacks another file in 2010-2019, that whole start date leaves every model, and it is recorded before any result is seen.

## 7. The owner's decisions (2026-12-26)

1. The three extra fields stay in the main model, as the recorded rule says. "Neither" is a planned secondary comparison.
2. 10% stays the main miss-rate target. 20% is secondary.
3. Borrowing is a secondary comparison only: `tau` 1, with and without the 550 mm value. It cannot change the main model.

Known before the test: the extra fields passed their rule by only 0.000013 in Brier score, with no clear gain against IMERG, and the 10% target meant an alert on about 59% of season days in 2006-2009.

## 8. The script

`scripts/final_test.py` runs all of the above. Without `--unlock` it only rehearses on 2006-2009. The rehearsal of 2026-12-26 gave the saved Phase 5, 6 and 7 numbers again (`reports/final_rehearsal.csv`).

It refuses to open 2010-2019 unless all of these hold: the exact phrase is given, the state line above no longer says it is a draft (the owner changes it to LOCKED), a commit ID is filled in, the code is identical to that commit with nothing uncommitted, the 2010-2019 extra fields are built, and the test has not been started before.

It writes `reports/final/started.txt` before the first fit. If the run crashes, record the reason here before that file is removed.

## 9. Still to do before unlocking

1. **Done 2026-12-26 (1,220 of 1,220 dates).** Download: `python scripts/get_extra.py --test-years` until it says DONE. If NOAA lacks a file, record it in `extra_fields.EXTRA_GAPS` and `docs/DECISIONS.md` before any result is seen
2. **Done 2026-12-26 (17,080 rows, no gap).** Build: `python scripts/build_extra.py --test-years`
3. **Done 2026-12-26, nothing failed.** Rehearse again, run the tests, ruff and the leakage audits; none may fail
4. The owner commits the code, fills in the commit ID, and changes the state line to LOCKED

## 10. Result (2026-12-26)

Run once with `python scripts/final_test.py --unlock "unlock the test"`. No crash, and no fallback to climatology. Everything is in `reports/final/`; every prediction is in `predictions.parquet`. Unless stated, numbers are for 64.5 mm, 2010-2019, 17,080 district-days: 1,453 events in 116 episodes for IMD, 1,543 events in 131 episodes for IMERG. Brackets are 95% intervals. Differences are first minus second, so a negative Brier difference favours the first.

### Main comparison 1: Brier score (`differences.csv`, `scores.csv`)

| Main model against | Record | Brier difference | Brier skill | Verdict |
|---|---|---|---|---|
| Corrected forecast | **IMD (decides)** | -0.00270 [-0.00481, -0.00064] | 4.5% [1.3%, 7.4%] | **clearly better** |
| Corrected forecast | IMERG | -0.00182 [-0.00386, 0.00020] | 2.7% [-0.3%, 5.5%] | no clear difference |
| Climatology | **IMD (decides)** | -0.01881 [-0.02645, -0.01208] | 24.9% [19.1%, 30.1%] | **clearly better** |
| Climatology | IMERG | -0.01054 [-0.01610, -0.00558] | 13.8% [8.0%, 19.1%] | clearly better |

By rule 1 the main model wins. The gain over climatology holds against both records. **The gain over the corrected forecast is small and does not clearly hold against IMERG.** Without 2018 and 2019 it is also not clear against IMD (-0.00200 [-0.00413, 0.00016]), though it is clear against IMERG (-0.00250 [-0.00476, -0.00030]).

### Main comparison 2: the 10% target (`alert_targets.csv`)

| Record | Miss rate per episode | Wording | Plain share of events missed | False alarm ratio | Alert days per district per season | False alarms per district per season |
|---|---|---|---|---|---|---|
| IMD | 9.6% [4.7%, 15.4%] | **met** | 3.6% | 86.2% | 72.4 of 122 | 62.4 |
| IMERG | 10.1% [6.1%, 14.5%] | **above target, not clearly** | 5.5% | 85.6% | 72.4 of 122 | 62.0 |

**The price is an alert on 59% of season days, and about 6 in 7 alerts are false.** Without 2018 and 2019 the miss rate is 10.2% (IMD) and 11.3% (IMERG); for 2013-2019 alone it is 11.3% (IMD) and 9.4% (IMERG). Each value above 10% is "above target, not clearly". Single years vary widely: the worst against IMD is 2015, at 34.1% [4.9%, 66.7%] from 11 episodes.

### Secondary comparisons

| # | Result |
|---|---|
| 3. Extra fields against "neither" | IMD: clearly better but tiny, -0.00073 [-0.00136, -0.00013]. IMERG: no clear difference, 0.00017 [-0.00043, 0.00079] |
| 4. 20% target against 10% | IMD: measured miss rate 18.0% [12.3%, 24.5%], with 16.0 fewer alert days per season; IMERG: 18.5%. The 5% target gave 2.7% (IMD) with 90.3 alert days, the 30% target 28.6% with 41.9 |
| 5. Borrowing, `tau` 1, against "neither" | No clear difference: IMD -0.00029 [-0.00097, 0.00025], IMERG -0.00031 [-0.00089, 0.00023]. Same without the 550 mm value, and no clear difference between the two. Fallback to Kerala alone: 4 of 10 splits at 64.5 mm, 0 of 10 at 115.6 mm, with and without that value |
| 6. Simple rules | Miss rates are not clearly different from the corrected forecast's or "neither"'s at 10%, against either record; the main rule has 5.0 and 1.4 fewer alert days per season, both clear. "Chance at least 50%" and "raw forecast passes the limit" miss 91.9% and 94.8% per episode against IMERG, and are as poor against IMD. "Alert every day" misses nothing, with 49.6 more alert days |
| 7. Recency against equal weights | Miss rate: no clear difference. 0.9 more alert days per season, clear. No reason to switch |
| 8. Best model by record | It changes: the main model has the lowest Brier score against IMD, borrowing with `tau` 1 against IMERG (0.0655, main model 0.0660). That last gap was not a planned comparison, so it has no interval |

**Which events are missed** (`alert_misses_by_agreement.csv`, plain share): seen by both records 1.6% (12 of 760), IMD only 5.8% (40 of 693), IMERG only 9.3% (73 of 783). About half of each record's events are not seen by the other.

**Reliability** (`reliability.csv`): against IMD, chances from about 20% upwards are somewhat too low (forecast 25%, happened 34%). Against IMERG they are close.

**Relative value** (`alert_relative_value.csv`): the 10% rule is worth using for cost-loss ratios of 0.02 to 0.1 against both records, and is worse than the better of "always act" and "never act" from 0.15 upwards. No real Kerala costs are claimed.

### 115.6 mm (limited evidence)

- Brier against the corrected forecast: IMD -0.00225 [-0.00469, -0.00038], clearly better; IMERG no clear difference. Against climatology: IMD no clear difference; IMERG clearly better. IMD has 273 events in 41 episodes
- **No miss-rate result:** the calibration years of 2013 and 2014 have only 8 episodes, so those years are "always alert: too little evidence". The 115.6 mm rows of `alert_misses_by_agreement.csv` include those always-alert years and must not be quoted as performance

### 204.5 mm (counts only)

IMD: 43 district-day events in 9 episodes, 39 of them in 2018 and 2019 (`counts_204.csv`).
