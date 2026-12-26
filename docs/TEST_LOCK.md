# Lock file for the final test (2010-2019)

**State: DRAFT, for the owner to read. The test has not been run. No model result for 2010-2019 exists.**

Everything below was chosen on 2006-2009. After the owner commits this file, nothing in it may change.

| Item to fill in before unlocking | Value |
|---|---|
| Commit ID | *(owner fills in after committing)* |
| Owner's answers to section 7 | *(pending)* |
| Date of the test and result | *(Phase 8)* |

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
- **Setting:** in each split, the lowest held-out Brier score inside the training years among the 12 in `baselines.LGBM_SETTINGS`, chosen without the three extra fields. Other options are fixed in `baselines.lightgbm_options`.
- **Calibration:** logistic, on year-by-year held-out predictions inside the training years.
- **Order:** the 115.6 mm chance is lowered to the 64.5 mm chance where needed, last of all.
- **Fallback:** climatology if the training years hold fewer than 10 episodes. Report every use.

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

1. Climatology, raw forecast, corrected forecast, simplified CSGD, LightGBM without the extra fields (the five baselines)
2. The main model
3. Phase 6 versions of LightGBM without the extra fields, to answer SPEC question 3: "A trust 0.25", "B tau 1", "A+B trust 0.25 tau 0.5" and "all 33 equal". The first three had the lowest Brier score of their kind on 2006-2009 (`reports/borrowing_scores.csv`). The pretest and its fallback stay on; count the fallbacks

## 5. Planned comparisons, and no others

| # | Comparison | Role |
|---|---|---|
| 1 | Main model against the corrected forecast, and against climatology: Brier score, 64.5 mm | **Main** |
| 2 | Main model against LightGBM without the extra fields | Did the narrow Phase 6 gain hold? |
| 3 | Measured miss rate against the 10% target, against IMD and against IMERG | **Main** |
| 4 | 20% target against 10%: change in misses, false alarm ratio and false alarms | Cost of the target |
| 5 | Main alert rule against "chance at least 50%", "raw forecast average passes the limit" and "alert every day" | Simple rules |
| 6 | Recency weights against equal weights, 10% target | Changing climate |
| 7 | Versions A, B, A+B and equal weighting against LightGBM without the extra fields | Does borrowing help or hurt? |
| 8 | "B tau 1", "A+B" and "all 33 equal" **with and without the 550 mm value** (Uttara Kannada, 11 Aug 2007) | Required by the owner. The main model never trains on that district, so only borrowing versions can change. The value enters training for evaluated years 2011-2019 |
| 9 | Does the best method change between IMD and IMERG? | SPEC question 2 |

## 6. Measures and tables

- Brier skill against climatology and the corrected forecast; average precision beside the event rate; reliability with counts (fewer than 20 cases = weak evidence)
- Miss rate per episode and plain, false alarm ratio, CSI, alerts and false alarms per district per season
- Misses for events seen by both records, by IMD only and by IMERG only
- Relative value for cost-loss ratios 0.01 to 0.5, with no real Kerala costs claimed
- Every table: overall, by year, without 2018 and 2019, and alerts for 2013-2019 alone (levels for 2010-2012 use 2007-2009, which also guided model choices)
- **Intervals:** 95%, 2,000 repeats, once with 1-week and once with 2-week blocks (`scoring.block_numbers`, paired from each season's first week). If the verdicts differ, the wider interval decides. An interval that includes 0 is "no clear difference"
- Never accuracy

**Dates left out:** known source gaps are listed in `gefs.KNOWN_GAPS` and `extra_fields.EXTRA_GAPS`. If NOAA lacks another file in 2010-2019, that whole start date leaves every model, and it is recorded before any result is seen.

## 7. Decisions for the owner before the lock

1. **The three extra fields need about 11.5 GB more for 2010-2019** (not downloaded, not approved). They passed the owner's rule by 0.000013 in Brier score. Approve the download, or drop the fields and make LightGBM without them the main model.
2. **The 10% target means an alert on about 59% of season days** in 2006-2009. Confirm that 10% stays the main target.
3. **Section 4, item 3:** confirm that the borrowing versions run as secondary comparisons. Without them, comparison 8 has nothing to test.

## 8. Still to do before unlocking

- Write `scripts/final_test.py`. The current code refuses 2010-2019 on purpose (`run_split`, `load_development_rows`, `choose_alerts.load_rows`, the extra-field downloader), and the test must unlock through `test_splits(unlocked=True)` only
- Test that script on development years: it must reproduce the 2006-2009 numbers exactly
- Tests pass, ruff clean, the latest leakage audits have no FAIL, code committed, commit ID above
