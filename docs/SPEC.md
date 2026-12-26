# Project specification (version 2)

Why it changed: see `GAPS.md`.

## 1. Problem statement

> Rain forecasts can miss how heavy Kerala's wettest days will be, and a single rainfall number does not show how likely a dangerous day is. The rainfall records used to judge forecasts also disagree about which days had heavy rain. Can we build district-level probabilities and alerts for heavy rain (gridded rainfall of at least 64.5 mm in a day) that stay trustworthy when the records disagree?

**Who it could help:** district officials and planners who must choose between a missed warning and a false alarm. The project makes that trade-off visible.

**Out of scope:** flood depth, landslide prediction, live public warnings, or building a new weather model.

## 2. Questions the project answers

1. Can corrected forecasts beat the raw forecast and simple statistics at district level?
2. **Main question:** do the conclusions change with the rainfall record? Does the best method, its skill or its miss rate differ between IMD and IMERG, and on days when they disagree?
3. Does borrowing from similar Western Ghats districts help with Kerala's heavy rain, and when does it hurt?
4. When we target a 10% miss rate, what miss rate do we get on unseen years, and how many false alarms does it cost?

## 3. Data

| Data | Role | Details |
|---|---|---|
| IMD gridded rainfall | Correct answers | 0.25 degree, daily, 1901 onwards. We use 2000-2019 |
| NASA GPM IMERG V07 Final | Second, mostly satellite-based record | Half-hourly, 0.1 degree. Summed to IMD's 08:30 IST day, then averaged to the 0.25 degree cells |
| NOAA GEFSv12 reforecast | Input forecasts | 2000-2019, one start a day at 00 UTC, 0.25 degree to day 10. Use 5 members: c00, p01-p04 |
| DataMeet Census 2011 districts | Boundaries | Shapefile in EPSG:4326, 641 districts |
| NOAA ETOPO 2022 (60 arc-second) | Terrain | Elevation for terrain features |

Links, licences and what was checked are in `SOURCES.md`.

**Known source gap.** NOAA has no 1-10 day rain file for start 2006-09-15, member p01. That whole start date is dropped, because every ensemble feature and the raw forecast are defined on 5 members. Rain day 17 Sep 2006 has no lead 2 forecast, so it is left out of modelling and scoring. Rain day 18 Sep 2006 has lead 2 but no lead 3, so it is left out of every comparison that uses lead 3, for all methods alike. Observed rain is kept for both days. Every results table must state these exclusions.

**Estimated forecast download:** about 25 GB of traffic for the main task. Basis: 2,440 start dates for June-September rain days x 5 members x 6 messages x about 0.34 MB (a 27 MB file holding about 80 messages). Only the cropped region is kept, so the stored result should be far smaller. Adding the previous day's forecast (lead 3) roughly doubles it, so Phase 2 decides whether that is worthwhile.

## 4. Exact definitions

**Rain day.** The IMD value for date D covers 08:30 IST on D-1 to 08:30 IST on D. In UTC that is 03:00 to 03:00.

**Main task (lead 2).** The forecast starts at 00 UTC (05:30 IST) on day I. We predict rain from 08:30 IST on I+1 to 08:30 IST on I+2. This is forecast hours 27 to 51 and IMD label I+2.

| Forecast start (00 UTC) | Forecast hours | Rain window (IST) | IMD label |
|---|---|---|---|
| 14 Aug 2018, lead 1 | 3-27 | 14 Aug 08:30 to 15 Aug 08:30 | 15 Aug |
| 14 Aug 2018, lead 2 | 27-51 | 15 Aug 08:30 to 16 Aug 08:30 | 16 Aug |

**Rain total.** GEFS stores 3-hour buckets ending at hours 3, 9, 15... and 6-hour buckets ending at 6, 12, 18... The 6-hour bucket includes the earlier 3 hours. So:

`hours 27-51 = (24-30) - (24-27) + (30-36) + (36-42) + (42-48) + (48-51)`

**District value.** The highest rainfall among grid cells with at least 25% of their area inside the district. With this rule Kerala's districts have 3 to 11 cells each, and 61 distinct cells in total.

**Event.** District value at or above a threshold: 64.5 mm (heavy), 115.6 mm (very heavy), 204.5 mm (extremely heavy). These are IMD's category limits for single stations. Gridded values smooth out peaks, so always write "gridded rainfall of at least X mm", not "IMD would have declared a warning".

**Role of each threshold** (fixed at Gate A):

| Threshold | Role |
|---|---|
| 64.5 mm | **Main target.** Probabilities, alerts and the 10% miss-rate target |
| 115.6 mm | Secondary, always marked "limited evidence". Too few episodes in the 2010-2012 and 2011-2013 windows |
| 204.5 mm | Counts only. No model and no miss-rate target |

**Event in IMERG.** IMERG can be biased over the Western Ghats, so the same mm limit would be unfair. For each district and split, use the IMERG limit that gives the same number of events as IMD in the **training years**. This asks whether both records pick the same days, not whether they show the same mm.

No fair IMERG limit exists if IMD has no training event, if the limit would be 0 mm or less, or if ties give IMERG more than 1.5 times the IMD events. List and count those districts; never drop them silently.

**Agreed event:** both records show an event. **Disputed event:** only one does.

**Episode.** Event dates anywhere in Kerala, joined when they are at most 2 days apart. This is the unit of independent evidence.

## 5. Gate A: are there enough episodes?

For each threshold, count Kerala episodes in every 3-year calibration window used later (2003-2005 up to 2016-2018).

- A 10% miss-rate target needs at least 9 episodes in a calibration window by the maths. We require **10**, to match our rule that fewer than 10 is never called reliable.
- **Main threshold:** the highest one with at least 10 episodes in every window.
- Other targets need more: 19 episodes for 5%. Where a window has fewer, show "not enough evidence" instead of a result.
- Other thresholds are still reported, marked as limited evidence.
- **Watch for merging:** in an active monsoon, frequent heavy-rain days can join into one very long episode. Report counts and the longest episode for gaps of 0, 1 and 2 days. Choose the gap here, before any modelling, and record why.
- If no threshold passes, stop. Options: add October-December, or drop the miss-rate target and report probabilities only.

**Outcome (approved 2026-12-25): PASS.** Main threshold 64.5 mm, episode gap 2 days, with at least 29 episodes in every window (`reports/gate_a.csv`).

**What may be read from the test years.** Before Phase 8, observed rainfall from 2010-2019 may be used only for data checks, date checks and this Gate A count, because none of these involve a model. This matches rule 4 in `CLAUDE.md`.

## 6. Method

**Time splits.** For each evaluated year: train on all earlier years except the last three, and use those three to set the alert level.

| Stage | Years evaluated | Use |
|---|---|---|
| Development | 2006-2009 | Choose features, models and settings |
| Final test | 2010-2019 | Run once, in Phase 8 |

The alert levels for 2010-2012 are set using some of 2007-2009, years that also guided model choices. That is not test leakage, but it could make those alert levels optimistic. So the final report also shows alert results for 2013-2019 alone.

Example: for 2018, train on 2000-2014, calibrate on 2015-2017, test on 2018.

**Baselines (build these first)**
1. **Climatology:** each district's usual event rate for that time of year, from training years.
2. **Raw forecast:** share of the 5 members at or above the threshold.
3. **Corrected forecast:** logistic regression on the ensemble mean and spread, Kerala only.
4. **Weather-science standard:** simplified censored shifted gamma regression (`csgd.py`), Kerala only.
5. **Standard ML:** LightGBM, Kerala only.

**Your method: agreement-aware learning with safe borrowing**

It has two switches, tested separately and together.

*Switch A: agreement-aware labels.* When IMD and IMERG agree, train on a clear yes or no. When they disagree, use a softer label: `(1 - trust) x IMD + trust x IMERG`. Choose `trust` from 0, 0.25 and 0.5 on development years. Scoring always uses real yes/no events, never soft labels.

*Switch B: safe borrowing.* This builds on published similarity methods (see section 8):
1. Train one model on Kerala's 14 districts plus 19 Western Ghats districts in Karnataka, Goa, Maharashtra and Tamil Nadu.
2. Describe each district by mean elevation, relief (90th minus 10th percentile), distance to the coast, mean June-September rain and 95th-percentile daily rain. Rain descriptions use **training years only**.
3. Standardise these and measure how different each helper district is from its closest Kerala match, giving distance `d`.
4. Weight each helper's rows by `exp(-d^2 / (2 * tau^2))`. Kerala rows get weight 1. Choose `tau` from 0.5, 1 and 2 on development years.
5. Train a separate model for 64.5 mm and for 115.6 mm (limited evidence). 204.5 mm gets no model.
6. **Pretest:** borrow only if it gives a better Brier score than Kerala alone on held-out years inside the training period. Otherwise fall back to Kerala only. Record how often it falls back.
7. Correct the probabilities with logistic calibration fitted on **year-by-year held-out predictions within the training years**. Never use the three alert-calibration years for this.
8. **Last of all**, put the calibrated probabilities in order: chance of 115.6 mm <= chance of 64.5 mm. Doing this before calibration could undo it.

**The comparison that proves it:** neither switch, A only, B only, and both. Also compare borrowing with all districts weighted equally. Same rows, model type, features and settings.

If `trust = 0` or no borrowing wins on development years, use that. A simpler winner is a valid result.

**Allowed features**
- Forecast rain in the district: mean, maximum, minimum and spread across members, and members at or above each threshold
- Forecast rain in a box just west of the district (upwind in the south-west monsoon)
- Neighbourhood: highest forecast rain within about 0.5 degrees of the district, since storms are often forecast slightly out of place
- Previous day's forecast for the same rain day, as a separate group, if Phase 2 supports it
- Terrain descriptions and time of year
- Observed rain over the previous 3 and 7 days, ending at label I-1
- One planned extra comparison: precipitable water (`pwat_eatm`), CAPE (`cape_sfc`) and low-level wind (`ugrd_pres`)

**Alert level.** Conformal risk control on episodes, in `alerts.py`. It targets an average miss rate of 10% or less if future episodes resemble the calibration ones. Climate, gauges and the 2018-2019 floods may break that assumption, which is why the measured rate is always shown. A version giving older years less weight is tested beside it. Gate A stays at 10 episodes. If the weighted evidence is below the minimum, report "always alert: too little evidence" and do not present it as a result.

## 7. How it is judged

| Question | Measure |
|---|---|
| Are probabilities good? | Brier skill score against climatology and the corrected forecast; precision-recall curve |
| Does "30%" mean 30%? | Reliability chart with counts in every bin |
| Are alerts useful? | Miss rate, false alarm ratio, CSI, alerts per district per season |
| Does the answer depend on the record? | All scores against IMD and IMERG separately; miss rate for agreed and disputed events; whether the method ranking changes |
| Would acting on it help? | Relative value for cost-loss ratios from 0.01 to 0.5, with no invented Kerala costs |
| Is the difference real? | 95% intervals from resampling whole weeks across all districts together, and again with 2-week blocks |

**Limit of weekly resampling.** An episode can cross a week boundary or last longer than a week, so weekly resampling can split one episode and make intervals too narrow. Phase 7 must therefore also show intervals from 2-week blocks.

**Success** means finishing with an honest answer to all four questions. It does not require your method to win.

Never report accuracy. Never report a score without the number of events and episodes behind it.

## 8. What is new, stated honestly

**Already done by others**
- Statistical and deep-learning correction of rain forecasts over India, including heavy rain (Angus and others, 2024)
- Borrowing training data from places with similar terrain and climate (Hamill and others; Lerch and Baran, 2017; arXiv:1912.11827)
- Comparing rainfall records for Kerala district extremes (`eldho-joshy/kerala-rainfall-extremes`). It does not test forecasts or alerts
- Checking forecasts against several rainfall records, for example over Africa (arXiv:2609.31775)
- Ensemble probabilities for the August 2018 floods in Kerala (Ashrit and others, 2020)
- ML correction for extreme rain over the Western Ghats (Athira and others, 2026)
- Risk-controlled decisions for extreme-precipitation warnings in general (arXiv:2609.14821, 2026)

**Added after the repeat search of 26 December 2026** (terms in `SOURCES.md`)
- **Closest to our forecast model:** calibrated chances of at least 64.5 and 115.6 mm for 641 districts of India from the same GEFSv12 reforecast and IMD grid, with LightGBM and held-out tests (`saransh2809/SIH26080-Rainfall-Regime`, 2026)
- GEFSv12 heavy-rain chances and district products together with IMERG-IMD reliability checks, on July 2018 only (`AlanSajiArayani/Regime-Aware-Monsoon-Rainfall-Intelligence_`, 2026)
- Verification of heavy-rain forecasts over India that also tests how far the conclusions depend on the choice of record (arXiv:2612.10419, 2026)
- The choice of record can change model rankings, shown for climate models (Kotlarski and others, 2017)

**Your contribution, in safe wording**

> A multi-season test of whether heavy-rain probabilities and alerts for Kerala's districts still hold when the rainfall records disagree, with a method that trains more cautiously on disputed days and borrows from similar districts only when that helps.

**One line:** "I tested whether heavy-rain alerts can be trusted when even the rainfall records disagree."

Say "I did not find an existing project combining these" only if you have repeated the search yourself. Do not say "first" or "never done before".

**Search repeated on 26 December 2026.** No project combining these was found. The first two added items come close, so always name them when asked "Is this new?".

## 9. Known limits

- A 0.25 degree cell is roughly 28 km wide. It cannot show a single hillside.
- Gauges change over time and are sparse in hills. The IMD grid is an estimate, not perfect truth.
- IMERG uses satellite data with monthly gauge correction, so it is not fully independent of gauges, and it can underestimate Western Ghats rain.
- Five ensemble members give a coarse picture of uncertainty.
- A cell can belong to two districts, so neighbouring districts share data.
- Census 2011 boundaries are used throughout.
- Reforecasts end in 2019. The 2024 Wayanad disaster is **not** in the main data. Phase 11 covers it as an optional extra.

## 10. Final deliverables

1. Repeatable data pipeline with tests
2. Results table and charts for the locked test
3. Dashboard replaying August 2018 and August 2019, showing forecast chance, alert and what happened
4. README and a short technical report, including failures
5. Resume lines filled in from real results only
