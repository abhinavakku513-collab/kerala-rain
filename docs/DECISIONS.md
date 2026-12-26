# Decision log

Add a row for each real choice. Newest at the bottom.

| Date | Choice | Reason | Alternatives | Phase |
|---|---|---|---|---|
| 2026-12-25 | Main forecast is lead 2 (hours 27-51) | Lead 1's window opens only 3 hours after the forecast starts, so it gives no useful notice | Lead 1 | Setup |
| 2026-12-25 | June to September only | Main monsoon season; keeps the download manageable | Add October to December later | Setup |
| 2026-12-25 | Tune on 2000-2009, test once on 2010-2019 | Prevents tuning on the test, and still includes 2018 and 2019 | One fixed split | Setup |
| 2026-12-25 | Version 2: add IMERG as a second record and make record disagreement the main question | Borrowing from similar districts is already published; Kerala's records disagree on extremes | Keep version 1 | Setup |
| 2026-12-25 | Fixed the issues found in the first Phase 0 run: Gate A needs 10 episodes, districts chosen by state and name, ordering after calibration, missing values refused | Found by the Phase 0 review | Leave as notes | 0 |
| 2026-12-25 | If any cell of a district is missing on a day, the district value is missing | The missing cell could hold the maximum, and zero would be invented. No study cell is missing in 2000-2019, so this costs nothing | Use the remaining cells; count missing as zero | 1 |
| 2026-12-25 | District mean gives each qualifying cell the same weight | Simple, and uses the same cells as the maximum. SPEC does not define the mean | Weight by share of the cell inside the district | 1 |
| 2026-12-25 | Keep the 550 mm value at 14.5N 74.5E on 11 Aug 2007 (Uttara Kannada, a helper district), but flag it | Neighbouring cells average only 36 mm, so it may be an error, but nothing available proves it. It is not a Kerala cell, so Gate A is unaffected | Remove or cap it. Compare with IMERG in Phase 1B | 1 |
| 2026-12-25 | APPROVED by the owner: main threshold 64.5 mm (heavy rain). 115.6 mm is secondary, limited evidence; 204.5 mm is counts only, with no model or miss-rate target | Highest threshold with at least 10 episodes in every window once consecutive days are joined. 115.6 mm falls below 10 in two windows (2010-2012, 2011-2013), so it is reported as limited evidence | 115.6 mm with gap 0, which counts one storm several times | 1 |
| 2026-12-25 | APPROVED by the owner: episode gap of 2 days | Already the SPEC definition, claims the least independent evidence, and still passes easily (fewest 29). Weakness: it merges up to 23 days, and in 2000-2009 an event was no more likely than usual after one quiet day | Gap 1 (fewest 39, longest 17 days), also defensible with the same threshold; gap 0 rejected | 1 |
| 2026-12-25 | REQUIRED: run Phase 6 with and without the 550 mm value (Uttara Kannada, 11 Aug 2007) and report both | It looks doubtful and sits in a helper district, so borrowing results must not depend on it | Run once with the value kept | 1, for 6 |
| 2026-12-25 | Applied the 14 Phase 0 review fixes: bad numbers refused in CSGD and rain totals, unfair IMERG limits refused, absent or missing days refused in Gate A, wording and test rules clarified | Found by the Phase 0 review; most had not been applied before | Leave as notes | 0 |
| 2026-12-25 | Minimum weighted evidence is the larger of 10 and `alerts.min_episodes(alpha)` | Keeps recency weighting to the same standard as Gate A | Use the mathematical minimum alone (9 for a 10% target) | 0, for 7 |
| 2026-12-25 | Use only IMERG images marked `permanent` (Final run), band `precipitation` | SPEC names the Final product, and the collection also holds Late-run images. All 2000-2019 images are `permanent` | Accept any status | 1B |
| 2026-12-25 | Sum the 48 half-hours on Earth Engine, then average 0.1 degree pixels to IMD cells locally, weighting each pixel by its overlap | The two grids do not nest: a cell covers 2.5 x 2.5 pixels. Local averaging can be tested exactly and keeps the fine data | Average on Earth Engine; use only pixels whose centre is inside | 1B |
| 2026-12-25 | A label is missing unless each of its 48 images exists once and every pixel has 48 valid values. A cell is missing if any contributing pixel is | A part-day total would look like a real, drier day. Nothing was missing in 2000-2019, so this costs nothing | Scale up part-days; treat gaps as zero | 1B |
| 2026-12-25 | APPROVED by the owner: download every month, not only June to September | Matches the IMD table and avoids a second download if October to December is added | June to September only | 1B |
| 2026-12-25 | Keep IMD and IMERG side by side in a new file, `district_daily_both.parquet` | Rerunning `check_imd.py` rewrites the IMD file and would remove the IMERG columns | Add columns to the IMD file | 1B |
| 2026-12-25 | For the 2000-2009 description only, set each IMERG limit from all of 2000-2009 | It describes the records and scores no model. From Phase 5, limits must be set again from each split's training years | Use one split's training years | 1B |
| 2026-12-25 | The 550 mm value (Uttara Kannada, 11 Aug 2007) stays, still flagged | IMERG's highest cell in that district that day is 16.8 mm. That adds doubt but proves nothing: IMERG is also far below IMD there on 8-10 Aug. Phase 6 still runs with and without it | Remove it because IMERG disagrees | 1B |
| 2026-12-25 | Save the raw 3-hour and 6-hour buckets for each start date, not only the 24-hour total | Any sum can be checked or redone without downloading again. About 0.2 MB a date | Save totals only | 2 |
| 2026-12-25 | Threads only fetch; one thread decodes | ecCodes 2.51.0 crashed here when several threads decoded together | Several processes | 2 |
| 2026-12-25 | Bucket tolerance is one storage step of the coarser bucket, read from each file. It replaces 0.5 mm | In the pilot a 6-hour bucket was at most 0.15 mm below its 3-hour bucket, never a full step (0.1 mm, sometimes 0.2). My first guess, half a step from each bucket, was too strict | Keep 0.5 mm | 2 |
| 2026-12-25 | Keep lead 1 although all 5 members share one 0-3 hour field | Found in all 124 pilot starts. That bucket is subtracted, and each member's 0-6 hour rain is consistent with it. Leads 2 and 3 do not use it. The reason was not confirmed with NOAA | Drop lead 1 | 2 |
| 2026-12-25 | No dates were moved, although shift -1 narrowly beat shift 0 for Kerala in 2005 alone | The fixed test (Kerala, lead 1, both years) gives shift 0. A date fault would move every area and year the same way, but the 33 districts give shift 0 in 2005 and a near tie of 0 and +1 in 2008 | Shift dates to suit one year | 2 |
| 2026-12-25 | APPROVED by the owner: Gate B | Shift 0 is highest for Kerala, lead 1, over 2005 and 2008 together. Still a caveat: in 2005 alone shift -1 was slightly higher (0.784 against 0.761). Phase 3 repeats the test on 2006-2009 with lead 2, and work stops if shift 0 does not win overall | Wait for more years before passing the gate | 2 |
| 2026-12-25 | APPROVED by the owner: download leads 2 and 3 | Ten members scored better than five against both records in the pilot, but on only 8 IMD episodes. Lead 3 stays a separate feature group and can be dropped if the development years do not support it | Lead 2 alone, about 22 GB instead of 41 GB | 2, for 3 |
| 2026-12-26 | Drop the whole start date 2006-09-15 as a known source gap (`gefs.KNOWN_GAPS`) | NOAA has only the index for member p01's 1-10 day rain file. None of the 497,431 file names listed for 2006 is the missing file, and no other year folder holds that date. SPEC defines the raw forecast as a share of 5 members, and mean, spread, maximum and minimum across them; 4 members would give that day a different meaning. The cost is small: neither affected rain day has a 64.5 mm Kerala event in IMD | Keep 4 members; copy a member (never); add p01's convective and non-convective rain, which matched the total within 0.12 mm in the 4 cases tested but is a derived value | 3 |
| 2026-12-26 | A known gap is skipped and reported as `source gap`; any other absent file still counts as an error | A new problem must not be hidden by the exception | Ignore every missing file | 3 |
| 2026-12-26 | Yearly files hold 24-hour totals by rain day; the raw buckets stay in the per-date files | Later phases need totals, and the sums can still be checked | Buckets in the yearly files | 3 |

## Phase status

| Phase | Status | Evidence |
|---|---|---|
| 0 | checks done, awaiting review (2026-12-25) | Python 3.14.6; 23 tests passed; ruff clean; lead 2 example matches SPEC section 4. Contradictions reported, fixes applied later the same day, see the log |
| 1 | done, Gate A approved (2026-12-25) | `reports/imd_yearly_checks.csv`, `reports/imd_over_500mm.csv`, `reports/gate_a.csv`, `reports/gate_a.png` |
| 1B | done, awaiting review (2026-12-25) | `reports/imerg_yearly_checks.csv`, `reports/imerg_shift_test.csv`, `reports/record_agreement.csv`, `reports/record_disagreements.csv`, `reports/record_yearly_extremes.csv`, `reports/record_agreement.png` |
| 2 | done, Gate B approved (2026-12-25) | `reports/gefs_pilot_log.csv`, `reports/gefs_timing.csv`, `reports/gefs_index_sizes.csv`, `reports/gefs_projection.csv`, `reports/gefs_shift_test.csv`, `reports/gefs_extra_members.csv`, `reports/gefs_pilot_reference.csv`, `reports/gate_b_*.csv`, `reports/gate_b_map.png` |
| 3 | done, awaiting review (2026-12-26) | `reports/gefs_download_log.csv`, `reports/gefs_dates_by_year.csv`, `reports/gefs_yearly_checks.csv`, `reports/gefs_redownload_check.csv`, `reports/gefs_shift_test_2006_2009.csv` |

## Gate results

- Gate A (enough episodes): PASS by the SPEC rule at 64.5 mm (fewest 29 episodes in any window with a 2-day gap). Approved by the owner on 2026-12-25
- Gate B (dates line up): PASS on the pilot. Kerala, lead 1, July-August 2005 and 2008: shift 0 highest at 0.691, next 0.626 at shift -1. Weak point: in 2005 alone shift -1 was slightly higher (0.784 against 0.761). Approved by the owner on 2026-12-25 with that caveat. Phase 3 repeated it on 2006-2009 with lead 2: shift 0 highest overall (0.721, next 0.607 at +1) and in each year. The 2005 result stands as a caveat
