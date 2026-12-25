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

## Phase status

| Phase | Status | Evidence |
|---|---|---|
| 0 | checks done, awaiting review (2026-12-25) | Python 3.14.6; 23 tests passed; ruff clean; lead 2 example matches SPEC section 4. Contradictions reported, fixes applied later the same day, see the log |
| 1 | done, Gate A approved (2026-12-25) | `reports/imd_yearly_checks.csv`, `reports/imd_over_500mm.csv`, `reports/gate_a.csv`, `reports/gate_a.png` |

## Gate results

- Gate A (enough episodes): PASS by the SPEC rule at 64.5 mm (fewest 29 episodes in any window with a 2-day gap). Approved by the owner on 2026-12-25
- Gate B (dates line up):
