# Decision log

Add a row for each real choice. Newest at the bottom.

| Date | Choice | Reason | Alternatives | Phase |
|---|---|---|---|---|
| 2026-12-25 | Main forecast is lead 2 (hours 27-51) | Lead 1's window opens only 3 hours after the forecast starts, so it gives no useful notice | Lead 1 | Setup |
| 2026-12-25 | June to September only | Main monsoon season; keeps the download manageable | Add October to December later | Setup |
| 2026-12-25 | Tune on 2000-2009, test once on 2010-2019 | Prevents tuning on the test, and still includes 2018 and 2019 | One fixed split | Setup |
| 2026-12-25 | Version 2: add IMERG as a second record and make record disagreement the main question | Borrowing from similar districts is already published; Kerala's records disagree on extremes | Keep version 1 | Setup |
| 2026-12-25 | Fixed the issues found in the first Phase 0 run: Gate A needs 10 episodes, districts chosen by state and name, ordering after calibration, missing values refused | Found by the Phase 0 review | Leave as notes | 0 |

## Phase status

| Phase | Status | Evidence |
|---|---|---|
| 0 | checks done, awaiting review (2026-12-25) | Python 3.14.6; 23 tests passed; ruff clean; lead 2 example matches SPEC section 4. Contradictions reported, none fixed yet |

## Gate results

- Gate A (enough episodes):
- Gate B (dates line up):
