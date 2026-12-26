# Old and new commit IDs

The history of this repository was rewritten once, on 26 December 2026. Commit messages were cleaned (co-author lines removed) and internal notes were taken out of every commit. **Code, tests, results and all other files were unchanged, and so were the authors and dates.** `src`, `scripts` and `tests` were compared in every commit and are identical.

Rewriting gives every commit a new ID. The test plans and result files still name the old IDs, because they were locked before each test and are not edited. This table links the two.

| Old ID, as cited | New ID | Date (India) | Commit | Cited in |
|---|---|---|---|---|
| `515eab149fb04f8958d210d92921f4f141a0503c` | `4c7a47fb45282cea313ffa828f41f495876dbe22` | 2026-12-26 19:28 | Record the Strong signal plan and pass rule before running it | `docs/DECISIONS.md` |
| `c150fdd9caeb4dcb6a05b344bd374ba71a297f22` | `70160cdd2ad14ced879f51582c27538c36e7c8a3` | 2026-12-26 19:50 | Record the 2021-2025 test plan and verdict rules before download | `docs/DECISIONS.md` |
| `5c9d0de6c732352e7d2325e9036166065b927660` | `02da2a311b3f8f4e8d9cece1f524ad5710641b56` | 2026-12-26 16:56 | Build 2010-2019 extra fields; audits pass; verdict rules fixed before the final test | `docs/TEST_LOCK.md` |
| `aeec711104c3f3b1b38b1586d95a3bc8a7d3c2dc` | `c08be7008f60330ccecfe22fbcc6c54ac8147fc7` | 2026-12-26 16:58 | Lock the final test | `docs/DECISIONS.md`, `docs/TEST_LOCK.md`, `reports/final/run_info.json`, `reports/final/started.txt` |
| `cb63a52079b8736895830200540d70cfe4c07506` | `34b14d5321829f13684a97a085afcdccbffb95d0` | 2026-12-26 22:20 | Phase 11: 2021-2025 inputs complete and checked; input shift table saved before the lock | `docs/TEST_LOCK_2021_2025.md` |
| `74b8586b0867d8dce6f25de222cb9445e5b8f088` | `d005e814c4f3e953ed1c5883cc0504570faa5bf2` | 2026-12-26 22:21 | Lock the 2021-2025 test | `docs/TEST_LOCK_2021_2025.md`, `reports/final_2021_2025/started.txt` |

The tag `final-test-2010-2019` points to the new ID of `aeec711`.

## Repeating the 2010-2019 test

`scripts/final_test.py` compares the code with the old commit ID written in `docs/TEST_LOCK.md`. A new copy of this repository does not hold that ID, so tell git once which commit replaced it:

```powershell
git replace -f 5c9d0de6c732352e7d2325e9036166065b927660 02da2a311b3f8f4e8d9cece1f524ad5710641b56
```

The check then works as before: it passes at the tag and still refuses if any code was changed.
