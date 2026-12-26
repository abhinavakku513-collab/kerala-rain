# Kerala Heavy-Rain Risk Forecaster: start here

Turns past weather forecasts into the chance of heavy rain (gridded rainfall of at least 64.5 mm in a day) for each Kerala district, picks an alert level that targets a 10% miss rate, and tests whether the answer holds when rainfall records disagree.

| Level | Role |
|---|---|
| 64.5 mm or more (heavy) | Main target |
| 115.6 mm or more (very heavy) | Secondary, limited evidence |
| 204.5 mm or more (extremely heavy) | Counts only, no miss-rate target |

**Status:** Phases 0 to 7 done on development years (2006-2009); 2010-2019 is still locked. The plan for the one final test is in `docs/TEST_LOCK.md`. Gate A passed at 64.5 mm. Gate B passed on a four-month forecast pilot. The full forecast download is complete except one start date, 2006-09-15, which NOAA cannot supply in full. The model table has 80,487 rows.

## Set up

Use Windows or WSL, but not a OneDrive folder. Python 3.11 or newer is needed.

1. Extract the zip into a new folder, such as `C:\projects\kerala-rain`.
2. In VS Code, choose **File > Open Folder** and pick the folder that directly contains `CLAUDE.md`. If you open the folder above it, the skills will not load.
3. In the VS Code terminal:

   **Windows (PowerShell)**
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   pip install -e ".[dev]"
   pytest -q
   git init
   ```
   If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

   **WSL Ubuntu**
   ```bash
   sudo apt install -y python3-venv libgomp1
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   pytest -q
   git init
   ```
   Expect 140 passed. Without the `truth` extra, one is skipped.
4. Start Claude Code, type `/` and check that the eight project skills are listed.
5. Open `docs/PROMPTS.md`. Paste **one phase at a time**, starting with Phase 0.

## What is in here

| File | Purpose |
|---|---|
| `CLAUDE.md` | Rules Claude Code follows in every session |
| `docs/SPEC.md` | The full project: problem, method, tests, limits |
| `docs/GAPS.md` | What was missing in version 1, the evidence, the fix and what remains |
| `docs/PROMPTS.md` | Prompts for phases 0 to 11 (plus 1B), each with its own checks |
| `docs/SOURCES.md` | Every source, what was confirmed, and what was not |
| `docs/DECISIONS.md` | Log of choices, so you can explain them later |
| `docs/DATA_DICTIONARY.md` | Every column of the model table, and when it is known |
| `.claude/skills/` | Eight skills for downloads, dates, rainfall records, leakage, scoring, alerts, final test and phase checks |
| `src/kerala_rain/`, `tests/` | Tested starter code |

## Two gates before you invest time

- **Gate A (Phase 1):** are there enough separate heavy-rain episodes in Kerala? **Passed** at 64.5 mm.
- **Gate B (Phase 2):** do the forecast and rainfall dates really line up? **Passed** on the pilot; repeated on 2006-2009, where shift 0 won every year.

If either fails, stop and decide what to change. Do not build past a failed gate.

## Not a warning service

This is a student research project. For real warnings, use IMD and the Kerala State Disaster Management Authority.
