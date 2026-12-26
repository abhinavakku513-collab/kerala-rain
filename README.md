# Kerala Heavy-Rain Risk Forecaster

**I tested whether heavy-rain alerts can be trusted when even the rainfall records disagree.**

> This is a research prototype by a student, not a warning system. For real warnings, follow the India Meteorological Department (IMD) and the Kerala State Disaster Management Authority (KSDMA).

## The problem

A rain forecast gives one number for a district. It does not say how likely a dangerous day is. The rainfall records used to judge forecasts also disagree about which days had heavy rain: in the test years, about half of the heavy-rain events in one record are not in the other.

This project turns past weather forecasts into the chance of **heavy rain** (gridded rainfall of at least 64.5 mm in a day) for each of Kerala's 14 districts, about one day ahead. It picks an alert level that targets a 10% miss rate. Then it checks the answer against two records, IMD (rain gauges) and NASA IMERG (mostly satellite), separately.

## Main result

One locked test on June to September 2010-2019, run once: 17,080 district-days, with 1,453 heavy-rain events in 116 separate rain episodes (IMD), or 1,543 events in 131 episodes (IMERG). Brackets are 95% intervals.

| Question | Judged by IMD (main record) | Judged by IMERG |
|---|---|---|
| Better than the usual rate for the time of year? (Brier skill) | Yes, clearly: 24.9% [19.1%, 30.1%] | Yes, clearly: 13.8% [8.0%, 19.1%] |
| Better than a simple corrected forecast? (Brier skill) | Yes, slightly: 4.5% [1.3%, 7.4%] | No clear difference: 2.7% [-0.3%, 5.5%] |
| Miss rate per episode, when targeting 10% | 9.6% [4.7%, 15.4%]: met | 10.1% [6.1%, 14.5%]: above target, not clearly |
| False alarm ratio (share of alerts that were false) | 86.2% | 85.6% |

**In plain words:** the chances are useful, but the alerts are not ready for use. Missing few events meant an alert on 59% of season days, and about 6 in 7 alerts were false. The gain over a simple method is small, and it does not clearly hold with the second record.

![Measured miss rate, share of alerts that were false, and alert days for four miss-rate targets](reports/final/alert_tradeoff_64.png)

*What each miss-rate target costs. The middle panel is the false alarm ratio. Missing less always means more alerts and more false alarms.*

**What did not work:** borrowing training data from similar districts gave no clear gain. Training on softer labels when the records disagree gave no clear gain against IMD in development, so it was not taken into the final test. The full story, with failures, is in [reports/REPORT.md](reports/REPORT.md).

## How to run it

You need Python 3.11 or newer. The exact versions below were installed on Windows with Python 3.14.

**1. Install and test**

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest -q
ruff check .
```

On Linux, use `python3 -m venv .venv && source .venv/bin/activate`, then `pip install -e ".[dev]"`. If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. The one skipped test belongs to the dashboard, which has its own environment.

**2. Try a small data sample**

```powershell
python scripts/get_boundaries.py
python scripts/get_etopo.py
python scripts/get_gefs.py --limit 3
```

This fetches the district borders, the terrain and 3 forecast dates, about 55 MB in all. The last command should end with `ok 3` and `not reached 2457`: it stopped early, as asked. It also rewrites `reports/gefs_download_log.csv`. Undo that with `git checkout -- reports/gefs_download_log.csv`.

**3. Look at the results.** All result tables and charts are in `reports/final/`.

**4. Dashboard.** It needs `reports/final/predictions.parquet`. That file is not in this repository, so a fresh copy must do step 5 first.

```powershell
py -m venv .venv-app
.venv-app\Scripts\python -m pip install -r requirements-app.txt
.venv-app\Scripts\python -m pip install -e . --no-deps
.venv-app\Scripts\python -m streamlit run app/dashboard.py
```

**5. Repeat everything (optional).** This downloads about 41 GB of forecast rain and about 22 GB of moisture and wind fields, and keeps only the cropped region. IMERG needs a free Google Earth Engine account and `pip install -e ".[truth]"`. Run in this order:

```powershell
python scripts/get_imd.py
python scripts/get_boundaries.py
python scripts/check_imd.py
python scripts/get_etopo.py
python scripts/get_imerg.py
python scripts/add_imerg.py
python scripts/get_gefs.py
python scripts/check_gefs.py
python scripts/build_table.py
python scripts/get_extra.py
python scripts/build_extra.py
python scripts/get_extra.py --test-years
python scripts/build_extra.py --test-years
python scripts/final_test.py --unlock "unlock the test" --into reports/rerun
```

The last command repeats the saved test in a new folder and changes no saved result. On a fresh copy it ends with a missing-file message for `raw_predictions.parquet`, after the tables are saved. Compare `reports/rerun` with `reports/final`, and copy its `predictions.parquet` into `reports/final` for the dashboard. The rerun was checked on the original computer, where every prediction matched. The full download from zero on a second computer has not been tried.

## Limits

- **Coarse map.** One grid cell is about 28 km wide. It cannot show a hillside or predict a landslide or flood.
- **No perfect record.** Both rainfall records are estimates, and IMERG also uses some gauges.
- **Too many alerts.** The false alarm ratio is about 86%.
- **The target is an average, not a promise.** Single years varied widely. The worst, 2015 against IMD, had a miss rate of 34.1% from only 11 episodes.
- **Very heavy rain (115.6 mm or more) has limited evidence,** and there is no miss-rate result for it. 204.5 mm or more is counted only.
- **The data end in 2019.** The 2024 Wayanad disaster is not included.

## Data credits

| Data | Source | Terms |
|---|---|---|
| Daily gridded rainfall | [India Meteorological Department](https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html), Pai and others (2014), through [IMDLIB](https://github.com/iamsaswata/imdlib) | Non-commercial use, with credit. The full data are not here; the script downloads them. Short extracts are included, see below |
| IMERG V07 Final | [NASA GPM, through Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) | Free to use |
| GEFSv12 reforecast | [NOAA, through AWS Open Data](https://registry.opendata.aws/noaa-gefs-reforecast/) | Open, with attribution |
| District borders | [DataMeet, Census 2011](https://github.com/datameet/maps/tree/master/Districts) | CC BY 2.5 India |
| Terrain | [NOAA ETOPO 2022](https://doi.org/10.25921/fd45-gt74) | CC0 1.0 |

**IMD extracts.** A few tables in `reports/` hold short extracts of IMD rainfall, included for non-commercial research with credit to IMD. [DATA_NOTICE.md](DATA_NOTICE.md) lists them and the terms.

The idea of borrowing data from similar places is published work by others. See the related work in the [report](reports/REPORT.md).

## Licence

My code is under the [MIT licence](LICENSE). The licence does **not** cover the IMD extracts or other third-party data, which stay under their owners' terms. See [DATA_NOTICE.md](DATA_NOTICE.md).

## Where things are

| Path | What it holds |
|---|---|
| [reports/REPORT.md](reports/REPORT.md) | Technical report |
| `reports/final/` | Saved results of the one final test |
| `reports/report_numbers.csv` | Each result number in this page, the report and the interview notes, with its source file |
| [docs/SPEC.md](docs/SPEC.md) | Definitions and method |
| [docs/TEST_LOCK.md](docs/TEST_LOCK.md) | The test plan, fixed before the test, and its result |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Every choice, with the reason |
| [docs/INTERVIEW.md](docs/INTERVIEW.md) | Likely questions with short answers |
| `src/kerala_rain/`, `scripts/`, `tests/`, `app/` | Code, tests and dashboard |
