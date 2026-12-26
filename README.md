# Kerala Heavy-Rain Risk Forecaster

I tested whether heavy-rain alerts for Kerala can be trusted when even the rainfall records disagree.

> This is a student research prototype, not a warning system. For real warnings, follow the India Meteorological Department (IMD) and the Kerala State Disaster Management Authority (KSDMA).

## The problem

A normal rain forecast does not say how likely a dangerous day is. The records used to check forecasts also disagree. In my 2010-2019 test, about half of the heavy-rain events in one record are not in the other.

I turn NOAA forecasts into a chance of heavy rain for each of Kerala's 14 districts, about one day ahead. Heavy rain means gridded rainfall of at least 64.5 mm in a day. I then set an alert level that targets a 10% miss rate, and score it against two records separately: IMD (rain gauges) and NASA IMERG (mostly satellite).

## Results

I fixed each test plan before running it, and ran each test once. Both cover June to September. The model is LightGBM. Brackets are 95% intervals, and an episode is a group of heavy-rain days close together.

| | 2010-2019, IMD | 2010-2019, IMERG | 2021-2025, IMD | 2021-2025, IMERG |
|---|---|---|---|---|
| Heavy-rain events / episodes | 1,453 / 116 | 1,543 / 131 | 783 / 56 | 772 / 61 |
| Brier skill over the usual rate for the season | 24.9% [19.1%, 30.1%] | 13.8% [8.0%, 19.1%] | 22.9% [16.7%, 28.8%] | 12.2% [5.9%, 19.2%] |
| Brier skill over a simple corrected forecast | 4.5% [1.3%, 7.4%] | 2.7% [-0.3%, 5.5%] | 9.4% [5.2%, 13.1%] | 5.8% [2.9%, 8.6%] |
| Miss rate per episode (target 10%) | 9.6% [4.7%, 15.4%] | 10.1% [6.1%, 14.5%] | 15.1% [8.6%, 22.4%] | 13.9% [7.6%, 20.8%] |
| False alarm ratio (share of alerts that were false) | 86.2% | 85.6% | 83.5% | 83.9% |

What worked: the chances clearly beat the usual rate for the season in both tests, against both records.

What did not work:

- The 10% target was met only once, on 2010-2019 against IMD. On 2021-2025 it was missed against both records, though the intervals still include 10%.
- There are far too many alerts. In 2010-2019 there was one on 59% of season days, and about 6 in 7 were false.
- The gain over a simple correction is small, and in 2010-2019 it is not clear against IMERG.
- My two main ideas gave no clear gain: softer training labels when the records disagree, and borrowing data from similar districts. Borrowing is published work by others, not my idea.

After the first test I added a stricter alert, called Strong signal, for a chance of at least 29.8%. On 2021-2025 its false alarm ratio was 36.4% [28.7%, 45.6%] against IMD and 49.7% [40.4%, 60.7%] against IMERG. Both are within its 50% limit, but the IMERG interval goes past it. It also missed 84.3% and 84.8% of heavy rain per episode, so no Strong signal never means safe.

The [report](reports/REPORT.md) has the full results, the charts and the failures.

## How to run it

You need Python 3.11 or newer. On Windows:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements-lock.txt
pip install -e . --no-deps
pytest -q
```

The saved results are in `reports/final/` and `reports/final_2021_2025/`. Section 11 of the [report](reports/REPORT.md) covers Linux, a small data sample, the dashboard and repeating the 2010-2019 test. The full data download is large, about 41 GB for forecast rain alone.

## Data

| Data | Source | Terms |
|---|---|---|
| Daily rainfall | [IMD](https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html), Pai and others (2014), through [IMDLIB](https://github.com/iamsaswata/imdlib) | Non-commercial, with credit |
| IMERG V07 Final rainfall | [NASA GPM](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) | Free to use |
| GEFSv12 forecasts | NOAA: [2000-2019](https://registry.opendata.aws/noaa-gefs-reforecast/) and [2021-2025](https://registry.opendata.aws/noaa-gefs/) | Open, with credit |
| District borders | [DataMeet, Census 2011](https://github.com/datameet/maps/tree/master/Districts) | CC BY 2.5 India |
| Terrain | [NOAA ETOPO 2022](https://doi.org/10.25921/fd45-gt74) | CC0 1.0 |

My code is under the [MIT licence](LICENSE). The licence does not cover the data. Some tables hold short IMD extracts, listed in [DATA_NOTICE.md](DATA_NOTICE.md).

## Limits

- A grid cell is about 28 km wide. It cannot show a hillside, a flood or a landslide.
- Both rainfall records are estimates, and IMERG also uses some gauges.
- The 10% target is an average, not a promise. In 2015 the miss rate against IMD was 34.1%, from only 11 episodes.
- For 2021-2025 I had to use NOAA's live forecasts, but the model learned from NOAA's re-run of past forecasts. The years and the source changed together, so I cannot say which one raised the miss rate.
- Evidence for very heavy rain (115.6 mm or more) is limited.

## More detail

- [docs/SPEC.md](docs/SPEC.md): definitions and method
- [docs/DECISIONS.md](docs/DECISIONS.md): each choice and why I made it
- [docs/TEST_LOCK.md](docs/TEST_LOCK.md) and [docs/TEST_LOCK_2021_2025.md](docs/TEST_LOCK_2021_2025.md): the two test plans and their results
- [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md): columns of the model table
- [docs/SOURCES.md](docs/SOURCES.md): sources and how I checked them
- [docs/COMMIT_MAP.md](docs/COMMIT_MAP.md): old and new commit IDs
