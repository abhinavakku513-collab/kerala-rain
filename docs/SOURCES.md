# Sources and checks

Checked on 25 December 2026. "Read" means the page or file itself was opened. "Excerpt" means only a search extract was seen, so read the original before citing it.

## Data

| Source | Confirmed | Licence or terms | Check |
|---|---|---|---|
| [GEFSv12 reforecast, NOAA description](https://noaa-gefs-retrospective.s3.amazonaws.com/Description_of_reforecast_data.pdf) | 2000-2019, 00 UTC start, 5 members daily and 11 weekly, GRIB2, 0.25 degree 3-hourly to day 10, 3-hour and 6-hour rain buckets | Open to the public; NOAA asks for attribution | Read |
| [Bucket listing](https://noaa-gefs-retrospective.s3.amazonaws.com/?list-type=2&prefix=GEFSv12/reforecast/2006/2006091500/p01/) | One gap in our 2,460 start dates: `Days:1-10/apcp_sfc_2006091500_p01.grib2` is absent and only its `.idx` exists | As above | Read, 2026-12-26 |
| [AWS registry entry](https://registry.opendata.aws/noaa-gefs-reforecast/) | Same coverage and the open-use terms | As above | Read (registry source file) |
| [Community notes on the bucket](https://github.com/KnownStormChaser/master-weather-model-list/blob/main/models/ensemble_models/global/usa/gefs.md) | Exact path layout, about 27 MB per rain file, `.idx` files, one 2010-07-01 run misfiled under `2020/` | Not needed | Read; not an official source |
| [IMD 0.25 degree rainfall](https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html) | 135 x 129 grid from 6.5N 66.5E, millimetres, 1901 onwards | Page carries an accuracy disclaimer | Read |
| [Earth Engine copy of the IMD data](https://developers.google.com/earth-engine/datasets/catalog/IMD_RAINFALL) | **Date label marks the end of the 24 hours**, 03 UTC to 03 UTC; gauge density varies | Non-commercial; acknowledge IMD; cite Pai et al. (2014) | Read |
| [IMDLIB](https://github.com/iamsaswata/imdlib) | Version 0.4.0 installs; `imd.load('rain', y1, y2)`; missing values become NaN | MIT (the code, not the data) | Read; library installed, data not downloaded |
| [DataMeet districts](https://github.com/datameet/maps/tree/master/Districts) | 641 districts, EPSG:4326; all 14 Kerala and 19 helper names match `config.py` | CC BY 2.5 India | Downloaded and tested |
| [ETOPO 2022](https://www.ncei.noaa.gov/products/etopo-global-relief-model) | 60 arc-second surface height; DOI 10.25921/fd45-gt74. Our region was cut out by NOAA's OPeNDAP server (`scripts/get_etopo.py`): 960 x 840 points, metres above EGM2008 | CC0 1.0 | Page: excerpt. Data: downloaded and checked, 2026-12-26 |
| [IMD forecasting manual](https://mausam.imd.gov.in/imd_latest/contents/pdf/forecasting_sop.pdf) | 64.5, 115.6 and 204.5 mm limits | Not needed | Read, 2026-12-26. Replaces a press release link that now gives "404 not found" |

**District files:** `https://raw.githubusercontent.com/datameet/maps/master/Districts/Census_2011/2011_Dist.shp` (also `.shx`, `.dbf`, `.prj`). Name column `DISTRICT`, state column `ST_NM`.

**Cite for IMD data:** Pai D.S., Latha Sridhar, Rajeevan M., Sreejith O.P., Satbhai N.S., Mukhopadhyay B. (2014). MAUSAM 65(1), 1-18. doi:10.54302/mausam.v65i1.851

Do not upload raw IMD data to GitHub. Share the download script instead.

## Added in version 2

| Source | How it is used | Check |
|---|---|---|
| [IMERG V07 on Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) | Second rainfall record. Half-hourly, mm per hour, about 0.1 degree; final step uses monthly gauges; free to use. First image 1998-01-01; every half-hour of 1999-2019 is present and `permanent` (Final) | Read, and the collection itself counted |
| [Kerala rainfall extremes project](https://github.com/eldho-joshy/kerala-rainfall-extremes) | Evidence that records disagree: only 4 of 14 districts agree on yearly 7-day extremes. Uses CHIRPS, IMD and ERA5-Land, not IMERG | Read; a personal project, not peer reviewed |
| [Rainfall datasets in the Western Ghats](https://www.authorea.com/doi/full/10.22541/au.170602005.51700650/v1) | States that IMD grids underestimate high-altitude rain | Excerpt; preprint |
| [Topographical similarity for rain, arXiv:1912.11827](https://arxiv.org/abs/1912.11827) | Closest earlier version of the borrowing idea, and the pretest. Says heavy rain is not well handled | Read through a page summary |
| [Lerch and Baran, arXiv:1509.03521](https://arxiv.org/abs/1509.03521) | Similarity-based borrowing (wind) | Excerpt |
| [Hamill and Scheuerer 2018](https://journals.ametsoc.org/view/journals/mwre/146/12/mwr-d-18-0147.1.xml) | Supplemental locations for rain | Excerpt |
| [NOAA GEFSv12 quantile mapping](https://repository.library.noaa.gov/view/noaa/53339/noaa_53339_DS1.pdf) | Later method that dropped supplemental locations | Excerpt |
| [Angus et al. 2024](https://nora.nerc.ac.uk/id/eprint/537032/) | EMOS against quantile mapping for heavy rain in India; reason for the CSGD baseline | Excerpt |
| [Scheuerer and Hamill 2015](https://www.researchgate.net/publication/282394146_Statistical_Post-Processing_of_Ensemble_Precipitation_Forecasts_by_Fitting_Censored_Shifted_Gamma_Distributions) | Source of the CSGD distribution | Excerpt |
| [Time-lagged ensembles, AMS 2024](https://ams.confex.com/ams/104ANNUAL/webprogram/Paper438798.html) | Reason to test the previous day's members | Excerpt; US study |
| [Non-exchangeable conformal risk control, arXiv:2310.01262](https://arxiv.org/abs/2310.01262) | Recency-weighted alert level | Excerpt |
| [Conformal prediction for AI weather forecasts, arXiv:2606.19642](https://arxiv.org/abs/2606.19642) | Shows adaptive methods help extreme rain only slightly | Read through a page summary |
| [Economic value of ensembles, Zhu et al.](https://www.emc.ncep.noaa.gov/gmb/ens/papers/econval.pdf) | Relative value measure | Excerpt |
| [Several rainfall records for verification, arXiv:2609.31775](https://arxiv.org/abs/2609.31775) | Shows that scoring against several records is not new in general | Excerpt |

## Methods and related work

| Source | Why it matters | Check |
|---|---|---|
| [Conformal Risk Control, arXiv:2208.02814](https://arxiv.org/abs/2208.02814) | The alert-level method; covers false negative rate | Excerpt |
| [arXiv:2609.14821](https://arxiv.org/abs/2609.14821) | Risk-controlled extreme-precipitation warnings already exist; no mention of India or districts found | Read through a page summary |
| [Ashrit et al. 2020](https://rmets.onlinelibrary.wiley.com/doi/10.1002/met.1906) | District probabilities for Kerala in the August 2018 event | Excerpt; the page would not open |
| [Terrain-aware WRF and ML, 2026](https://link.springer.com/article/10.1007/s00704-026-06743-5) | ML correction for the 2018 Kerala event | Excerpt |
| [GEFS post-processing for India, 2021](https://www.sciencedirect.com/science/article/abs/pii/S0022169421004789) | Shows that correcting Indian rain forecasts is not new | Excerpt |
| [GEFSv12 monsoon skill, 2022](https://journals.ametsoc.org/view/journals/wefo/37/7/WAF-D-21-0184.1.xml) | Same reforecast data, evaluated over India | Excerpt |
| [WeatherEx Kerala evaluation, arXiv:2608.08563](https://arxiv.org/abs/2608.08563) | Recent Kerala system; one event; no probabilities reported | Read through a page summary |
| [Claude Code skills](https://code.claude.com/docs/en/skills) | Folder and header format used here | Read |

## Not confirmed: check these yourself

1. **No real rainfall or forecast file was opened** while making this pack. Phases 1 and 2 do that.
2. Resolved in Phase 2: the `.idx` text is what `parse_idx` expects, for example `10:4029382:d=2005070100:APCP:surface:24-30 hour acc fcst:ENS=low-res ctl`. Real lines are now in `tests/test_gefs.py`.
3. How long after 00 UTC a GEFS run becomes available. Needed before claiming a real notice time.
4. Resolved in Phase 2: lead 2 needs about 22 GB, close to the 25 GB estimate; leads 2 and 3 need about 41 GB (`reports/gefs_projection.csv`).
5. Whether enough extreme episodes exist (Gate A).
6. Resolved in Phase 1B: IMERG covers all of 2000. The catalogue page still gives two different start dates.
7. Whether CSGD, extra members or moisture inputs help here. They are tests, not promises.
8. That nobody has published this exact combination. Repeat the search before making any novelty claim.

## Phase 10 checks, 26 December 2026

**References in `reports/REPORT.md`.** Every link was requested. Title, authors and year come from the page itself, or, where the publisher blocks automated visits, from its DOI record at Crossref (marked "record" in the report). Abstracts and project pages were read, not every full paper.

| Result | Sources |
|---|---|
| Page opened and confirmed | arXiv 1509.03521, 1912.11827, 2208.02814, 2609.14821, 2609.31775, 2612.10419; Angus and others 2024; Pai and others 2014; LightGBM (NeurIPS 2017); the three GitHub projects; the data pages |
| Page blocked or down, DOI record confirmed | Hamill and Scheuerer 2018; Scheuerer and Hamill 2015; Ashrit and others 2020; Nageswararao and others 2022; Guan and others 2022; Athira and others 2026; Kotlarski and others 2017 |
| Could not be confirmed, so left out of the report | Authorea preprint on Western Ghats data sets; NOAA quantile mapping PDF; ScienceDirect S0022169421004789 |

**Repeat search for similar work.** Web search, 26 December 2026. Terms:

1. Kerala district heavy rainfall probability forecast machine learning GEFS reforecast post-processing
2. conformal risk control miss rate heavy rainfall warning district India monsoon
3. forecast verification sensitivity to rainfall observation dataset IMD gridded versus IMERG heavy rainfall forecasts India Western Ghats
4. observation uncertainty label disagreement gauge satellite training extreme precipitation machine learning post-processing soft labels similar locations supplemental
5. github Kerala heavy rain forecast district alert calibrated probability LightGBM IMD IMERG
6. heavy rainfall forecast verification "choice of reference" IMD IMERG alerts probability thresholds Kerala districts multi-season reforecast
7. GEFSv12 reforecast India district heavy rainfall probability 64.5 mm LightGBM calibration IMD gridded 2000-2019
8. conformal risk control false negative rate extreme precipitation warning forecast
9. heavy rainfall alerts Kerala districts miss rate false alarm ratio IMERG IMD disagreement forecast probability study
10. observational uncertainty in forecast verification precipitation reference dataset changes model ranking ensemble forecasts extreme

Close work found is listed in SPEC section 8. No project with the full combination was found. The search covered English pages only, and no paid literature database, so it can have missed work.
