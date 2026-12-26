# Can heavy-rain alerts for Kerala be trusted when the rainfall records disagree?

*Technical report, December 2026. This is a student research prototype, not a warning system. For real warnings, follow IMD and KSDMA.*

## Summary

I built the chance of heavy rain (gridded rainfall of at least 64.5 mm in a day) for Kerala's 14 districts from past NOAA forecasts, and an alert level that targets a 10% miss rate. The method was fixed on 2006-2009 and tested once on 2010-2019, against two rainfall records: IMD (rain gauges) and NASA IMERG (mostly satellite).

- **The chances carry real information.** They clearly beat the usual rate for the time of year against both records.
- **The gain over a simple correction is small.** It is clear against IMD (4.5% better Brier score), but not against IMERG.
- **The 10% target was met against IMD (9.6%)** and was slightly above, not clearly, against IMERG (10.1%).
- **The price is too high for real use.** There was an alert on 59% of season days, and the false alarm ratio was about 86%.
- **My two main ideas did not win.** Softer labels on disputed days and borrowing from similar districts gave no clear gain.

## 1. Problem

A district officer must choose between a missed warning and a false alarm. A single rainfall number hides that choice, because it does not say how likely a dangerous day is.

There is a second problem. To judge a forecast you need to know what happened, and the rainfall records do not agree. In June to September 2000-2009, IMD had 1,459 heavy-rain events across Kerala's districts, and IMERG saw 742 of the same ones, even with a fair limit for each district.

I asked four questions:

1. Can corrected forecasts beat the raw forecast and simple statistics?
2. **Main question:** do the conclusions change with the rainfall record?
3. Does borrowing data from similar districts help?
4. When we target a 10% miss rate, what do we get on unseen years, and how many false alarms does it cost?

Floods, landslides and live warnings are outside this project.

## 2. Data

| Data | Use | Detail |
|---|---|---|
| IMD gridded rainfall [1] | Main record | Daily, 0.25 degree, from gauges |
| NASA IMERG V07 Final [2] | Second record | Half-hourly, 0.1 degree, mostly satellite with monthly gauge correction |
| NOAA GEFSv12 reforecast [3] | Forecast inputs | 5 members, one start a day at 00 UTC |
| DataMeet Census 2011 borders [4] | Districts | 14 in Kerala, 19 helper districts in the Western Ghats |
| NOAA ETOPO 2022 [5] | Terrain | Height, relief and distance to the coast |

All data cover June to September 2000-2019.

**Same 24 hours for everything.** An IMD date marks the *end* of a day that runs from 08:30 to 08:30 IST. I summed 48 half-hour IMERG images to that same day, and used forecast hours 27 to 51. For a forecast started on 14 August, that is the rain from 08:30 on 15 August to 08:30 on 16 August. To check the dates, I shifted one record against the other by up to two days. No shift gave the highest correlation for IMERG with IMD (0.81), and for the forecast with IMD in 2006-2009 (0.72).

**District value.** The highest rain among the grid cells with at least a quarter of their area in the district.

**Event and episode.** An event is one district on one day at or above the limit. Events at most 2 days apart anywhere in Kerala form one episode. Neighbouring districts and days share the same storm, so I count evidence in episodes. Every 3-year window from 2003-2005 to 2016-2018 has at least 29.

**A fair IMERG limit.** IMERG reads differently from gauges over the Ghats. Each district therefore gets its own IMERG limit, set on training years only, that gives about as many events as IMD. "Heavy rain" in IMERG means above that limit.

**Gaps.** NOAA lacks files for two start dates, 2006-09-15 and 2004-09-26. I left those dates out for every model and filled nothing. No date in 2010-2019 was lost.

## 3. Method

### 3.1 No look at the future

For each test year, the model trains on all years from 2000 up to four years before it. The three years in between set the alert level. For 2018: train on 2000-2014, set the alert on 2015-2017, test on 2018.

All choices were made on 2006-2009. The plan, the comparisons and the wording of each verdict were then written down in `docs/TEST_LOCK.md`, and the test ran once.

### 3.2 Models

| Model | What it does |
|---|---|
| Climatology | The district's usual event rate at that time of year |
| Raw forecast | Share of the 5 members at or above the limit |
| Corrected forecast | Logistic regression on the ensemble mean and spread |
| Simplified CSGD | A simple version of a published rain distribution method [6] |
| LightGBM [7] | Small decision trees on forecast rain, nearby and upwind rain, the previous day's forecast, recent observed rain, terrain and season |
| **Main model** | The same LightGBM plus moisture, storm energy (CAPE) and wind at 850 hPa |

The chances of the last four are corrected again (calibrated) with predictions for held-out training years.

### 3.3 Two ideas I tested

**Softer labels.** When IMD and IMERG disagree on a training day, use a value between yes and no.

**Borrowing from similar districts.** Train on 19 more districts and give each a weight by how similar its terrain and rain are to Kerala's. This is not my idea. It builds on published work on similar locations [8, 9, 10]. I added a safety check: borrow only when it helps on held-out training years.

On 2006-2009 neither idea clearly beat LightGBM on Kerala alone against IMD, so both are off in the main model. Borrowing went into the final test as a secondary comparison. Soft labels did not, so the final test says nothing about them.

**Moisture and wind** passed a rule fixed beforehand, but only just: change in Brier score -0.00133 [-0.00295, -0.00001]. Pairing the weeks differently would have failed the rule.

### 3.4 Alert level

An alert is given when the chance is at or above a level. Conformal risk control [11] picks that level from the three calibration years, so that the average share missed per episode is about 10%. It only works if future episodes are like past ones. That is a big "if" in a changing climate, so the measured miss rate always stands beside the target.

### 3.5 Scores

- **Brier score:** the average squared gap between the chance and what happened. Lower is better. *Brier skill* is the improvement over another method.
- **Miss rate per episode:** the share of an episode's events without an alert, averaged over episodes. This is what the target controls.
- **False alarm ratio:** false alarms divided by all alerts.

I do not report accuracy. Heavy rain is rare, so "never" would score very well and be useless.

The 95% intervals come from drawing whole calendar weeks again 2,000 times, with all districts kept together. I did it with 1-week and with 2-week blocks, and the wider one decides. If the interval of a difference includes 0, I write "no clear difference".

## 4. Results, 2010-2019

The test has 17,080 district-days: 1,453 events in 116 episodes for IMD, and 1,543 events in 131 episodes for IMERG.

### 4.1 Are the chances good?

| Model | Brier, IMD | Skill over climatology, IMD | Brier, IMERG | Skill over climatology, IMERG |
|---|---|---|---|---|
| Climatology | 0.0756 | 0 | 0.0765 | 0 |
| Raw forecast | 0.0738 | 2.5% | 0.0788 | -2.9% |
| Simplified CSGD | 0.0617 | 18.4% | 0.0682 | 10.9% |
| Corrected forecast | 0.0595 | 21.3% | 0.0678 | 11.4% |
| LightGBM | 0.0575 | 23.9% | 0.0658 | 14.0% |
| LightGBM with borrowing | 0.0573 | 24.3% | **0.0655** | 14.4% |
| **Main model** | **0.0568** | 24.9% | 0.0660 | 13.8% |

| Main model against | Record | Brier difference | Brier skill | Verdict |
|---|---|---|---|---|
| Corrected forecast | IMD (decides) | -0.00270 [-0.00481, -0.00064] | 4.5% [1.3%, 7.4%] | **clearly better** |
| Corrected forecast | IMERG | -0.00182 [-0.00386, 0.00020] | 2.7% [-0.3%, 5.5%] | no clear difference |
| Climatology | IMD (decides) | -0.01881 [-0.02645, -0.01208] | 24.9% [19.1%, 30.1%] | **clearly better** |
| Climatology | IMERG | -0.01054 [-0.01610, -0.00558] | 13.8% [8.0%, 19.1%] | clearly better |

By the rule fixed beforehand, IMD decides and the main model wins. The win over the corrected forecast is fragile, though. Without the flood years 2018 and 2019 it is not clear against IMD (-0.00200 [-0.00413, 0.00016]), but it is against IMERG (-0.00250 [-0.00476, -0.00030]).

**Most of the gain comes from correcting the forecast at all.** The raw forecast is barely better than climatology against IMD and worse against IMERG. A simple correction already gives 21.3% skill against IMD.

Average precision, which rewards ranking the heavy-rain days first, is 0.50 for the main model and 0.46 for the corrected forecast against IMD, where events are 8.5% of rows. Against IMERG it is 0.41 and 0.39, with events in 9.0% of rows.

### 4.2 Does "30%" mean 30%?

![Reliability of four models against both records](final/final_reliability_64.png)

*The main model is on the right, "With moisture and wind". "Neither" is the LightGBM without them. Every group shown has more than 20 cases.*

Against IMERG the main model's chances are close to what happened above 20%, and somewhat too low below that. Against IMD, chances above 20% are too low: when the model said about 24%, heavy rain happened 34% of the time.

### 4.3 The 10% target and its price

![What each miss-rate target costs](final/alert_tradeoff_64.png)

*The middle panel is the false alarm ratio. The dashed lines show an alert every day.*

| 10% target | IMD | IMERG |
|---|---|---|
| Miss rate per episode | 9.6% [4.7%, 15.4%] | 10.1% [6.1%, 14.5%] |
| Verdict | **met** | **above target, not clearly** |
| Share of all events missed | 3.6% | 5.5% |
| False alarm ratio | 86.2% | 85.6% |
| Alert days per district per season | 72.4 of 122 | 72.4 of 122 |
| False alarms per district per season | 62.4 | 62.0 |

The alert level is a chance of only 0.5% to 2.2%, depending on the year. This forecast can miss little only by alerting very often.

| Target | Measured miss rate, IMD | Measured miss rate, IMERG | False alarm ratio, IMD | Alert days per season |
|---|---|---|---|---|
| 5% | 2.7% | 3.8% | 88.6% | 90.3 |
| **10%** | 9.6% | 10.1% | 86.2% | 72.4 |
| 20% | 18.0% | 18.5% | 82.9% | 56.4 |
| 30% | 28.6% | 29.7% | 78.5% | 41.9 |

**The average hides bad years.** In 2015 the miss rate against IMD was 34.1% [4.9%, 66.7%], from 11 episodes. In 2012 it was 0%, from 10. For 2013-2019 alone it was 11.3% (IMD) and 9.4% (IMERG). Those years matter because the levels for 2010-2012 used years that had also guided the model choice.

**A simple method does about as well at alerts.** With the same target, the corrected forecast missed 7.5% per episode against IMD, with 77.4 alert days. The miss rates are not clearly different. The main model needs 5.0 fewer alert days per season, which is clear.

**Who could use such an alert?** Only someone for whom acting costs little compared with a missed event. The alerts are worth more than always or never acting when that cost is between 2% and 10% of the loss, and they do harm from 15%. I did not estimate real costs for Kerala.

### 4.4 Does the answer depend on the record?

**Partly.**

| Holds with both records | Changes with the record |
|---|---|
| The main model clearly beats climatology | The win over the corrected forecast is clear only against IMD |
| Borrowing gives no clear gain | The gain from moisture and wind is clear only against IMD |
| The false alarm ratio is about 86% | The lowest Brier score: main model (IMD), borrowing (IMERG) |
| The miss rate is near 10% | Whether 10% counts as met (9.6% or 10.1%) |

The last row shows how thin such a verdict is. The two miss rates are almost the same, and only the line between them differs.

**Agreed events are missed far less.**

| Heavy rain seen by | Events | Missed | Share missed |
|---|---|---|---|
| Both records | 760 | 12 | 1.6% |
| IMD only | 693 | 40 | 5.8% |
| IMERG only | 783 | 73 | 9.3% |

This is partly because agreed events tend to be clearer and larger. Agreement does not prove that either record is right.

### 4.5 Secondary comparisons

- **Moisture and wind:** clearly better against IMD, but tiny (-0.00073 [-0.00136, -0.00013]). No clear difference against IMERG.
- **Borrowing:** no clear difference against IMD (-0.00029 [-0.00094, 0.00025]) or IMERG (-0.00031 [-0.00089, 0.00023]). The safety check turned borrowing off in 4 of 10 years.
- **A doubtful 550 mm value** in a helper district (Uttara Kannada, 11 August 2007): leaving it out changed nothing clearly.
- **More weight on recent years** when setting the alert: no clear change in miss rate, and 0.9 more alert days per season.

### 4.6 Very heavy rain: limited evidence

At 115.6 mm or more, IMD has 273 events in 41 episodes. The main model is clearly better than the corrected forecast against IMD, but not against IMERG. There is no miss-rate result, because for two test years the calibration years held only 8 episodes, below the 10 I required.

At 204.5 mm or more there are only counts: 43 events in 9 episodes, 39 of them in 2018 and 2019.

## 5. Where it failed

**The worst misses were days the forecast did not see.** On 1 June 2015 IMD recorded 190 mm in Alappuzha. The five members averaged 9 mm there and the model gave 1.1%, just below that year's level of 1.7%. In all five of the worst misses, no member reached 64.5 mm, and IMERG did not show heavy rain either. A correction cannot add a storm that its input does not contain.

**Three of the five worst false alarms were close to the limit.** On 18 July 2018 the model gave Kasaragod an 84% chance. IMD recorded 57.9 mm there, just under the limit, and nine other Kerala districts had heavy rain.

**The big floods look better than they are.** On 15 August 2018 the model alerted in all 14 districts, and both records had heavy rain in all 14. But the model alerted on 242 of 434 district-days that month. Catching a famous flood is easy if you alert often.

**My ideas did not win.** The most original parts, softer labels and careful borrowing, gave no clear gain. The final model is a standard method with three more weather inputs.

## 6. Limits

- **Resolution.** A cell is about 28 km wide. It shows no single hillside, flood or landslide.
- **Records.** Gauges are sparse in the hills. IMERG also uses monthly gauges, so the two are not fully independent.
- **Few episodes.** Results for single years rest on 7 to 18 episodes and are weak.
- **Intervals.** An episode can cross a block border, so the intervals may be a little narrow.
- **Shared cells.** Neighbouring districts can share a grid cell.
- **Notice time.** The rain window opens 27 hours after the forecast start, but I did not confirm how long after the start a forecast is published. The real notice is shorter.
- **Old forecasts.** The data end in 2019. The Wayanad disaster of 2024 is not included, and newer forecast models were not tested.
- **Users.** No official has tried this or given feedback.

## 7. Related work, and what is mine

**Much of this exists already.**

- **Correcting heavy-rain forecasts over India:** Angus and others compared two methods for the monsoon [12]. Nageswararao and others studied the same NOAA forecasts over India [13].
- **The same forecasts, IMD data and LightGBM, for every district of India:** a 2026 student hackathon project gives calibrated chances of at least 64.5 and 115.6 mm, with held-out tests [14]. It is the closest work to my forecast model, and it covers a much larger area. In the documents I read (README, methodology and limitations) I found no scoring against a second rainfall record and no miss-rate target.
- **Both records and heavy-rain chances together:** another 2026 prototype checks IMERG against IMD and gives heavy-rain chances and district products, on July 2018 only [15].
- **Kerala:** Ashrit and others studied forecasts of the August 2018 rain [16]. Athira and others used machine learning with a fine-scale model over the Western Ghats [17]. A public benchmark compares rainfall records by Kerala district, without testing forecasts [18].
- **Judging forecasts with several records:** done over Africa [19]. A 2026 preprint over India also checks how far its conclusions depend on the record [20]. For climate models, the choice of record can change the ranking [21].
- **Similar locations:** Hamill and Scheuerer [8], Lerch and Baran [9], Friedli and others [10].
- **Risk-controlled extreme-rain warnings:** a general method was published as a preprint in 2026 [22].

**What I did:**

> A multi-season test of whether heavy-rain probabilities and alerts for Kerala's districts still hold when the rainfall records disagree, with a method that trains more cautiously on disputed days and borrows from similar districts only when that helps.

I repeated the search on 26 December 2026, with the terms listed in `docs/SOURCES.md`. I did not find an existing project combining these. Several come close, and a search can miss work, so I do not claim that this is new in any wider sense.

## 8. What I would do next

1. Test the frozen model on 2021-2025 forecasts, including July 2024 in Wayanad.
2. Use a larger or finer forecast ensemble. The worst misses come from the input, not from the correction.
3. Ask KSDMA or a district office which false alarm ratio they could accept, before choosing a target.

## 9. How to check this report

Every result number here is listed with its source in `reports/report_numbers.csv`. Most come from `reports/final/`. A separate script that shares no code with the project gives the same scores (`reports/final_recheck.csv`), and a second full run gave all 1,093,120 predictions exactly.

## References

Checked on 26 December 2026. "Record" means the publisher's page blocked my check, so title, authors and year were confirmed from the publisher's DOI record at Crossref. I read abstracts and project pages, not every full paper.

1. Pai D.S. and others (2014). Development of a new high spatial resolution (0.25° × 0.25°) long period (1901-2010) daily gridded rainfall data set over India and its comparison with existing data sets over the region. *MAUSAM* 65(1), 1-18. [doi:10.54302/mausam.v65i1.851](https://doi.org/10.54302/mausam.v65i1.851)
2. NASA. GPM IMERG Release 07, through [Google Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07).
3. NOAA. [GEFS Re-forecast](https://registry.opendata.aws/noaa-gefs-reforecast/), AWS Open Data. Described in Guan H. and others (2022), GEFSv12 Reforecast Dataset for Supporting Subseasonal and Hydrometeorological Applications, *Monthly Weather Review* 150(3), 647-665. [doi:10.1175/MWR-D-21-0245.1](https://doi.org/10.1175/MWR-D-21-0245.1) (record)
4. DataMeet. [Census 2011 district borders](https://github.com/datameet/maps/tree/master/Districts).
5. NOAA. ETOPO 2022. [doi:10.25921/fd45-gt74](https://doi.org/10.25921/fd45-gt74)
6. Scheuerer M., Hamill T.M. (2015). Statistical Postprocessing of Ensemble Precipitation Forecasts by Fitting Censored, Shifted Gamma Distributions. *Monthly Weather Review* 143(11), 4578-4596. [doi:10.1175/MWR-D-15-0061.1](https://doi.org/10.1175/MWR-D-15-0061.1) (record)
7. Ke G. and others (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). *NeurIPS*.
8. Hamill T.M., Scheuerer M. (2018). Probabilistic Precipitation Forecast Postprocessing Using Quantile Mapping and Rank-Weighted Best-Member Dressing. *Monthly Weather Review* 146(12), 4079-4098. [doi:10.1175/MWR-D-18-0147.1](https://doi.org/10.1175/MWR-D-18-0147.1) (record)
9. Lerch S., Baran S. (2015). [Similarity-based semi-local estimation of EMOS models](https://arxiv.org/abs/1509.03521). arXiv:1509.03521.
10. Friedli L., Ginsbourger D., Bhend J. (2019). [Area-covering postprocessing of ensemble precipitation forecasts using topographical and seasonal conditions](https://arxiv.org/abs/1912.11827). arXiv:1912.11827.
11. Angelopoulos A.N., Bates S., Fisch A., Lei L., Schuster T. (2022). [Conformal Risk Control](https://arxiv.org/abs/2208.02814). arXiv:2208.02814.
12. Angus M., Widmann M., Orr A., Ashrit R., Leckebusch G.C., Mitra A. (2024). [A comparison of two statistical postprocessing methods for heavy-precipitation forecasts over India during the summer monsoon](https://nora.nerc.ac.uk/id/eprint/537032/). *Quarterly Journal of the Royal Meteorological Society* 150(761), 1865-1883.
13. Nageswararao M.M., Zhu Y., Tallapragada V. (2022). Prediction Skill of GEFSv12 for Southwest Summer Monsoon Rainfall and Associated Extreme Rainfall Events on Extended Range Scale over India. *Weather and Forecasting* 37(7), 1135-1156. [doi:10.1175/WAF-D-21-0184.1](https://doi.org/10.1175/WAF-D-21-0184.1) (record)
14. saransh2809 (2026). [Regime-Aware AI Post-Processing of Monsoon Rainfall Forecasts](https://github.com/saransh2809/SIH26080-Rainfall-Regime). GitHub, not peer reviewed.
15. AlanSajiArayani (2026). [Regime-Aware AI Post-Processing of Monsoon Rainfall Forecasts](https://github.com/AlanSajiArayani/Regime-Aware-Monsoon-Rainfall-Intelligence_). GitHub, not peer reviewed.
16. Ashrit R. and others (2020). Prediction of the August 2018 heavy rainfall events over Kerala with high-resolution NWP models. *Meteorological Applications* 27(2). [doi:10.1002/met.1906](https://doi.org/10.1002/met.1906) (record)
17. Athira and others (2026). Improving extreme rainfall forecasts over the Western Ghats through terrain-aware WRF ensembles and machine learning. *Theoretical and Applied Climatology* 157(12). [doi:10.1007/s00704-026-06743-5](https://doi.org/10.1007/s00704-026-06743-5) (record)
18. eldho-joshy (2026). [kerala-rainfall-extremes](https://github.com/eldho-joshy/kerala-rainfall-extremes). GitHub, not peer reviewed.
19. Nath S. and others (2026). [Suitable Measures for the Potential Operational Utility of AI NWP Rainfall Forecasts Over Africa](https://arxiv.org/abs/2609.31775). arXiv:2609.31775.
20. Sunil A., E R.P., Varma H.K.S., P S. (2026). [Realistic heavy-rainfall intensity in day-1 forecasts of the WeatherEx Forecasting System (WFS v1) over India: verification against IMD gauge-based rainfall and four global models in 2026](https://arxiv.org/abs/2612.10419). arXiv:2612.10419.
21. Kotlarski S. and others (2017 online). Observational uncertainty and regional climate model evaluation: A pan-European perspective. *International Journal of Climatology* 39(9), 3730-3749. [doi:10.1002/joc.5249](https://doi.org/10.1002/joc.5249) (record)
22. Lu J. and others (2026). [Decision-Oriented Uncertainty Quantification for Risk Control in Earth System Spatiotemporal Foundation Models](https://arxiv.org/abs/2609.14821). arXiv:2609.14821.
