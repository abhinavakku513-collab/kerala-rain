# Data dictionary: `data/interim/model_table.parquet`

One row per forecast start date and district. June to September 2000-2019, 33 districts (14 in Kerala, 19 helpers). Built by `scripts/build_table.py`; the code is in `src/kerala_rain/model_table.py`.

**Words used below**
- **Day I** is the forecast start, 00 UTC (05:30 IST).
- **District value** is the highest rain among the district's 0.25 degree cells (SPEC section 4).
- **At start** means known at 00 UTC on day I. GEFS itself appears some hours after 00 UTC, and that delay is not confirmed (`SOURCES.md`).
- Observed amounts are gridded estimates. Neither record is perfect truth.

## Keys

| Name | Meaning | Unit | Source | When known |
|---|---|---|---|---|
| `init_date` | Forecast start date, day I | date | GEFS | At start |
| `target_label` | IMD label of the predicted rain day, I+2. It marks the END of the 24 hours, 08:30 IST | date | `windows.target_label` | At start |
| `year` | Year of `target_label`. Splits use this | year | `target_label` | At start |
| `state` | State name | text | DataMeet Census 2011 | Always |
| `district` | District name. Always use it with `state` | text | DataMeet Census 2011 | Always |

## Targets: never use as features

| Name | Meaning | Unit | Source | When known |
|---|---|---|---|---|
| `imd_max_mm` | District value on the predicted day, IMD | mm in 24 hours | IMD 0.25 degree | After the rain day, I+2 |
| `imerg_max_mm` | District value on the predicted day, IMERG averaged to IMD's cells | mm in 24 hours | IMERG V07 Final | Months later |
| `imd_event_64` | 1 if `imd_max_mm` is at least 64.5. **Main target** | 0 or 1 | IMD | After the rain day |
| `imd_event_115` | 1 if at least 115.6. Limited evidence | 0 or 1 | IMD | After the rain day |
| `imd_event_204` | 1 if at least 204.5. **Counts only, no model** | 0 or 1 | IMD | After the rain day |

There is no IMERG event column. Its limit depends on training years, so `split_features.imerg_limits` works it out inside each split.

## Features: main forecast (lead 2, hours 27-51)

Each member first gets one district value, its own highest cell. Members are c00 and p01-p04.

| Name | Meaning | Unit | Source | When known |
|---|---|---|---|---|
| `fc2_mean_mm` | Mean of the 5 members | mm in 24 hours | GEFSv12 | At start |
| `fc2_max_mm` | Highest member | mm in 24 hours | GEFSv12 | At start |
| `fc2_min_mm` | Lowest member | mm in 24 hours | GEFSv12 | At start |
| `fc2_spread_mm` | Standard deviation of the 5 members (divides by 4) | mm in 24 hours | GEFSv12 | At start |
| `fc2_members_64` | Members at or above 64.5 mm | 0 to 5 | GEFSv12 | At start |
| `fc2_members_115` | Members at or above 115.6 mm | 0 to 5 | GEFSv12 | At start |
| `fc2_members_204` | Members at or above 204.5 mm | 0 to 5 | GEFSv12 | At start |
| `fc2_upwind_mm` | Mean rain over all members and cells in the 1 degree just west of the district, across its latitudes. For inland districts this is land | mm in 24 hours | GEFSv12 | At start |
| `fc2_nearby_mean_mm` | Each member's highest cell within 0.5 degrees of any district cell, averaged over members. Includes the district | mm in 24 hours | GEFSv12 | At start |
| `fc2_nearby_max_mm` | The highest of those five values | mm in 24 hours | GEFSv12 | At start |

## Features: previous day's forecast (lead 3, separate group)

The same ten values for the same rain day, from the forecast that started on day I-1 (hours 51-75). Empty for rain day 2006-09-18, whose start is the known source gap. A model that uses this group must drop those 33 rows, and so must every model it is compared with.

| Name | Meaning | Unit | Source | When known |
|---|---|---|---|---|
| `fc3_mean_mm` `fc3_max_mm` `fc3_min_mm` `fc3_spread_mm` | As above | mm in 24 hours | GEFSv12 | One day before start |
| `fc3_members_64` `fc3_members_115` `fc3_members_204` | As above | 0 to 5, or empty | GEFSv12 | One day before start |
| `fc3_upwind_mm` `fc3_nearby_mean_mm` `fc3_nearby_max_mm` | As above | mm in 24 hours | GEFSv12 | One day before start |

## Features: observed rain, place and season

| Name | Meaning | Unit | Source | When known |
|---|---|---|---|---|
| `obs_3day_mm` | IMD district-mean rain added over labels I-3 to I-1 | mm in 3 days | IMD 0.25 degree | Label I-1 ends 21 hours before start |
| `obs_7day_mm` | The same over labels I-7 to I-1 | mm in 7 days | IMD 0.25 degree | As above |
| `elev_mean_m` | Mean height of land points: inside the district and above 0 m | m | ETOPO 2022, 60 arc-second | Always |
| `relief_m` | 90th minus 10th percentile of those heights | m | ETOPO 2022 | Always |
| `coast_km` | Distance to the nearest open sea on either coast, averaged over land points | km | ETOPO 2022 | Always |
| `season_day` | Day of the season: 1 June is 1, 30 September is 122 | day | `target_label` | At start |

## Extra features, in `data/interim/extra_features.parquet`

Kerala districts, starts of 2000-2009 only. Each is the average over the district's cells, then over the 5 members, at forecast hour 39. Start 2004-09-26 is a source gap and has no row.

| Name | Meaning | Unit | Source | When known |
|---|---|---|---|---|
| `fc2_pwat_mm` | Precipitable water: all the moisture in the air column | mm | GEFSv12 `pwat_eatm` | At start |
| `fc2_cape_jkg` | CAPE: energy available for storms | J/kg | GEFSv12 `cape_sfc` | At start |
| `fc2_u850_ms` | West-to-east wind at 850 hPa. Above 0 blows from the west | m/s | GEFSv12 `ugrd_pres` | At start |

## Not stored here, on purpose

These are learned from training years. `src/kerala_rain/split_features.py` works them out again inside every split, from the training years only.

- `climatology`: usual IMD event rate for each district and time of year (within 15 days)
- `rain_descriptions`: mean and 95th percentile of the June-September district value
- `scaling`: mean and standard deviation of features
- `similarity_weights`: how much each helper district counts
- `imerg_limits`: the fair IMERG limit, with a reason where none exists

## Known limits

- The IMD value of 550 mm in Uttara Kannada on 11 Aug 2007 looks doubtful and is kept. It is in that row's targets, and also in `obs_3day_mm` and `obs_7day_mm` of the starts in the following week.
- IMD's observed rain is assumed to be ready the day after its label. A live system might get it later.
- Neighbouring districts share cells, and neighbouring days share weather. Count episodes, not rows.
