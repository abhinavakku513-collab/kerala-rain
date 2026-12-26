# Data notice

The MIT licence in [LICENSE](LICENSE) covers the code in this repository: `src/`, `scripts/`, `tests/` and `app/`. **It does not cover the IMD extracts or any other third-party data**, wherever they appear, including in tables, charts and documents. Those stay under their owners' terms.

## IMD rainfall

The full IMD dataset is not in this repository. Short extracts are included for non-commercial research, with credit to the India Meteorological Department (IMD).

| File in `reports/` | IMD values it holds |
|---|---|
| `imd_over_500mm.csv` | Grid values above 500 mm, and the mean of their neighbours |
| `record_disagreements.csv` | District values on the days when IMD and IMERG differ most |
| `extra_dropped.csv` | District values on one rain day left out of a comparison |
| `final_worst_cases.csv` | District values on the days of the worst misses and false alarms |
| `final_2021_2025/wayanad_2024.csv` | District values for Wayanad on seven rain days in July and August 2024 |
| `imd_yearly_checks.csv` | The largest value of each year |
| `trace_rows.csv` | District values in five rows checked against the raw files |
| `gate_b_amounts.csv` | Average rain in the forecast pilot |

Some charts and documents also show or quote single IMD values.

**Terms.** Google Earth Engine's [page for this dataset](https://developers.google.com/earth-engine/datasets/catalog/IMD_RAINFALL) says that, under IMD's terms, reproducing the material for commercial purposes is not permitted without permission from the competent authority. If you want to use these values commercially, ask IMD first. IMD does not guarantee that the data are correct and accepts no liability for them.

**Credit.** India Meteorological Department, Pune. Please cite: Pai D.S. and others (2014), *MAUSAM* 65(1), 1-18, [doi:10.54302/mausam.v65i1.851](https://doi.org/10.54302/mausam.v65i1.851).

## Other data

| Data | Credit | Terms |
|---|---|---|
| IMERG V07 Final rainfall | [NASA GPM](https://developers.google.com/earth-engine/datasets/catalog/NASA_GPM_L3_IMERG_V07) | Freely available for public use |
| GEFSv12 reforecast | [NOAA](https://registry.opendata.aws/noaa-gefs-reforecast/) | Open to the public; NOAA asks for credit |
| District borders, drawn in the maps | [DataMeet, Census 2011](https://github.com/datameet/maps/tree/master/Districts) | [CC BY 2.5 India](https://creativecommons.org/licenses/by/2.5/in/). Changed here: 33 districts selected, outlines simplified in the dashboard |
| ETOPO 2022 terrain | [NOAA](https://doi.org/10.25921/fd45-gt74) | CC0 1.0 |

If you are an owner of any of this data and see a problem, please open an issue.
