# Data sources

No data is redistributed in this repository. All four datasets are fetched from their original providers on demand. Each remains under its provider's terms.

| Dataset | Provider | Period | Events | Fetch |
|---|---|---|---|---|
| Solar flares | Plutino et al. 2022 catalogue, derived from GOES soft X-ray; hosted on GitHub | 1986–2020 (this work: 2003-01 to 2013-03) | 72,405 | `curl -H "Accept: application/vnd.github.raw" -o flare_2003_2020.csv "https://api.github.com/repos/nplutino/FlareList/contents/FlareList_2003-2020.csv?ref=main"` |
| Tornadoes | NOAA Storm Prediction Center, severe weather archive | 1950–2023 | 70,022 | `curl -o tornado_1950_2023.csv "https://www.spc.noaa.gov/wcm/data/1950-2023_actual_tornadoes.csv"` |
| Earthquakes | USGS ANSS Comprehensive Catalogue (FDSN event service) | 2020-01 to 2025-11, M≥2.5, California box | 2,976 | see README |
| River discharge | USGS National Water Information System, site 01646500 | 2017–2019, daily mean | 1,095 days | see README |
| Wind gusts (second view) | Iowa Environmental Mesonet ASOS archive | 2020-04 to 2020-07, six stations | 27,385 gust records | see `asos_run.py` header |

## Notes on the flare catalogue

The Plutino catalogue is produced by an automated detector applied to the long-channel GOES soft X-ray light curve; it is not a hand-curated event list. It carries `multipleID`, marking events that overlap in time. This work does not use that field; cascades are split purely on time gaps, deliberately, so that the operator is identical across all four systems.

If citing the flare data, cite the original paper:

> Plutino, N., et al. (2022). *A new catalogue of solar flare events from soft X-ray GOES signal in the period 1986-2020.*

## Notes on the tornado catalogue

SPC tornado records before 1973 are known to be less complete, and the F/EF scale changed in 2007. The catalogue is used here as a continuous intensity variable (0–5) without correcting for either issue; this affects the threshold sweep at the low end, not the monotone trend.

## Notes on ASOS gusts

Gusts are reported only when a gust occurred, so the series is already event-like. Missing values (`M`) and traces (`T`) are dropped. The six stations (OKC, TUL, ICT, OMA, LBB, DDC) sit along the central US convective corridor.
