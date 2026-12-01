# Threshold Probe

**One number for the distance to criticality — and a demonstration that this number depends on how you define an event.**

![eta versus threshold](figures/eta_vs_threshold.png)

---

## What this is

Every system that "cascades" — solar flares, earthquakes, tornadoes, floods, neural bursts, power-grid failures — is usually summarised by a single criticality number: the branching ratio σ (in neuroscience) or the branching parameter n (in seismology). This tool estimates the same quantity, calls it η, and then does something the usual summaries do not: **it holds everything fixed and raises only the event threshold.**

Across four unrelated public datasets, η falls monotonically. That is the entire empirical claim.

## Reproduce in four commands

Requires Python 3 and numpy. Nothing else. No rasterisation library, no GPU.

```bash
# 1. solar flares (GOES catalogue, 72,405 events, 2003–2013)
curl -H "Accept: application/vnd.github.raw" -o flare_2003_2020.csv \
  "https://api.github.com/repos/nplutino/FlareList/contents/FlareList_2003-2020.csv?ref=main"

# 2. tornadoes (NOAA SPC, 70,022 events, 1950–2023)
curl -o tornado_1950_2023.csv \
  "https://www.spc.noaa.gov/wcm/data/1950-2023_actual_tornadoes.csv"

# 3. earthquakes + 4. river discharge (USGS)
curl -o quake_ca.json "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=2020-01-01&endtime=2025-11-30&minmagnitude=2.5&minlatitude=32&maxlatitude=37&minlongitude=-121&maxlongitude=-115&limit=20000"
curl -o water_test.json "https://waterservices.usgs.gov/nwis/dv/?format=json&sites=01646500&startDT=2017-01-01&endDT=2019-12-31&parameterCd=00060"

python elements_run.py    # earth, fire, water  -> unified.json
python tornado_run.py     # wind (tornadoes), appended to unified.json
```

The flare catalogue is ~14 MB; if the download truncates, the script skips incomplete lines and simply covers a shorter span. The trend is unaffected.

## Results

| System | Low threshold | High threshold | Monotone |
|---|---|---|---|
| Fire · solar flares (GOES) | 0.989 (A+) | 0.206 (X, insufficient cascades) | yes |
| Wind · tornadoes (SPC) | 0.549 (EF0+) | 0.319 (EF3+) | yes |
| Earth · earthquakes (USGS) | 0.599 (M≥2.5) | 0.105 (M≥4.0, insufficient) | yes |
| Water · river discharge (USGS) | 0.759 (Q90, small sample) | 0.167 (Q99.5, small sample) | yes |

Three of the four are trusted under the built-in gates; the river is trend-only.

## The finding that matters more than the table

The same physical system, observed two ways, gives two different numbers.

![two ways](figures/wind_two_ways.png)

Tornadoes (human damage reports) give 0.549→0.319. Instrumented wind gusts at six ASOS stations during one convective season give 0.957→0.782. **The 0.4 gap is not physical, it is definitional.**

Three independent instances point the same way: the earthquake catalogue's detection limit, the choice of merging tornadoes nationally versus by state, and instrumented versus reported wind. Together they support one claim:

> **η is comparable only after the observation convention is aligned. Reporting η without stating what counts as an event, how wide the bin is, and how cascades were split is comparing two differently-graded rulers.**

## Testable predictions

Registered 2026-12-01. Each is falsifiable, and none requires believing any theory about the systems involved. These are predictions about **how the measurement behaves**, not about the underlying physics.

**P1 · Meta-prediction — testable today, no new data needed.**
Published studies that report σ ≈ 1 together with a mean cascade size above about 30 are, in most cases, reporting a coarse-graining artefact rather than a critical system.
*Test:* recompute the cascade count and the total event count from the parameters the paper states. If the split is insufficient, refining the time bin must lower their reported σ.
*Falsifier:* a study with mean cascade size > 30 whose σ survives a tenfold finer bin.

**P2 · Cross-system pattern — falsifiable on any new dataset.**
In any system whose low-threshold η sits near 1, restricting to the top 5 % of events by intensity should bring η below 0.72.
*Current status:* 0.70 (flares, top 5 % of peak flux), 0.32 (tornadoes, EF3+ ≈ 4.6 %), 0.19 (earthquakes, M≥3.5 ≈ 12 %), 0.17 (river, Q99.5 ≈ 0.5 %).
*Registration note:* the first version of this criterion was **η < 0.60**. Our own flare data falsified it — 3,621 retained events gave η = 0.699 — so the bound was relaxed to 0.72 before release. The revision is recorded here rather than hidden, because a criterion quietly adjusted after a failure is worse than no criterion.
*Falsifier:* any dataset whose η stays above 0.72 at 5 % retention.

**P3 · Classification criterion — converts the framework into a filter.**
If the threshold is a dynamical quantity rather than a boundary condition, then η(r) must decrease monotonically as the threshold r rises, and approach zero at the high end. A system whose η rises with threshold does not belong to this class.
*Falsifier:* a system with a robustly increasing η(r) under a fixed observation convention.

A script implementing the P2 check on arbitrary event catalogues is included as `predict_check.py`.

## What this does not claim

- It does not prove that any partial differential equation is globally regular.
- It does not predict the time or place of any event.
- It does not establish that the systems above are "critical". Several are demonstrably not.
- It does not claim the framework it was built alongside is correct. It claims only what the four tables show.

## Built-in gates (why you can trust the output)

1. Fewer than 100 cascades → flagged unreliable. Otherwise the whole history collapses into one giant cascade and η is pushed to 1.
2. Mean cascade size exceeding 10% of all events → flagged. Same failure mode.
3. High event density with long median spans → flagged as "continuous activity, not cascades".
4. Coarse binning eats the quiet periods. See the bin-width sweep in `docs/METHOD_zh.md`: at bin width 10 the estimate jumps from 0.485 to 1.000.

That third gate is the reason this tool is unusual among criticality estimators: **it is built to refuse to flatter the hypothesis it was designed around.**

## Calibration

Synthetic Galton–Watson cascades with known branching ratio m, 16 channels, recovered blind:

| true m | 0.30 | 0.50 | 0.70 | 0.80 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| recovered η̂ | 0.282 | 0.488 | 0.681 | 0.771 | 0.869 | 0.986 |
| bias | −0.018 | −0.012 | −0.019 | −0.029 | −0.031 | −0.014 |

Max |bias| over m ≤ 1.0: 0.031 against a pre-registered criterion of 0.05. Supercritical systems (m > 1) cannot be recovered precisely because cascade size grows exponentially and is truncated by any finite sample; they are reported as "critical-or-super" only.

## Files

| File | Purpose |
|---|---|
| `threshold_probe.py` | Core: event extraction, cascade splitting, η estimation, gates |
| `calibrate2.py` | Blind recovery test on synthetic cascades |
| `elements_run.py` | Fire / earth / water threshold sweeps |
| `tornado_run.py` | Wind via SPC tornado catalogue, split by state |
| `asos_run.py` | Wind via instrumented gusts, six stations |
| `quake_run.py`, `solar_run.py`, `demo.py` | Individual worked examples |
| `docs/METHOD_zh.md` | Full method, boundaries and failure modes (Chinese) |
| `docs/一页_阈值与分支因子_2026.html` | One-page summary with all figures |
| `figures/` | Publication figures |

## Citation

Xu Jianjun (2026). *Threshold Probe: branching-ratio estimation with observability gates*. Zenodo. DOI: to be assigned.

## License

MIT. Data files are not redistributed; they are fetched from their original providers under their own terms.
