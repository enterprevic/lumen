# LUMEN

**A monthly, district-level index of economic activity for the entire planet, built from satellite nighttime lights.**

Places that are economically active emit more artificial light after dark — lit streets, running factories, powered homes and businesses. LUMEN turns that signal into a numbers table: for every one of ~49,000 administrative districts worldwide, and every month back to April 2012, it measures how bright the district is and whether that's unusual *for that district, at that time of year*. The result is a near-real-time economic pulse that doesn't depend on any government choosing to report honest figures.

It runs end-to-end on a single cheap VPS — no cloud bill, no PostGIS.

> Working name — rename freely.

---

## Contents

- [What it produces](#what-it-produces)
- [See it in 30 seconds (no account, no downloads)](#see-it-in-30-seconds-no-account-no-downloads)
- [Analytics: event studies & GDP nowcast](#analytics-event-studies--gdp-nowcast)
- [Install](#install)
- [Full pipeline (real data)](#full-pipeline-real-data)
- [CLI reference](#cli-reference)
- [How it works](#how-it-works)
- [Known limits](#known-limits)
- [Cost / compute envelope](#cost--compute-envelope)
- [Roadmap](#roadmap)
- [References](#references)
- [License](#license)

---

## What it produces

A district-month panel (`data/out/activity_panel.parquet`, mirrored to DuckDB) with:

| Column | Meaning |
|---|---|
| `sol` | Sum of lights — flare-masked, noise-floored, coverage-weighted |
| `z` | Anomaly vs the district's own seasonal baseline (median/MAD per calendar month) |
| `z_3m` | 3-month smoothed `z` |
| `yoy_log` | Year-on-year log change |
| `tier` | A/B/C confidence (cloud-free coverage, valid-pixel share, flare contamination, brightness floor) |
| `flag` | `sustained_decline` / `sustained_surge` when \|z\| ≥ 2 for two consecutive months |

The signal is deliberately self-referential: each district is compared only to its own history, never to other districts — which sidesteps the comparability problems (sensor view angle, albedo, population density) that sink naive brightness comparisons.

Sanity checks once you've backfilled real data: **April 2020** should flag declines nearly everywhere (COVID); **eastern Ukraine** from Feb 2022; **Khartoum** from April 2023.

---

## See it in 30 seconds (no account, no downloads)

The real pipeline needs a (free) satellite-data account and hundreds of GB of downloads. To explore the tool without any of that, generate synthetic data and open the local map:

```bash
lumen demo                    # synthetic panel + district boundaries
lumen serve                   # http://127.0.0.1:8000
```

The dashboard has three tabs. **Map** is a Leaflet choropleth of regions colored by anomaly `z`, with a month slider, country/tier filters, a biggest-movers list, and a per-region `z` time series. **Event study** and **Nowcast** are described below. Everything reads the **exact same** `activity_panel.parquet` + `boundaries.parquet` the real pipeline produces — so once you run the real pipeline, the dashboard shows real data with zero changes.

The demo panel is West-Africa-focused (Nigerian ADM1 states + ECOWAS countries) so the analytics have something to work on.

---

## Analytics: event studies & GDP nowcast

Two analyst-facing tools sit on top of the panel. Both are in the dashboard and on the CLI.

### Event study — how did activity respond to a policy shock?

A curated catalog of dated West-African shocks (naira float, fuel-subsidy removal, the Niger coup / ECOWAS sanctions, AfCFTA milestones, the 2019 border closure) with a **difference-in-differences** estimator: the change in mean activity `z` across the event window in treated regions, minus the same change in ECOWAS control regions — so common seasonal and continental drift cancels out.

```bash
lumen events                       # list the catalog
lumen events naira_float_2023      # DiD + per-region breakdown
lumen events afcfta_trading_2021 --pre 6 --post 12
```

### GDP nowcast — publish before the official statistics

A **rolling-origin backtest**: for each year, the model is fit only on prior years, then used to nowcast that year's GDP growth from lights growth. Reported correlation, RMSE, and directional hit-rate are strictly **out-of-sample** — the numbers an investor actually asks for. Feed it any `iso3,year,gdp` CSV (World Bank WDI at country level, or NBS state GDP at ADM1).

```bash
lumen nowcast data/out/demo_gdp.csv           # country-level (iso3)
lumen nowcast nga_state_gdp.csv --level id     # region-level, if the CSV keys on region id
```

> **On credibility:** the demo generates *synthetic* lights and a GDP series derived from them, so its correlations are a mechanical recovery, not evidence — the dashboard labels this loudly and you should never quote demo numbers. The whole point is that the machinery is ready; point it at real VIIRS + real released GDP and the same commands produce genuine, quotable backtests. See [`lumen validate`](#cli-reference) for the underlying lights-vs-GDP elasticity check.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python tests/smoke.py         # offline end-to-end check, no downloads
```

**Intel (x86_64) Mac note:** the geospatial stack (rasterio/GDAL) has no prebuilt wheel on recent Python + Intel macOS, and will try to compile from source. Use Python 3.11 — the `rasterio` pin in `pyproject.toml` (`<1.4`) then selects the last release with a bundled-GDAL x86_64 wheel, so no system GDAL is needed:

```bash
/usr/local/bin/python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
```

---

## Full pipeline (real data)

LUMEN has two interchangeable satellite sources. **Black Marble is the recommended default** — EOG closed public registration and license-gated its flare catalog in 2025.

### Source A — NASA Black Marble (recommended)

VNP46A3 monthly composites, already atmospheric- and lunar-corrected. Free NASA Earthdata account.

1. **Earthdata token** — register at <https://urs.earthdata.nasa.gov>, then *Generate Token*. Put it in `.env` (`cp .env.example .env`) as `BLACKMARBLE_TOKEN=`.
2. **Boundaries** — download the geoBoundaries **CGAZ ADM2** GeoPackage from <https://www.geoboundaries.org> (Global Downloads → CGAZ). CC-BY, safe for commercial use (GADM is research-only).
3. **Flares** — any CSV with lat/lon columns in `data/raw/flares/` is masked out. Without it, oil districts (the Niger Delta above all) read as a permanent boom. A curated Nigeria/West-Africa flare-hub list ships with LUMEN — install it with `lumen seed-flares`. For production, replace it with the full EOG global flare catalog (now license-gated) or another complete coordinate set.

```bash
lumen boundaries ~/Downloads/geoBoundariesCGAZ_ADM2.gpkg

# one month, end to end
lumen bm-fetch 2024-04
lumen bm-process 2024-04
lumen index
lumen movers

# full history (fetch -> process -> delete raster as it goes)
lumen bm-backfill 2012-04 2024-04
lumen index
```

> Black Marble returns its data via the `blackmarblepy` package (installed automatically). The adapter fetches the `NearNadir_Composite_Snow_Free` radiance layer, mosaics it over your boundaries, and feeds the **same** mask → zonal → index pipeline as EOG — so `serve` / `events` / `nowcast` are unchanged.

### Source B — EOG VIIRS (if you have an account)

The original source. Public registration is currently closed and the auth realm has moved, so `lumen fetch` may need an auth-config update; use Black Marble unless you already have working EOG credentials.

1. **EOG account** — credentials in `.env` as `EOG_USERNAME` / `EOG_PASSWORD`. On a 401, EOG rotated the OIDC secret — set `EOG_CLIENT_SECRET`.
2. **Boundaries** — same CGAZ ADM2 file as above.
3. **Flare catalog** — now behind a VIIRS Nightfire license; see Source A's flare note for the CSV workaround.

```bash
lumen boundaries ~/Downloads/geoBoundariesCGAZ_ADM2.gpkg
lumen fetch 2026-04
lumen process 2026-04
lumen index
lumen movers

# then the full history (fetch -> process -> delete raw as it goes, disk-bounded)
lumen backfill 2012-04 2026-04
lumen index

# weekly cron: pick up newly published months, rebuild the index
# 0 4 * * 2  cd /opt/lumen && .venv/bin/lumen update
```

EOG publishes each month's composite ~2–4 weeks after month end, so "latest" is usually last month or the one before.

---

## CLI reference

| Command | What it does |
|---|---|
| `lumen boundaries <path>` | Prepare admin boundaries (geoBoundaries CGAZ ADM2 GeoPackage recommended) |
| `lumen bm-fetch <month> [--end <month>]` | Download NASA Black Marble VNP46A3 (recommended source, `YYYY-MM`) |
| `lumen bm-process <month> [--end <month>]` | Masked zonal statistics for downloaded Black Marble months |
| `lumen bm-backfill <start> <end>` | `bm-fetch` + `bm-process` a range, deleting rasters as it goes |
| `lumen fetch <month> [--end <month>]` | Download EOG monthly composite tiles (`YYYY-MM`) |
| `lumen process <month> [--end <month>]` | Masked zonal statistics for downloaded EOG months |
| `lumen backfill <start> <end>` | `fetch` + `process` an EOG range, deleting raw tiles as it goes |
| `lumen update` | Fetch + process any months newer than the last processed one, then rebuild the index |
| `lumen index` | Build the activity-index panel from all processed months |
| `lumen movers [--month <m>] [--n <k>]` | Print the largest anomalies in a month (tiers A/B) |
| `lumen validate <gdp_csv>` | Elasticity of lights growth vs GDP growth (country-year pooled OLS) |
| `lumen coverage` | Which districts are readable at all (the addressable universe) → `coverage.csv` |
| `lumen trends` | Multi-year log-linear trend per lit district, R²-filtered → `structural_change.csv` |
| `lumen trajectory <name>` | One district's full monthly SOL/z history (verify a trend is real) |
| `lumen events [<key>] [--pre <n>] [--post <n>]` | List the policy-shock catalog, or run a difference-in-differences study |
| `lumen nowcast <gdp_csv> [--level iso3\|id]` | Rolling-origin, out-of-sample GDP-nowcast backtest |
| `lumen demo` | Generate a West-Africa synthetic panel + boundaries + demo GDP for the dashboard |
| `lumen serve [--host <h>] [--port <p>]` | Serve the local dashboard (map + event study + nowcast) |

---

## How it works

Source is the EOG VIIRS monthly composite series (`vcmslcfg`, stray-light corrected — needed for global coverage; the tropics are unaffected either way). Once a month's six tiles are downloaded:

1. **Mask** — drop pixels observed cloud-free fewer than `min_cf_cvg` times, or within `flare_buffer_km` of a catalogued gas flare; zero radiance below `noise_floor` (0.5 nW/cm²/sr).
2. **Aggregate** — zonal sums per district via [exactextract](https://github.com/isciences/exactextract) (exact fractional pixel coverage). Districts split across tile edges are recombined from component sums.
3. **Index** — build the robust seasonal baseline (median/MAD per district × calendar month), compute `z`, `z_3m`, `yoy_log`, assign confidence tiers, and raise sustained-anomaly flags.

---

## Known limits

Disclosed by design rather than hidden — credibility comes from honesty about what nightlights can and can't see.

- **Monsoon months go dark.** Cloud-free coverage hits zero in the wet-season tropics; those district-months become tier C rather than being silently interpolated. Lagos in July *should* read low-confidence.
- **Dark rural districts** (`lit_frac` < 0.5%) are unreadable and tiered C — nightlights measure electrified activity, not agriculture. Pair with NDVI before saying anything about farm output.
- **Never publish a single-month `z` alone.** Use `z_3m` and the two-month flag rule. One month of VIIRS at ADM2 is noisy.
- **Lighting ≠ GDP.** Aid-driven lighting, public lighting programs, and electrification drives all show up as "activity". They are activity of a sort — but not GDP.

---

## Cost / compute envelope

- **Downloads:** ~2–3 GB/month of tiles; ~400–500 GB total transfer for the full backfill (deleted as processed — peak disk stays under ~20 GB).
- **Processing:** ~20–45 min/month on 8 vCPUs. The backfill is a few days sequential, or parallelize by month across workers.
- **Outputs:** ~8M rows ≈ a few hundred MB of parquet.

No PostGIS, no cloud bill.

---

## Roadmap

1. **Wire the analytics to real data.** The event-study and nowcast engines (`lumen events` / `lumen nowcast`) and dashboard are built; they run on the synthetic demo today. The remaining work is running the real EOG backfill and pointing the nowcast at released GDP — WDI at country level, then NBS Nigerian state GDP (rerun `boundaries` + `process` at ADM1 for NGA). That backtest table is page one of the methodology note.
2. Validate the event catalog against the real satellite record — the ground-truth checks (April 2020, eastern Ukraine Feb 2022, Khartoum April 2023) plus the West-African shocks already dated in `events.py`.
3. Swap in NASA Black Marble VNP46A3 (atmospheric/lunar-corrected) as source #2; the interface boundary is `download.py` + `tile_paths`.
4. Add Sentinel-5P NO₂ and MODIS NDVI as parallel monthly layers, same zonal machinery.
5. Production dashboard: tippecanoe CGAZ → PMTiles + MapLibre in a Next.js app reading `lumen.duckdb`, static-hostable on the same VPS.
6. Methodology note with a Zenodo DOI; versioned monthly releases.

---

## References

- **Henderson, Storeygard & Weil (2012)**, *Measuring Economic Growth from Outer Space*, AER — lights-as-GDP (elasticity ≈ 0.3 national/annual, which `lumen validate` reproduces).
- **Martinez (2022)**, JPE — nightlights vs manipulated official GDP.
- **Elvidge et al.** — the VIIRS nighttime-lights products.
- **Román et al.** — NASA Black Marble.

---

## License

<!-- No license file is present yet. Add one before publishing — without it, the
     default is "all rights reserved" and others can't legally reuse the code.
     MIT or Apache-2.0 are common permissive choices for a tool like this.
     Note the data licenses too: geoBoundaries CGAZ is CC-BY; GADM is
     research-use only; EOG VIIRS products have their own terms. -->

_TODO: add a `LICENSE` file. See the note in the source of this section._
