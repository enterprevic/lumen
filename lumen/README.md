# LUMEN

**A monthly, district-level index of economic activity for the entire planet, built from satellite nighttime lights.**

Places that are economically active emit more artificial light after dark — lit streets, running factories, powered homes and businesses. LUMEN turns that signal into a numbers table: for every one of ~49,000 administrative districts worldwide, and every month back to April 2012, it measures how bright the district is and whether that's unusual *for that district, at that time of year*. The result is a near-real-time economic pulse that doesn't depend on any government choosing to report honest figures.

It runs end-to-end on a single cheap VPS — no cloud bill, no PostGIS.

> Working name — rename freely.

---

## Contents

- [What it produces](#what-it-produces)
- [See it in 30 seconds (no account, no downloads)](#see-it-in-30-seconds-no-account-no-downloads)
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

The dashboard is a Leaflet choropleth of districts colored by anomaly `z`, with a month slider, country/tier filters, a biggest-movers list, and a per-district `z` time series. It reads the **exact same** `activity_panel.parquet` + `boundaries.parquet` the real pipeline produces — so once you run the real pipeline, `lumen serve` shows real data with zero changes.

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

Three one-time setup steps:

1. **EOG account** (free) — register at <https://eogdata.mines.edu/products/register/> and put the credentials in `.env` (`cp .env.example .env`). The downloader authenticates via EOG's published OIDC flow; if it 401s, EOG rotated the client secret — grab the new one from their download docs and set `EOG_CLIENT_SECRET`.
2. **Boundaries** — download the geoBoundaries **CGAZ ADM2** GeoPackage from <https://www.geoboundaries.org> (Global Downloads → CGAZ). CC-BY licensed, safe for commercial use (GADM is not). GADM also works for research use — same command, schema auto-detected.
3. **Flare catalog** (strongly recommended) — download EOG's global gas-flare catalog CSVs (eogdata.mines.edu → Products → Nightfire / Global Gas Flaring) into `data/raw/flares/`. Any CSV with latitude/longitude columns is picked up. Without it, every oil district — the Niger Delta above all — reads as a permanent boom.

Then run:

```bash
lumen boundaries ~/Downloads/geoBoundariesCGAZ_ADM2.gpkg

# smoke-scale first: one month, end to end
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
| `lumen fetch <month> [--end <month>]` | Download EOG monthly composite tiles (`YYYY-MM`) |
| `lumen process <month> [--end <month>]` | Masked zonal statistics for downloaded months |
| `lumen backfill <start> <end>` | `fetch` + `process` a range, deleting raw tiles as it goes |
| `lumen update` | Fetch + process any months newer than the last processed one, then rebuild the index |
| `lumen index` | Build the activity-index panel from all processed months |
| `lumen movers [--month <m>] [--n <k>]` | Print the largest anomalies in a month (tiers A/B) |
| `lumen validate <gdp_csv>` | Elasticity of lights growth vs GDP growth (country-year pooled OLS) |
| `lumen demo [--years <n>]` | Generate a synthetic panel + boundaries for the dashboard |
| `lumen serve [--host <h>] [--port <p>]` | Serve the local map dashboard |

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

1. `lumen validate` against WDI, then against Nigerian state GDP (rerun `boundaries` + `process` at ADM1 for NGA) — that table is page one of the methodology note.
2. Swap in NASA Black Marble VNP46A3 (atmospheric/lunar-corrected) as source #2; the interface boundary is `download.py` + `tile_paths`.
3. Add Sentinel-5P NO₂ and MODIS NDVI as parallel monthly layers, same zonal machinery.
4. Production dashboard: tippecanoe CGAZ → PMTiles + MapLibre in a Next.js app reading `lumen.duckdb`, static-hostable on the same VPS.
5. Methodology note with a Zenodo DOI; versioned monthly releases.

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
