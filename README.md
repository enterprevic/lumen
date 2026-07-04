# LUMEN

Monthly, district-level (ADM2) economic activity index from VIIRS nighttime lights. Global coverage, ~49k districts, history back to April 2012. Runs end-to-end on a single VPS. Working name — rename freely.

## What it produces

A district-month panel (`data/out/activity_panel.parquet`, mirrored to DuckDB) with:

- `sol` — sum of lights (flare-masked, noise-floored, coverage-weighted)
- `z` — anomaly vs the district's own seasonal baseline (median/MAD per calendar month), plus `z_3m` smoothed
- `yoy_log` — year-on-year log change
- `tier` — A/B/C confidence (cloud-free coverage, valid-pixel share, flare contamination, brightness floor)
- `flag` — `sustained_decline` / `sustained_surge` when |z| ≥ 2 for two consecutive months

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env          # then fill in EOG credentials
```

Two manual one-time steps:

1. **EOG account** (free): register at https://eogdata.mines.edu/products/register/ and put credentials in `.env`. The downloader authenticates via EOG's published OIDC flow; if it 401s, EOG rotated the client secret — grab the new one from their download docs and set `EOG_CLIENT_SECRET`.
2. **Boundaries**: download the geoBoundaries **CGAZ ADM2** GeoPackage from https://www.geoboundaries.org (Global Downloads → CGAZ). CC-BY licensed, safe for a commercial product (GADM is not). GADM also works if you only need research use: same command, schema auto-detected.
3. **Flare catalog** (strongly recommended): download EOG's global gas-flare catalog CSVs (eogdata.mines.edu → Products → Nightfire / Global Gas Flaring) and drop them into `data/raw/flares/`. Any CSV with latitude/longitude columns is picked up. Without this, every oil district — the Niger Delta above all — reads as a permanent boom.

## Run order

```bash
lumen boundaries ~/Downloads/geoBoundariesCGAZ_ADM2.gpkg

# smoke-scale first: one month end to end
lumen fetch 2026-04
lumen process 2026-04
lumen index
lumen movers

# then the full history (fetch -> process -> delete raw, disk-bounded)
lumen backfill 2012-04 2026-04
lumen index

# cron (weekly): picks up newly published months, rebuilds index
# 0 4 * * 2  cd /opt/lumen && .venv/bin/lumen update
```

EOG publishes each month's composite ~2–4 weeks after month end, so "latest" is usually last month or the one before.

## Envelope

Downloads: ~2–3 GB/month of tiles, ~400–500 GB total transfer for the full backfill (deleted as processed; peak disk stays under ~20 GB). Processing: ~20–45 min/month on 8 vCPUs, so the backfill is a few days sequential — or parallelize by month across workers. Final outputs: ~8M rows ≈ a few hundred MB of parquet. No PostGIS, no cloud bill.

## Method notes

Source is the EOG VIIRS monthly composite series (`vcmslcfg`, stray-light corrected — needed for global coverage; tropics are unaffected either way). Pixels are dropped when cloud-free observation count < `min_cf_cvg` or within `flare_buffer_km` of a catalogued flare; radiance below `noise_floor` (0.5 nW/cm²/sr) is zeroed. Zonal aggregation uses exactextract (exact fractional pixel coverage), with districts split across tile edges recombined from component sums. The index is deliberately self-referential: each district is compared only to its own history for that calendar month, which sidesteps cross-district comparability problems (sensor view angle, albedo, density) that sink naive SOL comparisons.

Anchors in the literature: Henderson, Storeygard & Weil (AER 2012) for lights-as-GDP (elasticity ≈ 0.3 national/annual — `lumen validate` reproduces this regression against any iso3/year/gdp CSV, e.g. WDI constant-price GDP); Martinez (JPE 2022) for lights vs manipulated official GDP; Elvidge et al. for the VIIRS products; Román et al. for Black Marble.

## Known limits (by design, disclosed rather than hidden)

- **Monsoon months go dark**: cloud-free coverage hits zero in the wet-season tropics; those district-months become tier C rather than being silently interpolated. Lagos in July *should* be low-confidence.
- **Dark rural districts** (lit_frac < 0.5%) are unreadable and tiered C — nightlights measure electrified activity, not agriculture. Pair with NDVI before saying anything about farm output.
- **Never publish a single-month z alone**; use `z_3m` and the two-month flag rule. One month of VIIRS at ADM2 is noisy.
- Aid-driven lighting, public lighting programs, and electrification drives show up as "activity". They are activity of a sort — but not GDP.

Free sanity checks once backfilled: April 2020 should flag declines nearly everywhere; eastern Ukraine from Feb 2022; Khartoum from April 2023.

## Roadmap

1. `lumen validate` against WDI, then against Nigerian state GDP (rerun `boundaries`+`process` at ADM1 for NGA) — that table is page one of the methodology note.
2. Swap-in NASA Black Marble VNP46A3 (atmospheric/lunar-corrected) as source #2; the interface boundary is `download.py` + `tile_paths`.
3. Add Sentinel-5P NO₂ and MODIS NDVI as parallel monthly layers, same zonal machinery.
4. Dashboard: tippecanoe CGAZ → PMTiles + MapLibre in a Next.js app reading `lumen.duckdb` — static-hostable on the existing VPS.
5. Methodology note with a Zenodo DOI; versioned monthly releases.
