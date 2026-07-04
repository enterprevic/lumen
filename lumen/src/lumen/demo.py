"""Synthetic panel + boundaries in the real output schema, for viewing without EOG.

Writes monthly parquet files matching zonal.process_month output, runs index.build
over them, and writes rectangular-district boundaries. Outputs are byte-compatible
with the real pipeline, so serve.py reads either unchanged.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from . import index as idx
from .config import Config

# (iso3, name, centroid_lon, centroid_lat, grid_nx, grid_ny)
_COUNTRIES = [
    ("NGA", "Nigeria", 8.0, 9.0, 3, 3),
    ("USA", "United States", -98.0, 39.0, 4, 3),
    ("BRA", "Brazil", -51.0, -12.0, 3, 3),
    ("IND", "India", 79.0, 22.0, 3, 3),
    ("UKR", "Ukraine", 31.0, 49.0, 3, 2),
    ("GBR", "United Kingdom", -2.0, 54.0, 2, 2),
    ("SDN", "Sudan", 30.0, 15.0, 2, 2),
    ("ZAF", "South Africa", 25.0, -29.0, 2, 2),
]

# (iso3, district index, start fraction of series, magnitude) - drives sustained flags
_SHOCKS = [
    ("UKR", 0, 0.75, -0.55),
    ("SDN", 0, 0.85, -0.50),
    ("IND", 4, 0.60, +0.45),
    ("USA", 5, 0.50, +0.35),
]


def _build_districts() -> gpd.GeoDataFrame:
    rows, geoms = [], []
    for iso3, cname, lon0, lat0, nx, ny in _COUNTRIES:
        step = 2.0
        k = 0
        ox = lon0 - (nx * step) / 2
        oy = lat0 - (ny * step) / 2
        for j in range(ny):
            for i in range(nx):
                x = ox + i * step
                y = oy + j * step
                rows.append({
                    "id": f"{iso3}-{k:02d}",
                    "iso3": iso3,
                    "name": f"{cname} District {k + 1}",
                })
                geoms.append(box(x + 0.1, y + 0.1, x + step - 0.1, y + step - 0.1))
                k += 1
    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs=4326)
    return gdf


def _synth_month(district_ids: list[str], iso_of: dict, name_of: dict,
                 ym: str, t: int, T: int, base: dict, rng) -> pd.DataFrame:
    """One month of zonal-style rows for every district."""
    frac = t / max(T - 1, 1)
    cal_month = (pd.Period(ym, freq="M").month)
    season = 1 + 0.10 * np.sin(2 * np.pi * (cal_month - 1) / 12)

    rows = []
    for did in district_ids:
        iso3 = iso_of[did]
        idx_in_country = int(did.split("-")[1])
        b = base[did]

        trend = 1 + 0.04 * frac
        sol = b * season * trend * (1 + rng.normal(0, 0.02))

        for s_iso, s_idx, s_start, s_dir in _SHOCKS:
            if iso3 == s_iso and idx_in_country == s_idx and frac >= s_start:
                sol *= (1 + s_dir)

        # Tropical wet-season months drop to low coverage so some rows fall to tier C.
        wet = iso3 in ("NGA", "BRA", "IND") and cal_month in (6, 7, 8)
        cvg_mean = rng.uniform(1.0, 2.5) if wet else rng.uniform(3.5, 6.0)
        valid_frac = rng.uniform(0.3, 0.55) if wet else rng.uniform(0.85, 1.0)
        lit_frac = float(np.clip(0.02 + 0.15 * (b / 1500.0), 0.005, 0.9))
        flare_frac = 0.15 if (iso3 == "NGA" and idx_in_country in (7, 8)) else rng.uniform(0, 0.03)

        rows.append(dict(
            id=did, iso3=iso3, name=name_of[did], month=ym,
            sol=float(max(sol, 1.0)),
            rad_mean=float(sol / 5000.0),
            lit_frac=lit_frac,
            valid_frac=float(valid_frac),
            flare_frac=float(flare_frac),
            cvg_mean=float(cvg_mean),
        ))
    return pd.DataFrame(rows)


def generate(cfg: Config, years: int = 3, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)

    gdf = _build_districts()
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(cfg.boundaries_path)
    print(f"[demo] wrote {len(gdf):,} synthetic districts -> {cfg.boundaries_path}")

    district_ids = gdf["id"].tolist()
    iso_of = dict(zip(gdf["id"], gdf["iso3"]))
    name_of = dict(zip(gdf["id"], gdf["name"]))
    base = {did: float(rng.uniform(200, 1800)) for did in district_ids}

    end = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M") - 1
    months = pd.period_range(end - (years * 12 - 1), end, freq="M")
    T = len(months)

    cfg.monthly_dir.mkdir(parents=True, exist_ok=True)
    for t, p in enumerate(months):
        ym = str(p)
        df = _synth_month(district_ids, iso_of, name_of, ym, t, T, base, rng)
        df.to_parquet(cfg.monthly_dir / f"{ym}.parquet", index=False)
    print(f"[demo] wrote {T} monthly files ({months[0]}..{months[-1]})")

    idx.build(cfg)
    print("[demo] done. Now run:  lumen serve")
