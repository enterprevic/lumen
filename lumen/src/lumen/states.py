"""Assign each district (ADM2) to its parent state (ADM1) via a spatial join.

geoBoundaries CGAZ ADM2 carries no parent-state field, so a state drill-down needs
one added. This reads a CGAZ ADM1 (state) file, tags each district with the state
whose polygon contains the district centroid, and writes the `state` column back
into boundaries.parquet. The dashboard then groups districts by state.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from .config import Config


def assign(cfg: Config, adm1_path: Path, iso3: str | None = None) -> None:
    if not cfg.boundaries_path.exists():
        raise SystemExit("No boundaries prepared. Run `lumen boundaries <ADM2 file>` first.")

    lgas = gpd.read_parquet(cfg.boundaries_path)

    src = Path(adm1_path)
    adm1 = gpd.read_file(src)
    cols = set(adm1.columns)
    if "shapeName" in cols:          # geoBoundaries CGAZ ADM1
        adm1 = adm1.rename(columns={"shapeName": "state", "shapeGroup": "iso3"})
    elif "NAME_1" in cols:           # GADM
        adm1 = adm1.rename(columns={"NAME_1": "state", "GID_0": "iso3"})
    else:
        raise SystemExit(f"Unrecognized ADM1 schema (columns: {sorted(cols)[:8]}). "
                         "Expected geoBoundaries CGAZ (shapeName) or GADM (NAME_1).")

    if iso3:
        adm1 = adm1[adm1["iso3"].str.upper() == iso3.upper()]
    adm1 = adm1[["state", "geometry"]].copy()
    if adm1.crs is None:
        adm1 = adm1.set_crs(4326)
    else:
        adm1 = adm1.to_crs(4326)

    # Join on the district centroid so each LGA gets exactly one state.
    pts = lgas.copy()
    pts["geometry"] = pts.geometry.representative_point()
    joined = gpd.sjoin(pts, adm1, how="left", predicate="within")
    lgas["state"] = joined["state"].values

    missing = lgas["state"].isna().sum()
    if missing:
        # Fall back to nearest state for the few centroids that miss (coastline slivers).
        miss = lgas[lgas["state"].isna()].copy()
        miss["geometry"] = miss.geometry.representative_point()
        near = gpd.sjoin_nearest(miss, adm1, how="left")
        lgas.loc[lgas["state"].isna(), "state"] = near["state"].values

    lgas.to_parquet(cfg.boundaries_path)
    n_states = lgas["state"].nunique()
    print(f"[states] tagged {len(lgas):,} districts into {n_states} states "
          f"({missing} needed nearest-state fallback) -> {cfg.boundaries_path}")
