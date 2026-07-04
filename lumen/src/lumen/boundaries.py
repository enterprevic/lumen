from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from .config import Config


def prepare(cfg: Config, src: Path, layer: str | None = None,
            id_col: str | None = None, name_col: str | None = None,
            iso_col: str | None = None) -> None:
    """Standardize an admin-2 boundary file to data/interim/boundaries.parquet.

    Auto-detects geoBoundaries CGAZ (shapeID/shapeGroup/shapeName) and
    GADM (GID_2/GID_0/NAME_2) schemas; otherwise pass column names explicitly.
    """
    src = Path(src)
    if src.suffix == ".parquet":
        gdf = gpd.read_parquet(src)
    else:
        gdf = gpd.read_file(src, layer=layer) if layer else gpd.read_file(src)

    cols = set(gdf.columns)
    if id_col:
        mapping = {id_col: "id", name_col or id_col: "name", iso_col or id_col: "iso3"}
    elif "shapeID" in cols:  # geoBoundaries CGAZ
        mapping = {"shapeID": "id", "shapeGroup": "iso3", "shapeName": "name"}
    elif "GID_2" in cols:  # GADM
        mapping = {"GID_2": "id", "GID_0": "iso3", "NAME_2": "name"}
    else:
        raise SystemExit(
            f"Unrecognized boundary schema (columns: {sorted(cols)[:10]}...). "
            "Pass --id-col/--name-col/--iso-col."
        )

    gdf = gdf.rename(columns=mapping)
    keep = [c for c in ("id", "iso3", "name") if c in gdf.columns]
    gdf = gdf[keep + ["geometry"]].copy()
    gdf["id"] = gdf["id"].astype(str)
    gdf = gdf[~gdf.geometry.isna()]

    # Repair invalid geometries (CGAZ has a handful).
    try:
        gdf["geometry"] = gdf.geometry.make_valid()
    except AttributeError:
        gdf["geometry"] = gdf.geometry.buffer(0)

    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    else:
        gdf = gdf.to_crs(4326)

    dups = gdf["id"].duplicated().sum()
    if dups:
        # CGAZ occasionally splits a unit into multiple rows; dissolve to one row per id.
        gdf = gdf.dissolve(by="id", as_index=False, aggfunc="first")

    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(cfg.boundaries_path)
    print(f"[boundaries] wrote {len(gdf):,} districts -> {cfg.boundaries_path}")
