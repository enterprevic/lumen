from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from .config import Config


def _polygonal(geom: BaseGeometry | None):
    """Coerce a geometry to Polygon/MultiPolygon, dropping non-areal parts.

    make_valid() can turn a self-intersecting CGAZ polygon into a
    GeometryCollection (polygon + stray lines/points); downstream tools
    (blackmarblepy, some tile intersections) reject non-polygonal types.
    """
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    parts = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    if not parts:
        return None
    polys = []
    for p in parts:
        polys.extend(p.geoms if isinstance(p, MultiPolygon) else [p])
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def prepare(cfg: Config, src: Path, layer: str | None = None,
            id_col: str | None = None, name_col: str | None = None,
            iso_col: str | None = None, iso3: str | None = None) -> None:
    """Standardize an admin-2 boundary file to data/interim/boundaries.parquet.

    Auto-detects geoBoundaries CGAZ (shapeID/shapeGroup/shapeName) and
    GADM (GID_2/GID_0/NAME_2) schemas; otherwise pass column names explicitly.

    iso3: optional comma-separated ISO3 filter (e.g. "NGA" or "NGA,GHA,BEN") to keep
    only those countries -- essential for scoping a Black Marble fetch to one region.
    """
    src = Path(src)
    if src.suffix == ".parquet":
        gdf = gpd.read_parquet(src)
    else:
        gdf = gpd.read_file(src, layer=layer) if layer else gpd.read_file(src)

    cols = set(gdf.columns)
    if id_col:
        mapping = {id_col: "id", name_col or id_col: "name", iso_col or id_col: "iso3"}
    elif {"id", "iso3"} <= cols:  # already standardized (e.g. a prior boundaries.parquet)
        mapping = {}
    elif "shapeID" in cols:  # geoBoundaries CGAZ
        mapping = {"shapeID": "id", "shapeGroup": "iso3", "shapeName": "name"}
    elif "GID_2" in cols:  # GADM
        mapping = {"GID_2": "id", "GID_0": "iso3", "NAME_2": "name"}
    else:
        raise SystemExit(
            f"Unrecognized boundary schema (columns: {sorted(cols)[:10]}...). "
            "Pass --id-col/--name-col/--iso-col."
        )

    # Drop any pre-existing columns that collide with our target names before
    # renaming, else e.g. CGAZ's own "id" plus renamed shapeID->"id" yield a
    # duplicate "id" column that breaks the parquet write.
    targets = set(mapping.values())
    src_cols = set(mapping.keys())
    collide = [c for c in gdf.columns if c in targets and c not in src_cols and c != "geometry"]
    if collide:
        gdf = gdf.drop(columns=collide)

    gdf = gdf.rename(columns=mapping)
    keep = [c for c in ("id", "iso3", "name") if c in gdf.columns]
    gdf = gdf.loc[:, keep + ["geometry"]].copy()
    gdf = gdf.loc[:, ~gdf.columns.duplicated()]  # belt-and-braces
    gdf["id"] = gdf["id"].astype(str)
    gdf = gdf[~gdf.geometry.isna()]

    if iso3:
        wanted = {c.strip().upper() for c in iso3.split(",")}
        if "iso3" not in gdf.columns:
            raise SystemExit("--iso3 filter needs an iso3 column; pass --iso-col for this schema.")
        before = len(gdf)
        gdf = gdf[gdf["iso3"].str.upper().isin(wanted)].copy()
        if gdf.empty:
            raise SystemExit(f"No districts match iso3 in {sorted(wanted)}. "
                             "Check the codes (geoBoundaries uses ISO3, e.g. NGA).")
        print(f"[boundaries] filtered {before:,} -> {len(gdf):,} districts for {sorted(wanted)}")

    # Repair invalid geometries (CGAZ has a handful).
    try:
        gdf["geometry"] = gdf.geometry.make_valid()
    except AttributeError:
        gdf["geometry"] = gdf.geometry.buffer(0)

    # make_valid can emit GeometryCollections; keep only the polygonal parts.
    gdf["geometry"] = gdf.geometry.apply(_polygonal)
    gdf = gdf[~gdf.geometry.isna()]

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
