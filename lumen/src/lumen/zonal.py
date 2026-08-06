from __future__ import annotations

import shutil
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from exactextract import exact_extract

from .config import TILES, Config
from .download import tile_paths
from .mask import build_masked_tile, load_flare_buffers


def _extract(raster_path: Path, gdf: gpd.GeoDataFrame, ops: list[str]) -> pd.DataFrame:
    """exactextract wrapper. NB: a column literally named 'id' is shadowed by
    exactextract's feature FID, so we pass the identifier under a temp name."""
    g = gdf[["id", "geometry"]].copy()
    g["district_id"] = g["id"]
    try:
        res = exact_extract(str(raster_path), g, ops, include_cols=["district_id"],
                            output="pandas")
    except TypeError:  # older exactextract without include_cols
        res = exact_extract(str(raster_path), g, ops, output="pandas")
        res["district_id"] = g["district_id"].values
    return res.rename(columns={"district_id": "id"})


def process_month(cfg: Config, ym_dash: str,
                  tiles: list[tuple[str, dict]] | None = None) -> Path | None:
    """Masked zonal statistics for one month -> data/out/monthly/YYYY-MM.parquet.

    `tiles` is a list of (label, {"rad", "cvg"}) pairs. Defaults to the six EOG
    composite tiles; the Black Marble adapter passes its single mosaicked pair,
    so both sources share this masking + aggregation path unchanged.
    """
    if not cfg.boundaries_path.exists():
        raise SystemExit("No boundaries prepared. Run: lumen boundaries <path-to-CGAZ-ADM2>")

    gdf = gpd.read_parquet(cfg.boundaries_path)
    flare_buffers = load_flare_buffers(cfg)
    if flare_buffers is None:
        print("[zonal] WARNING: no flare catalog in data/raw/flares/ - "
              "oil/gas districts (Niger Delta, Gulf states, Permian...) will be contaminated")

    if tiles is None:
        tiles = [(t, tile_paths(cfg, ym_dash, t)) for t in TILES]

    tmp_dir = cfg.interim_dir / "masked" / ym_dash.replace("-", "")
    parts: list[pd.DataFrame] = []

    for tile, tp in tiles:
        if tp is None:
            print(f"[zonal] {ym_dash}: tile {tile} missing, skipping (run fetch first)")
            continue

        with rasterio.open(tp["rad"]) as ds:
            b = ds.bounds
        sub = gdf.cx[b.left:b.right, b.bottom:b.top]
        if sub.empty:
            continue
        sub = sub.reset_index(drop=True)

        masked = build_masked_tile(tp["rad"], tp["cvg"], tmp_dir, tile, flare_buffers, cfg)

        rad_st = _extract(masked["rad"], sub, ["sum", "count"]).rename(
            columns={"sum": "sol_sum", "count": "n_valid"})
        lit_st = _extract(masked["lit"], sub, ["sum"]).rename(columns={"sum": "lit_px"})
        flr_st = _extract(masked["flare"], sub, ["sum", "count"]).rename(
            columns={"sum": "flare_px", "count": "n_total"})
        cvg_st = _extract(tp["cvg"], sub, ["sum", "count"]).rename(
            columns={"sum": "cvg_sum", "count": "cvg_cnt"})

        m = rad_st.merge(lit_st, on="id").merge(flr_st, on="id").merge(cvg_st, on="id")
        parts.append(m)
        print(f"[zonal] {ym_dash}: tile {tile} -> {len(m):,} districts")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not parts:
        return None

    # Districts split across tile edges: sum components, then derive ratios.
    num_cols = ["sol_sum", "n_valid", "lit_px", "flare_px", "n_total", "cvg_sum", "cvg_cnt"]
    df = pd.concat(parts, ignore_index=True).groupby("id", as_index=False)[num_cols].sum()
    df = df[df["n_total"] > 0].copy()

    df["sol"] = df["sol_sum"]
    df["rad_mean"] = df["sol_sum"] / df["n_valid"].replace(0, np.nan)
    df["lit_frac"] = df["lit_px"] / df["n_valid"].replace(0, np.nan)
    df["valid_frac"] = df["n_valid"] / df["n_total"]
    df["flare_frac"] = df["flare_px"] / df["n_total"]
    df["cvg_mean"] = df["cvg_sum"] / df["cvg_cnt"].replace(0, np.nan)

    meta_cols = [c for c in ("id", "iso3", "name") if c in gdf.columns]
    df = df.merge(gdf[meta_cols].drop_duplicates("id"), on="id", how="left")
    df["month"] = ym_dash

    out = cfg.monthly_dir / f"{ym_dash}.parquet"
    cfg.monthly_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"[zonal] {ym_dash}: wrote {len(df):,} district rows -> {out}")
    return out
