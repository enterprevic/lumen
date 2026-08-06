from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features, windows
from shapely.geometry import Point, box

from .config import Config

NODATA_F = -9999.0
NODATA_U8 = 255


def load_flare_buffers(cfg: Config) -> gpd.GeoSeries | None:
    """Read EOG gas-flare catalog CSVs from data/raw/flares/ and buffer them.

    Any CSV with latitude/longitude (or lat/lon) columns works. Returns buffered
    polygons in EPSG:4326, or None if no catalogs are present.
    """
    files = sorted(cfg.flares_dir.glob("*.csv"))
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, comment="#")
        except Exception:
            continue
        low = {c.lower().strip(): c for c in df.columns}
        lat = low.get("latitude") or low.get("lat")
        lon = low.get("longitude") or low.get("lon")
        if not lat or not lon:
            continue
        frames.append(df[[lat, lon]].rename(columns={lat: "lat", lon: "lon"}))
    if not frames:
        return None
    pts = pd.concat(frames).dropna().drop_duplicates()
    gs = gpd.GeoSeries([Point(xy) for xy in zip(pts["lon"], pts["lat"])], crs=4326)
    # Buffer in an equal-area CRS so km means km at any latitude.
    buf = gs.to_crs(6933).buffer(cfg.flare_buffer_km * 1000).to_crs(4326)
    print(f"[mask] {len(gs):,} flare sites loaded, buffered {cfg.flare_buffer_km} km")
    return buf


def build_masked_tile(rad_path: Path, cvg_path: Path, out_dir: Path, tile: str,
                      flare_buffers: gpd.GeoSeries | None, cfg: Config) -> dict[str, Path]:
    """Write three single-band rasters for one tile-month:

    rad   float32, nodata where pixel invalid (low coverage or flare), noise-floored
    lit   uint8 0/1, nodata where invalid
    flare uint8 0/1 over all pixels (no nodata) - used for flare_frac and total pixel count
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "rad": out_dir / f"{tile}_rad_masked.tif",
        "lit": out_dir / f"{tile}_lit.tif",
        "flare": out_dir / f"{tile}_flare.tif",
    }

    with rasterio.open(rad_path) as rad, rasterio.open(cvg_path) as cvg:
        base = rad.profile.copy()
        base.update(count=1, compress="deflate", BIGTIFF="IF_SAFER")
        p_rad = {**base, "dtype": "float32", "nodata": NODATA_F}
        p_lit = {**base, "dtype": "uint8", "nodata": NODATA_U8}
        p_flr = {**base, "dtype": "uint8", "nodata": None}

        tile_box = box(*rad.bounds)
        fg = []
        if flare_buffers is not None:
            fg = [g for g in flare_buffers.values if g.intersects(tile_box)]

        with rasterio.open(out["rad"], "w", **p_rad) as d_rad, \
             rasterio.open(out["lit"], "w", **p_lit) as d_lit, \
             rasterio.open(out["flare"], "w", **p_flr) as d_flr:

            for _, window in rad.block_windows(1):
                r = rad.read(1, window=window).astype("float32")
                c = cvg.read(1, window=window)
                wt = windows.transform(window, rad.transform)

                if fg:
                    fm = features.rasterize(
                        ((g, 1) for g in fg), out_shape=r.shape,
                        transform=wt, fill=0, dtype="uint8",
                    )
                else:
                    fm = np.zeros(r.shape, dtype="uint8")

                valid = (c >= cfg.min_cf_cvg) & (fm == 0)
                r = np.where(r < cfg.noise_floor, 0.0, r)

                d_rad.write(np.where(valid, r, NODATA_F).astype("float32"), 1, window=window)
                d_lit.write(
                    np.where(valid, (r >= cfg.lit_threshold).astype("uint8"), NODATA_U8), 1,
                    window=window,
                )
                d_flr.write(fm, 1, window=window)

    return out
