"""NASA Black Marble (VNP46A3) source adapter.

An alternative to the EOG downloader for when EOG registration is closed. Uses the
World Bank `blackmarblepy` package to fetch + mosaic the monthly composite over the
prepared boundaries, writes a radiance + observation-count GeoTIFF pair, then runs
the SAME mask -> zonal -> index pipeline as the EOG path. Downstream code is unchanged.

Auth: a free NASA Earthdata bearer token in BLACKMARBLE_TOKEN (or .env). Get one at
https://urs.earthdata.nasa.gov -> Generate Token.

Two product differences from EOG, handled here:
  - Black Marble radiance is already atmospheric/lunar-corrected; no stray-light variant.
  - There is no cloud-free-coverage tile. VNP46A3 carries a per-pixel observation
    count (`NearNadir_Composite_Snow_Free_Num` / `_Quality`) which we write as the
    `cvg` band so the existing `min_cf_cvg` mask still applies.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_bounds

from .config import Config, load_env

_RAD_VAR = "NearNadir_Composite_Snow_Free"
_NUM_VAR = "NearNadir_Composite_Snow_Free_Num"   # per-pixel observation count


def _token() -> str:
    load_env()
    tok = os.environ.get("BLACKMARBLE_TOKEN")
    if not tok:
        raise SystemExit(
            "Set BLACKMARBLE_TOKEN (free NASA Earthdata token at "
            "https://urs.earthdata.nasa.gov -> Generate Token). Put it in .env."
        )
    return tok


def bm_tile_paths(cfg: Config, ym_dash: str) -> dict[str, Path] | None:
    """Radiance + obs-count GeoTIFF paths for a Black Marble month, or None if missing."""
    ym = ym_dash.replace("-", "")
    d = cfg.raw_dir / "blackmarble" / ym
    rad, cvg = d / "rad.tif", d / "cvg.tif"
    return {"rad": rad, "cvg": cvg} if rad.exists() and cvg.exists() else None


def _write_band(arr: np.ndarray, bounds, out: Path, dtype: str, nodata) -> None:
    h, w = arr.shape
    transform = from_bounds(*bounds, w, h)
    out.parent.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", height=h, width=w, count=1, crs="EPSG:4326",
                   transform=transform, dtype=dtype, nodata=nodata,
                   compress="deflate", BIGTIFF="IF_SAFER")
    with rasterio.open(out, "w", **profile) as d:
        d.write(arr.astype(dtype), 1)


def fetch_month(cfg: Config, ym_dash: str) -> bool:
    """Download + mosaic VNP46A3 for one month over the boundaries. False if unavailable."""
    from blackmarble import Product
    from blackmarble.raster import bm_raster

    if not cfg.boundaries_path.exists():
        raise SystemExit("No boundaries prepared. Run: lumen boundaries <path>")
    if bm_tile_paths(cfg, ym_dash):
        print(f"[bm] {ym_dash}: already present, skipping")
        return True

    gdf = gpd.read_parquet(cfg.boundaries_path)
    y, m = int(ym_dash[:4]), int(ym_dash[5:7])
    token = _token()

    # Share one download cache across both variable reads: blackmarblepy skips
    # re-downloading H5 tiles already in output_directory, so only the first call
    # hits the network. Without this each bm_raster uses a fresh tempdir and the
    # tiles download twice.
    cache = cfg.interim_dir / "bm_cache" / ym_dash.replace("-", "")
    cache.mkdir(parents=True, exist_ok=True)
    try:
        # VNP46A3 defaults to the near-nadir snow-free radiance layer.
        ds = bm_raster(gdf, product_id=Product.VNP46A3, date_range=date(y, m, 1),
                       token=token, variable=_RAD_VAR, output_directory=cache)
        num = bm_raster(gdf, product_id=Product.VNP46A3, date_range=date(y, m, 1),
                        token=token, variable=_NUM_VAR, output_directory=cache)
    except Exception as e:
        print(f"[bm] {ym_dash}: fetch failed ({type(e).__name__}: {e})")
        return False

    rad = _first_band(ds, _RAD_VAR)
    obs = _first_band(num, _NUM_VAR)
    if rad is None:
        print(f"[bm] {ym_dash}: no data returned (not published yet?)")
        return False

    bounds = _bounds(ds)
    out = cfg.raw_dir / "blackmarble" / ym_dash.replace("-", "")
    # Radiance NaNs (water/no-data) -> a sentinel the mask reads as invalid.
    rad_f = np.nan_to_num(rad, nan=-9999.0).astype("float32")
    obs_i = np.nan_to_num(obs, nan=0.0).astype("int16") if obs is not None \
        else np.ones_like(rad, dtype="int16")
    _write_band(rad_f, bounds, out / "rad.tif", "float32", -9999.0)
    _write_band(obs_i, bounds, out / "cvg.tif", "int16", 0)

    import shutil
    shutil.rmtree(cache, ignore_errors=True)  # H5 tiles served their purpose

    print(f"[bm] {ym_dash}: wrote {rad.shape[1]}x{rad.shape[0]} raster -> {out}")
    return True


def _first_band(ds, var: str):
    """Pull the 2-D array for `var` from the xarray Dataset (drop any time dim)."""
    if ds is None or var not in ds:
        # blackmarblepy sometimes names the variable generically; take the first.
        if ds is None or not len(ds.data_vars):
            return None
        var = list(ds.data_vars)[0]
    a = ds[var].values
    return a[0] if a.ndim == 3 else a


def _bounds(ds):
    x, y = ds["x"].values, ds["y"].values
    dx = abs(x[1] - x[0]) / 2 if len(x) > 1 else 0.002
    dy = abs(y[1] - y[0]) / 2 if len(y) > 1 else 0.002
    return (x.min() - dx, y.min() - dy, x.max() + dx, y.max() + dy)


def process_month(cfg: Config, ym_dash: str):
    """Run the shared mask -> zonal path over the Black Marble raster for one month."""
    from . import zonal
    tp = bm_tile_paths(cfg, ym_dash)
    if tp is None:
        print(f"[bm] {ym_dash}: no raster (run `lumen bm-fetch {ym_dash}` first)")
        return None
    return zonal.process_month(cfg, ym_dash, tiles=[("blackmarble", tp)])


def delete_raw(cfg: Config, ym_dash: str) -> None:
    import shutil
    d = cfg.raw_dir / "blackmarble" / ym_dash.replace("-", "")
    if d.exists():
        shutil.rmtree(d)
