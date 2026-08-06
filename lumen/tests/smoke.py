"""End-to-end smoke test on synthetic data. No downloads required.

Verifies: masking (noise floor, coverage, flare buffer), exactextract zonal stats,
cross-metric derivations, and index math (seasonal z, tiers, sustained-decline flag).

Run:  python tests/smoke.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lumen.config import Config          # noqa: E402
from lumen.index import build            # noqa: E402
from lumen.mask import build_masked_tile, load_flare_buffers  # noqa: E402
from lumen.zonal import _extract         # noqa: E402
from lumen import demo, events, nowcast  # noqa: E402


def make_synthetic(tmp: Path, cfg: Config):
    """1x1 degree tile at 240px/deg over Lagos-ish coordinates (lon 3-4, lat 6-7)."""
    h = w = 240
    transform = from_origin(3.0, 7.0, 1 / 240, 1 / 240)
    profile = dict(driver="GTiff", height=h, width=w, count=1, crs="EPSG:4326",
                   transform=transform, dtype="float32")

    rad = np.full((h, w), 0.1, dtype="float32")   # background noise, below floor
    rad[24:96, 48:120] = 30.0                     # "city": lon 3.2-3.5, lat 6.6-6.9
    rad[160:176, 160:176] = 800.0                 # "flare": around lon 3.7, lat 6.3

    cvg = np.full((h, w), 5, dtype="int16")
    cvg[:, 200:] = 0                              # cloudy stripe: lon > 3.833 invalid

    rad_path, cvg_path = tmp / "rad.tif", tmp / "cvg.tif"
    with rasterio.open(rad_path, "w", **profile) as d:
        d.write(rad, 1)
    with rasterio.open(cvg_path, "w", **{**profile, "dtype": "int16"}) as d:
        d.write(cvg, 1)

    cfg.flares_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Latitude": [6.3], "Longitude": [3.7]}).to_csv(
        cfg.flares_dir / "flares_test.csv", index=False)

    gdf = gpd.GeoDataFrame(
        {"id": ["CITY", "FLARE", "CLOUDY"],
         "iso3": ["NGA"] * 3,
         "name": ["City", "FlareZone", "Cloudy"]},
        geometry=[box(3.15, 6.55, 3.55, 6.95),
                  box(3.60, 6.20, 3.80, 6.40),
                  box(3.85, 6.00, 4.00, 6.40)],
        crs=4326,
    )
    return rad_path, cvg_path, gdf


def test_mask_and_zonal(tmp: Path, cfg: Config):
    rad_path, cvg_path, gdf = make_synthetic(tmp, cfg)
    flares = load_flare_buffers(cfg)
    assert flares is not None and len(flares) == 1

    masked = build_masked_tile(rad_path, cvg_path, tmp / "masked", "T1", flares, cfg)

    rad_st = _extract(masked["rad"], gdf, ["sum", "count"]).rename(
        columns={"sum": "sol_sum", "count": "n_valid"})
    lit_st = _extract(masked["lit"], gdf, ["sum"]).rename(columns={"sum": "lit_px"})
    flr_st = _extract(masked["flare"], gdf, ["sum", "count"]).rename(
        columns={"sum": "flare_px", "count": "n_total"})
    m = rad_st.merge(lit_st, on="id").merge(flr_st, on="id").set_index("id")

    city, flare, cloudy = m.loc["CITY"], m.loc["FLARE"], m.loc["CLOUDY"]

    assert city["sol_sum"] > 1000, f"city SOL too low: {city['sol_sum']}"
    lit_frac = city["lit_px"] / city["n_valid"]
    assert 0.3 < lit_frac < 0.7, f"city lit_frac off: {lit_frac}"
    assert city["flare_px"] == 0

    flare_frac = flare["flare_px"] / flare["n_total"]
    # 5 km circle over a ~22x22 km polygon ~= pi*25/484 ~= 0.16
    assert 0.10 < flare_frac < 0.25, f"flare buffer off: {flare_frac}"
    assert flare["sol_sum"] < 1.0, f"flare radiance leaked: {flare['sol_sum']}"

    valid_frac = cloudy["n_valid"] / cloudy["n_total"]
    assert valid_frac < 0.05, f"cloudy stripe not masked: {valid_frac}"

    print(f"[smoke] mask+zonal OK  (city SOL={city['sol_sum']:.0f}, "
          f"lit_frac={lit_frac:.2f}, flare_frac={flare_frac:.2f}, "
          f"cloudy valid_frac={valid_frac:.3f})")


def test_index(cfg: Config):
    """36 synthetic months, 3 districts; CITY crashes 50% in the last 2 months."""
    rng = np.random.default_rng(7)
    months = [str(p) for p in pd.period_range("2023-01", "2025-12", freq="M")]
    rows = []
    for i, ym in enumerate(months):
        season = 1 + 0.10 * np.sin(2 * np.pi * (i % 12) / 12)
        for did, base in (("CITY", 1000.0), ("FLARE", 300.0), ("CLOUDY", 500.0)):
            sol = base * season * (1 + rng.normal(0, 0.005))
            if did == "CITY" and i >= len(months) - 2:
                sol *= 0.5
            rows.append(dict(id=did, iso3="NGA", name=did.title(), month=ym,
                             sol=sol, rad_mean=sol / 5000, lit_frac=0.3,
                             valid_frac=1.0, flare_frac=0.0, cvg_mean=5.0))
    df = pd.DataFrame(rows)
    cfg.monthly_dir.mkdir(parents=True, exist_ok=True)
    for ym, g in df.groupby("month"):
        g.to_parquet(cfg.monthly_dir / f"{ym}.parquet", index=False)

    panel = build(cfg)
    last = panel[panel["month"] == "2025-12"].set_index("id")

    assert last.loc["CITY", "z"] < -2, f"crash z not negative enough: {last.loc['CITY','z']}"
    assert last.loc["CITY", "flag"] == "sustained_decline", last.loc["CITY", "flag"]
    assert last.loc["CITY", "tier"] in ("A", "B")
    assert abs(last.loc["FLARE", "z"]) < 2 and last.loc["FLARE", "flag"] == ""
    assert last.loc["CITY", "yoy_log"] < -0.5

    print(f"[smoke] index OK  (CITY z={last.loc['CITY','z']:.1f}, "
          f"flag={last.loc['CITY','flag']}, yoy_log={last.loc['CITY','yoy_log']:.2f})")


def test_events_and_nowcast(cfg: Config):
    """Generate the demo panel, then confirm both engines recover its baked-in signal."""
    demo.generate(cfg, seed=7)

    # The naira float is a Nigeria-wide contraction: DiD should be clearly negative.
    naira = events.study(cfg, events.get_event("naira_float_2023"))
    assert naira["did"] < -0.5, f"naira DiD not negative: {naira['did']}"
    assert naira["t_stat"] < -2, f"naira not significant: {naira['t_stat']}"
    assert naira["n_treated"] == 10 and naira["n_control"] > 0

    # AfCFTA is a small, diffuse positive - it should NOT read as a strong effect.
    afcfta = events.study(cfg, events.get_event("afcfta_trading_2021"), post=12)
    assert abs(afcfta["t_stat"]) < abs(naira["t_stat"]), "AfCFTA should be weaker than naira float"

    r = nowcast.backtest(cfg, cfg.out_dir / "demo_gdp.csv")
    assert r["n_obs"] > 0 and r["oos_corr"] is not None
    assert 0.0 <= r["hit_rate"] <= 1.0
    # GDP is built from the lights, so out-of-sample corr must be recoverable.
    assert r["oos_corr"] > 0.3, f"nowcast corr too low: {r['oos_corr']}"

    print(f"[smoke] events+nowcast OK  (naira DiD={naira['did']:.2f} t={naira['t_stat']:.1f}, "
          f"afcfta t={afcfta['t_stat']:.1f}, nowcast corr={r['oos_corr']:.2f})")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cfg = Config(data_dir=tmp / "data")
        cfg.ensure_dirs()
        test_mask_and_zonal(tmp, cfg)
        test_index(cfg)
    with tempfile.TemporaryDirectory() as td:
        cfg = Config(data_dir=Path(td) / "data")
        cfg.ensure_dirs()
        test_events_and_nowcast(cfg)
        print("[smoke] ALL PASS")
