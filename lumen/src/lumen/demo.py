"""Synthetic panel + boundaries in the real output schema, for viewing without EOG.

Writes monthly parquet files matching zonal.process_month output, runs index.build
over them, and writes rectangular-district boundaries. Outputs are byte-compatible
with the real pipeline, so serve.py / events.py / nowcast.py read either unchanged.

The demo is West-Africa-focused so the event-study and nowcast have something to
chew on: Nigerian ADM1 states plus ECOWAS countries, with responses anchored to
the real dates in events.CATALOG. These numbers are FABRICATED for illustration --
never quote them; they exist so the machinery is demonstrable before real VIIRS.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from . import index as idx
from .config import Config

# Nigerian ADM1 states (subset, name -> approx centroid lon/lat). Enough spread to
# show regional heterogeneity in event response (Lagos/border/oil states differ).
_NGA_STATES = [
    ("Lagos", 3.4, 6.5), ("Kano", 8.5, 12.0), ("Rivers", 6.9, 4.8),
    ("Kaduna", 7.4, 10.5), ("Oyo", 3.9, 8.2), ("Borno", 13.1, 11.8),
    ("Delta", 5.7, 5.7), ("Sokoto", 5.2, 13.1), ("FCT Abuja", 7.5, 9.1),
    ("Katsina", 7.6, 12.9),
]

# ECOWAS countries as single regions (iso3, name, centroid lon/lat, baseline SOL).
_ECOWAS_COUNTRIES = [
    ("GHA", "Ghana", -1.0, 7.9, 1400), ("CIV", "Cote d'Ivoire", -5.5, 7.5, 1200),
    ("SEN", "Senegal", -14.5, 14.5, 900), ("BEN", "Benin", 2.3, 9.3, 500),
    ("TGO", "Togo", 0.8, 8.6, 450), ("NER", "Niger", 8.1, 17.6, 300),
    ("BFA", "Burkina Faso", -1.7, 12.2, 400), ("MLI", "Mali", -4.0, 17.6, 350),
    ("GIN", "Guinea", -10.9, 10.4, 350), ("SLE", "Sierra Leone", -11.8, 8.5, 250),
    ("LBR", "Liberia", -9.4, 6.4, 220), ("GNB", "Guinea-Bissau", -15.2, 12.0, 120),
    ("GMB", "Gambia", -15.4, 13.4, 130), ("CPV", "Cabo Verde", -23.6, 16.0, 90),
]

# Event responses keyed to events.CATALOG dates. Each: month the shock lands, the
# per-month log drift it adds while active, and which regions it touches.
# (event_month, iso3_or_"NGA-state", magnitude_per_active_month, ramp_months)
_RESPONSES = [
    # Nigeria FX float + subsidy removal, mid-2023: broad contraction, worst in
    # transport/import-heavy states.
    ("2023-06", "NGA", -0.06, 4),
    ("2023-06", "Lagos", -0.05, 4),
    ("2023-06", "Kano", -0.04, 4),
    # Niger coup / ECOWAS sanctions + border, Jul 2023: sharp Niger drop.
    ("2023-07", "NER", -0.14, 3),
    ("2023-07", "Sokoto", -0.03, 3),   # Nigerian border state spillover
    ("2023-07", "Katsina", -0.03, 3),
    # Nigeria land-border closure Aug 2019 -> reopen late 2020.
    ("2019-08", "BEN", -0.05, 6),
    ("2019-08", "Sokoto", -0.03, 6),
    ("2019-08", "Katsina", -0.03, 6),
    # AfCFTA trading Jan 2021: slow lift for trade-corridor economies.
    ("2021-01", "GHA", +0.015, 12),
    ("2021-01", "CIV", +0.015, 12),
    ("2021-01", "SEN", +0.012, 12),
    ("2021-01", "Lagos", +0.012, 12),
]

_START = "2018-01"
_END = "2024-12"


def _build_districts() -> gpd.GeoDataFrame:
    rows, geoms = [], []
    for k, (name, lon, lat) in enumerate(_NGA_STATES):
        rows.append({"id": f"NGA-{k:02d}", "iso3": "NGA", "name": name})
        geoms.append(box(lon - 0.9, lat - 0.9, lon + 0.9, lat + 0.9))
    for iso3, name, lon, lat, _base in _ECOWAS_COUNTRIES:
        rows.append({"id": f"{iso3}-00", "iso3": iso3, "name": name})
        geoms.append(box(lon - 1.2, lat - 1.2, lon + 1.2, lat + 1.2))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=4326)


def _response_for(iso3: str, name: str, per: pd.Period) -> float:
    """Cumulative log multiplier from all events active at this month for a region."""
    mult = 0.0
    for ev_month, target, mag, ramp in _RESPONSES:
        if target != iso3 and target != name:
            continue
        start = pd.Period(ev_month, freq="M")
        age = (per - start).n
        if 0 <= age < ramp:
            mult += mag * (age + 1)      # ramp in linearly over the window
        elif age >= ramp:
            mult += mag * ramp           # then hold the accumulated effect
    return mult


def _synth_month(gdf: gpd.GeoDataFrame, per: pd.Period, base: dict, rng) -> pd.DataFrame:
    cal_month = per.month
    season = 1 + 0.10 * np.sin(2 * np.pi * (cal_month - 1) / 12)
    ym = str(per)

    rows = []
    for _, r in gdf.iterrows():
        did, iso3, name = r["id"], r["iso3"], r["name"]
        b = base[did]
        drift = _response_for(iso3, name, per)
        trend = 0.02 * ((per - pd.Period(_START, freq="M")).n / 12.0)  # gentle growth
        sol = b * season * np.exp(trend + drift) * (1 + rng.normal(0, 0.02))

        wet = iso3 in ("NGA", "GHA", "CIV", "LBR", "SLE") and cal_month in (7, 8)
        cvg_mean = rng.uniform(1.0, 2.5) if wet else rng.uniform(3.5, 6.0)
        valid_frac = rng.uniform(0.3, 0.55) if wet else rng.uniform(0.85, 1.0)
        lit_frac = float(np.clip(0.02 + 0.15 * (b / 1500.0), 0.005, 0.9))
        flare_frac = 0.15 if name in ("Rivers", "Delta") else rng.uniform(0, 0.03)

        rows.append(dict(
            id=did, iso3=iso3, name=name, month=ym,
            sol=float(max(sol, 1.0)),
            rad_mean=float(sol / 5000.0),
            lit_frac=lit_frac,
            valid_frac=float(valid_frac),
            flare_frac=float(flare_frac),
            cvg_mean=float(cvg_mean),
        ))
    return pd.DataFrame(rows)


def generate(cfg: Config, seed: int = 7, force: bool = False) -> None:
    # Refuse to scribble synthetic months into a directory that holds real output,
    # which would silently contaminate the index (demo rows have distinct ids, but
    # they still get concatenated). Clear the data dir or pass force=True.
    existing = list(cfg.monthly_dir.glob("*.parquet"))
    if existing and not force:
        raise SystemExit(
            f"{len(existing)} monthly file(s) already in {cfg.monthly_dir}. "
            "`lumen demo` would mix synthetic data with them. Delete data/out/monthly/ "
            "(and data/interim/boundaries.parquet) first, or pass --force."
        )

    rng = np.random.default_rng(seed)

    gdf = _build_districts()
    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(cfg.boundaries_path)
    print(f"[demo] wrote {len(gdf):,} synthetic regions "
          f"({(gdf['iso3'] == 'NGA').sum()} NGA states + "
          f"{gdf['iso3'].nunique() - 1} ECOWAS countries) -> {cfg.boundaries_path}")

    ecowas_base = {iso3: b for iso3, _n, _lon, _lat, b in _ECOWAS_COUNTRIES}
    base = {}
    for _, r in gdf.iterrows():
        if r["iso3"] == "NGA":
            base[r["id"]] = float(rng.uniform(400, 2000))
        else:
            base[r["id"]] = float(ecowas_base[r["iso3"]] * rng.uniform(0.9, 1.1))

    months = pd.period_range(_START, _END, freq="M")
    cfg.monthly_dir.mkdir(parents=True, exist_ok=True)
    for per in months:
        _synth_month(gdf, per, base, rng).to_parquet(
            cfg.monthly_dir / f"{per}.parquet", index=False)
    print(f"[demo] wrote {len(months)} monthly files ({months[0]}..{months[-1]})")

    idx.build(cfg)
    write_demo_gdp(cfg)
    print("[demo] done. Try:  lumen serve   |   lumen events   |   "
          "lumen nowcast data/out/demo_gdp.csv")


def write_demo_gdp(cfg: Config) -> None:
    """Synthetic annual GDP correlated with the demo lights, for nowcast backtests.

    Real use replaces this with WDI (country) or NBS (Nigerian state) GDP. Written
    from the same panel so the nowcast has a signal to recover -- clearly synthetic.
    """
    panel = pd.read_parquet(cfg.panel_path)
    ok = panel[panel["tier"] != "C"].copy()
    ok["year"] = ok["month"].str[:4].astype(int)
    ann = ok.groupby(["iso3", "year"]).agg(sol=("sol", "sum")).reset_index()
    ann["log_sol"] = np.log(ann["sol"].clip(lower=1))

    rng = np.random.default_rng(11)
    # GDP = elasticity ~0.3 on lights + region level + noise, then exponentiate.
    ann = ann.sort_values(["iso3", "year"])
    ann["dsol"] = ann.groupby("iso3")["log_sol"].diff().fillna(0)
    ann["dgdp"] = 0.3 * ann["dsol"] + rng.normal(0, 0.02, len(ann))
    ann["log_gdp"] = ann.groupby("iso3")["dgdp"].cumsum() + 10.0
    ann["gdp"] = np.exp(ann["log_gdp"])

    out = ann[["iso3", "year", "gdp"]]
    path = cfg.out_dir / "demo_gdp.csv"
    out.to_csv(path, index=False)
    print(f"[demo] wrote synthetic GDP -> {path} "
          f"({out['iso3'].nunique()} countries, {out['year'].nunique()} years)")
