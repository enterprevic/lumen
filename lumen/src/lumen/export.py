from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import Config


def _clean(v):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python."""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def export(cfg: Config, iso3: str | None = None, simplify_km: float = 1.0,
           series_months: int = 60, movers_n: int = 200) -> None:
    """Write the dashboard/API data contract to data/out/site/.

    iso3       restrict to one country (recommended for a GeoJSON-based demo;
               global ADM2 GeoJSON is large — use PMTiles for the global map).
    simplify_km  geometry simplification tolerance, approx km.
    """
    if not cfg.panel_path.exists():
        raise SystemExit("No panel. Run: lumen index")
    if not cfg.boundaries_path.exists():
        raise SystemExit("No boundaries. Run: lumen boundaries <path>")

    site = cfg.out_dir / "site"
    site.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(cfg.panel_path)
    gdf = gpd.read_parquet(cfg.boundaries_path)

    if iso3:
        iso3 = iso3.upper()
        panel = panel[panel["iso3"] == iso3]
        gdf = gdf[gdf["iso3"] == iso3]
        if panel.empty:
            raise SystemExit(f"No rows for iso3={iso3}. Present: "
                             f"{sorted(panel['iso3'].dropna().unique())[:20]}")

    latest = panel["month"].max()
    cur = panel[panel["month"] == latest].set_index("id")

    # --- latest.geojson: geometry + current-month attributes ---
    tol_deg = simplify_km / 111.0
    g = gdf.copy()
    g["geometry"] = g.geometry.simplify(tol_deg, preserve_topology=True)
    attr_cols = ["z", "z_3m", "yoy_log", "tier", "flag", "sol", "lit_frac", "valid_frac"]
    for c in attr_cols:
        g[c] = g["id"].map(cur[c]) if c in cur.columns else None
    g = g[g["id"].isin(cur.index)]  # only districts with a current reading

    feats = []
    for _, row in g.iterrows():
        props = {"id": row["id"], "name": row.get("name"), "iso3": row.get("iso3")}
        for c in attr_cols:
            props[c] = _clean(row[c])
        feats.append({"type": "Feature",
                      "geometry": row["geometry"].__geo_interface__,
                      "properties": props})
    geojson = {"type": "FeatureCollection", "features": feats,
               "metadata": {"month": latest, "n": len(feats), "iso3": iso3}}
    (site / "latest.geojson").write_text(json.dumps(geojson))

    # --- series.json: per-district recent history for sparklines ---
    keep_months = [str(p) for p in pd.period_range(end=latest, periods=series_months, freq="M")]
    hist = panel[panel["month"].isin(keep_months)].sort_values("month")
    series: dict[str, list] = {}
    for did, grp in hist.groupby("id"):
        series[str(did)] = [
            {"m": m, "sol": _clean(s), "z": _clean(z)}
            for m, s, z in zip(grp["month"], grp["sol"], grp["z"])
        ]
    (site / "series.json").write_text(json.dumps(series))

    # --- summary.json: headline numbers + movers ---
    scored = cur[cur["tier"] != "C"].dropna(subset=["z"])
    def _movers(df):
        cols = ["name", "iso3", "z", "z_3m", "yoy_log", "tier", "flag"]
        out = []
        for did, r in df.iterrows():
            rec = {"id": did}
            rec.update({c: _clean(r.get(c)) for c in cols})
            out.append(rec)
        return out
    summary = {
        "month": latest,
        "iso3": iso3,
        "n_districts": int(cur.index.nunique()),
        "n_scored": int(len(scored)),
        "tier_counts": {k: int(v) for k, v in cur["tier"].value_counts().items()},
        "n_flagged": int((cur["flag"].fillna("") != "").sum()),
        "declines": _movers(scored.nsmallest(movers_n, "z")),
        "surges": _movers(scored.nlargest(movers_n, "z")),
        "flagged": _movers(scored[scored["flag"].fillna("") != ""]),
    }
    (site / "summary.json").write_text(json.dumps(summary, indent=2))

    total_kb = sum((site / f).stat().st_size for f in
                   ("latest.geojson", "series.json", "summary.json")) / 1024
    print(f"[export] {latest} {iso3 or 'GLOBAL'}: {len(feats):,} districts, "
          f"{summary['n_flagged']} flagged -> {site} ({total_kb:.0f} KB)")
