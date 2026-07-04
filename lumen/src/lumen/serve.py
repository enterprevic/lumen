"""Local map dashboard for the activity index. Stdlib http.server only.

Joins activity_panel.parquet to boundaries.parquet per month and serves district
polygons colored by anomaly z, plus a Leaflet page. Leaflet loads from CDN, so
this is a local viewer, not the CSP-hardened production dashboard.

  GET /                     the map page
  GET /api/meta             months, iso3 list, z-range
  GET /api/geojson?month=   districts as GeoJSON for one month, joined to index
  GET /api/series?id=       one district's monthly time series
"""
from __future__ import annotations

import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import Config

_PAGE = Path(__file__).parent / "static" / "map.html"


def _clean(v):
    """JSON-safe: NaN/inf -> None, numpy scalars -> python, rounded for display."""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not np.isfinite(f) else round(f, 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


class _Data:
    """Loads panel + boundaries once, serves per-month slices."""

    def __init__(self, cfg: Config):
        if not cfg.panel_path.exists():
            raise SystemExit(
                f"No panel at {cfg.panel_path}. Run `lumen index` (real data) "
                "or `lumen demo` (synthetic) first."
            )
        if not cfg.boundaries_path.exists():
            raise SystemExit(
                f"No boundaries at {cfg.boundaries_path}. Run `lumen boundaries <file>` "
                "or `lumen demo` first."
            )
        self.panel = pd.read_parquet(cfg.panel_path)
        self.geo = gpd.read_parquet(cfg.boundaries_path)[["id", "geometry"]]
        # Simplify geometries to keep GeoJSON payloads small.
        try:
            self.geo["geometry"] = self.geo.geometry.simplify(0.01, preserve_topology=True)
        except Exception:
            pass
        self.months = sorted(self.panel["month"].dropna().unique().tolist())
        finite_z = self.panel["z"].replace([np.inf, -np.inf], np.nan).dropna()
        # 1st/99th pct color domain so extreme outliers don't flatten the ramp.
        if len(finite_z):
            self.z_lo = float(np.nanpercentile(finite_z, 1))
            self.z_hi = float(np.nanpercentile(finite_z, 99))
        else:
            self.z_lo, self.z_hi = -3.0, 3.0

    def meta(self) -> dict:
        return {
            "months": self.months,
            "iso3": sorted(self.panel["iso3"].dropna().unique().tolist()),
            "z_lo": round(self.z_lo, 3),
            "z_hi": round(self.z_hi, 3),
            "latest": self.months[-1] if self.months else None,
            "n_districts": int(self.panel["id"].nunique()),
        }

    @lru_cache(maxsize=64)
    def geojson(self, month: str) -> str:
        cols = ["id", "iso3", "name", "sol", "z", "z_3m", "yoy_log", "tier", "flag"]
        m = self.panel[self.panel["month"] == month]
        m = m[[c for c in cols if c in m.columns]]
        g = self.geo.merge(m, on="id", how="inner")

        features = []
        for _, row in g.iterrows():
            props = {c: _clean(row[c]) for c in m.columns}
            features.append({
                "type": "Feature",
                "geometry": row["geometry"].__geo_interface__,
                "properties": props,
            })
        return json.dumps({"type": "FeatureCollection", "month": month,
                           "features": features})

    def series(self, did: str) -> dict:
        s = self.panel[self.panel["id"] == did].sort_values("month")
        if s.empty:
            return {"id": did, "points": []}
        name = s["name"].iloc[0] if "name" in s else did
        iso3 = s["iso3"].iloc[0] if "iso3" in s else ""
        pts = [
            {"month": r["month"], "z": _clean(r.get("z")),
             "z_3m": _clean(r.get("z_3m")), "sol": _clean(r.get("sol")),
             "yoy_log": _clean(r.get("yoy_log")), "tier": r.get("tier"),
             "flag": r.get("flag") or ""}
            for _, r in s.iterrows()
        ]
        return {"id": did, "name": name, "iso3": iso3, "points": pts}


def _make_handler(data: _Data):
    page_html = _PAGE.read_text() if _PAGE.exists() else "<h1>map.html missing</h1>"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):  # quiet
            pass

        def _send(self, body: str, ctype: str, code: int = 200):
            payload = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(page_html, "text/html; charset=utf-8")
                if u.path == "/api/meta":
                    return self._send(json.dumps(data.meta()), "application/json")
                if u.path == "/api/geojson":
                    month = (q.get("month") or [data.months[-1]])[0]
                    if month not in data.months:
                        return self._send(json.dumps({"error": "unknown month"}),
                                          "application/json", 404)
                    return self._send(data.geojson(month), "application/json")
                if u.path == "/api/series":
                    did = (q.get("id") or [""])[0]
                    return self._send(json.dumps(data.series(did)), "application/json")
                return self._send(json.dumps({"error": "not found"}),
                                  "application/json", 404)
            except Exception as e:  # never leak a stack trace to the browser
                return self._send(json.dumps({"error": str(e)}),
                                  "application/json", 500)

    return Handler


def serve(cfg: Config, host: str = "127.0.0.1", port: int = 8000) -> None:
    data = _Data(cfg)
    handler = _make_handler(data)
    httpd = ThreadingHTTPServer((host, port), handler)
    meta = data.meta()
    print(f"[serve] LUMEN map dashboard on http://{host}:{port}")
    print(f"[serve] {meta['n_districts']} districts, {len(meta['months'])} months "
          f"({meta['months'][0]}..{meta['months'][-1]})")
    print("[serve] Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] stopped")
        httpd.shutdown()
