"""Multi-year structural-change and coverage analysis over the activity panel.

These are the signals that hold up at ADM2: not noisy single-month anomalies, but
multi-year trends in districts that are actually readable. Two functions:

- coverage(): which districts nightlights can measure at all (the addressable universe).
- structural_change(): multi-year growth/decline for high-confidence lit districts.

Both restrict to reliable districts and report confidence, because the honest product
is "what changed over years in places we can see", not "this month's z everywhere".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config


def _reliable_names(df: pd.DataFrame, min_scored: float, min_sol: float) -> list[str]:
    """Districts scored (tier A/B) at least `min_scored` of months and lit enough to read."""
    g = df.groupby("name").agg(
        scored=("tier", lambda s: (s != "C").mean()),
        sol=("sol", "mean"),
    )
    return g[(g["scored"] >= min_scored) & (g["sol"] >= min_sol)].index.tolist()


def coverage(cfg: Config, min_scored: float = 0.5) -> pd.DataFrame:
    """The readability map: per-district share of months with reliable data.

    Nightlights can't measure dark rural districts (they carry little electrified
    light and are cloud-prone). This quantifies exactly which districts are in the
    addressable universe and which are not.
    """
    df = pd.read_parquet(cfg.panel_path)
    cov = (df.groupby(["id", "iso3", "name"])
           .agg(scored_frac=("tier", lambda s: (s != "C").mean()),
                mean_sol=("sol", "mean"),
                mean_lit_frac=("lit_frac", "mean"),
                n_months=("month", "nunique"))
           .reset_index()
           .sort_values("scored_frac", ascending=False))
    cov["readable"] = cov["scored_frac"] >= min_scored

    out = cfg.out_dir / "coverage.csv"
    cov.round(4).to_csv(out, index=False)
    n_read = int(cov["readable"].sum())
    print(f"[coverage] {n_read} of {len(cov)} districts readable (>={min_scored:.0%} of months) "
          f"-> {out}")
    print(f"[coverage] the other {len(cov) - n_read} are too dim (low light-to-noise) or "
          "cloud-blocked too often to read reliably - not necessarily dark, just below the "
          "confidence bar.")
    return cov


def structural_change(cfg: Config, start_year: int | None = None,
                      end_year: int | None = None, min_scored: float = 0.7,
                      min_sol: float = 300.0, top: int = 15) -> pd.DataFrame:
    """Multi-year trend in sum-of-lights for high-confidence lit districts.

    Fits an OLS trend on annual-mean log(SOL) across all years, not a fragile
    two-endpoint comparison (a single noisy year would otherwise dominate). Reports
    the annualised trend, the total modelled change over the span, and an R2 that
    flags districts whose "trend" is really just volatility. A steadily declining
    lit city (high R2, negative slope) is the defensible structural story.
    """
    df = pd.read_parquet(cfg.panel_path)
    df = df[df["tier"] != "C"].copy()
    df["year"] = df["month"].str[:4].astype(int)

    years = sorted(df["year"].unique())
    y0 = start_year or years[0]
    y1 = end_year or years[-1]
    df = df[(df["year"] >= y0) & (df["year"] <= y1)]

    names = _reliable_names(pd.read_parquet(cfg.panel_path), min_scored, min_sol)
    df = df[df["name"].isin(names)]

    ann = df.groupby(["name", "iso3", "year"])["sol"].mean().reset_index()
    ann["log_sol"] = np.log(ann["sol"].clip(lower=1))

    rows = []
    span = max(y1 - y0, 1)
    for (name, iso3), g in ann.groupby(["name", "iso3"]):
        if g["year"].nunique() < 3:
            continue
        x = g["year"].values - y0
        y = g["log_sol"].values
        # OLS slope of log(SOL) on year -> annualised growth; R2 = how trend-like it is.
        X = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (resid @ resid) / ss_tot if ss_tot > 0 else 0.0
        ann_pct = (np.exp(beta[1]) - 1) * 100          # per-year %
        total_pct = (np.exp(beta[1] * span) - 1) * 100  # modelled over the span
        rows.append(dict(name=name, iso3=iso3, ann_pct=ann_pct,
                         total_pct=total_pct, r2=r2, n_years=g["year"].nunique()))

    m = pd.DataFrame(rows).sort_values("total_pct").reset_index(drop=True)
    out = cfg.out_dir / "structural_change.csv"
    m.round(3).to_csv(out, index=False)

    # Only call a trend "steady" when the line actually fits (R2 >= 0.5).
    steady = m[m["r2"] >= 0.5]
    print(f"\n== Structural trend {y0}-{y1} "
          f"({len(m)} high-confidence lit districts, log-linear fit) ==")
    print(f"median annualised trend: {m['ann_pct'].median():+.1f}%/yr\n")
    cols = ["name", "iso3", "ann_pct", "total_pct", "r2", "n_years"]
    print(f"steadiest DECLINES (R2>=0.5 - a real trend, not just a noisy year):")
    print(steady.head(top)[cols].to_string(index=False))
    print(f"\nsteadiest GAINS (R2>=0.5):")
    print(steady.tail(top)[cols].iloc[::-1].to_string(index=False))
    print(f"\n[trends] wrote {out} (all districts, with R2). Low-R2 rows are volatile, "
          "not trending - verify with `lumen trajectory <name>`.")
    return m


def _fit_trend(g: pd.DataFrame, y0: int, span: int, label_col: str) -> dict | None:
    """Log-linear trend over annual SOL for one unit (district or state)."""
    if g["year"].nunique() < 3:
        return None
    x = g["year"].values - y0
    y = np.log(g["sol"].clip(lower=1).values)
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / ss_tot if ss_tot > 0 else 0.0
    return {
        "name": g[label_col].iloc[0],
        "iso3": g["iso3"].iloc[0] if "iso3" in g else "",
        "ann_pct": _n((np.exp(beta[1]) - 1) * 100),
        "total_pct": _n((np.exp(beta[1] * span) - 1) * 100),
        "r2": _n(r2), "n_years": int(g["year"].nunique()),
        "series": [{"year": int(r.year), "sol": _n(r.sol)}
                   for r in g.sort_values("year").itertuples()],
    }


def structural_change_json(cfg: Config, min_scored: float = 0.3,
                           min_sol: float = 0.0) -> dict:
    """Trend fit for the dashboard, grouped by state (ADM1) when available.

    Includes every district with enough scored months to fit a trend - no arbitrary
    brightness/coverage cutoff that would drop readable districts (that was hiding
    real places like Abakaliki). Confidence is carried by R2 and each district's
    `coverage` (scored fraction), shown in the UI, not by exclusion.

    Each state's trend is fit on its aggregate SOL, with its districts nested under
    it. Falls back to a flat district list if no `state` column exists.
    """
    panel = pd.read_parquet(cfg.panel_path)
    df = panel[panel["tier"] != "C"].copy()
    df["year"] = df["month"].str[:4].astype(int)
    years = sorted(df["year"].unique())
    y0, y1 = years[0], years[-1]
    span = max(y1 - y0, 1)

    # Per-district coverage (scored share of all months), kept for display.
    n_all_months = panel["month"].nunique()
    cov_frac = (df.groupby("name")["month"].nunique() / n_all_months).to_dict()

    # Keep any district scored in at least `min_scored` of months - low bar, because
    # even part-year-readable districts get a legitimate (if noisier) trend.
    names = [n for n, c in cov_frac.items() if c >= min_scored]
    df = df[df["name"].isin(names)]

    # Bring in the state column from the boundaries, if it's been assigned.
    has_states = False
    try:
        import geopandas as gpd
        bnd = gpd.read_parquet(cfg.boundaries_path)
        if "state" in bnd.columns:
            df = df.merge(bnd[["id", "state"]], on="id", how="left")
            has_states = bool(df["state"].notna().any())
    except Exception:
        pass

    # District-level trends (used flat and nested).
    ann = df.groupby(["name", "iso3", "year"] + (["state"] if has_states else []),
                     as_index=False)["sol"].mean()
    districts = [d for d in (_fit_trend(g, y0, span, "name")
                 for _, g in ann.groupby("name")) if d]
    state_of = (df.drop_duplicates("name").set_index("name")["state"].to_dict()
                if has_states else {})
    for d in districts:
        d["coverage"] = _n(cov_frac.get(d["name"], 0) * 100)  # % of months scored
        if has_states:
            d["state"] = state_of.get(d["name"])
    districts.sort(key=lambda d: d["total_pct"] if d["total_pct"] is not None else 0)

    out = {"y0": int(y0), "y1": int(y1), "n": len(districts),
           "min_scored": min_scored, "min_sol": min_sol,
           "has_states": has_states, "districts": districts}
    vals = [d["ann_pct"] for d in districts if d["ann_pct"] is not None]
    out["median_ann_pct"] = _n(float(np.median(vals)) if vals else None)

    if has_states:
        # Total LGAs per state (from boundaries) for the "readable X of Y" context.
        total_lgas = bnd.groupby("state")["id"].nunique().to_dict()

        # State trend on aggregate SOL (sum of the state's readable districts / year).
        sagg = df.dropna(subset=["state"]).groupby(["state", "year"], as_index=False)["sol"].sum()
        sagg["iso3"] = df["iso3"].iloc[0]
        states = []
        by_state = {s: [] for s in sagg["state"].unique()}
        for d in districts:
            if d.get("state") in by_state:
                by_state[d["state"]].append(d)
        for s, g in sagg.groupby("state"):
            g = g.assign(name=s)
            t = _fit_trend(g, y0, span, "name")
            if not t:
                continue
            kids = sorted(by_state.get(s, []),
                          key=lambda d: d["total_pct"] if d["total_pct"] is not None else 0)
            t["n_districts"] = len(kids)
            t["total_lgas"] = int(total_lgas.get(s, len(kids)))
            t["districts"] = kids
            states.append(t)
        states.sort(key=lambda d: d["total_pct"] if d["total_pct"] is not None else 0)
        out["states"] = states

    return out


def _n(v):
    if v is None:
        return None
    f = float(v)
    return None if not np.isfinite(f) else round(f, 2)


def trajectory(cfg: Config, name: str) -> pd.DataFrame:
    """Full monthly SOL + z trajectory for one district (to verify a trend is real)."""
    df = pd.read_parquet(cfg.panel_path)
    s = df[df["name"].str.lower() == name.lower()].sort_values("month")
    if s.empty:
        raise SystemExit(f"No district named '{name}'. Check spelling.")
    s = s[["month", "sol", "z", "z_3m", "tier", "flag"]]

    print(f"\n== {name}: monthly trajectory ==")
    yearly = s.assign(year=s["month"].str[:4]).groupby("year").agg(
        mean_sol=("sol", "mean"),
        scored_months=("tier", lambda t: (t != "C").sum())).round(0)
    print(yearly.to_string())
    print(f"\n{len(s)} months, {(s['tier'] != 'C').sum()} scored. "
          f"Full detail in the returned frame.")
    return s
