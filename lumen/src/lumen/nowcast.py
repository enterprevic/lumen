"""GDP nowcast: predict GDP growth from lights, backtested out-of-sample.

`validate.py` fits one pooled elasticity in-sample; this fits a rolling-origin
model that only ever sees the past, so the reported correlation and RMSE are the
honest out-of-sample numbers an investor would ask for. The model is intentionally
simple -- one lag of lights growth, pooled across regions with region intercepts --
because at this sample size anything fancier overfits.

Inputs:
  panel                 from `lumen index` / `lumen demo`
  gdp_csv               columns: iso3, year, gdp (constant-price; WDI NY.GDP.MKTP.KD)
                        or a state-level equivalent (e.g. NBS Nigerian state GDP).

Until real VIIRS + real GDP are wired in, results run on the synthetic panel and
are labelled as such by the dashboard -- do not quote synthetic numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def _annual_lights(panel: pd.DataFrame, level: str, min_months: int) -> pd.DataFrame:
    """Sum-of-lights per (region, year). level='iso3' (country) or 'id' (district).

    Keeps both `iso3` and a `region` key (the grouping unit) so callers can merge
    on whichever the GDP file provides.
    """
    ok = panel[panel["tier"] != "C"].copy()
    ok["year"] = ok["month"].str[:4].astype(int)
    key = ["iso3", "year"] if level == "iso3" else ["id", "iso3", "year"]
    ann = (ok.groupby(key)
           .agg(sol=("sol", "sum"), n_months=("month", "nunique"))
           .reset_index())
    ann = ann[ann["n_months"] >= min_months]
    ann["log_sol"] = np.log(ann["sol"].clip(lower=1))
    ann["region"] = ann["iso3"] if level == "iso3" else ann["id"]
    return ann


def _fit_predict(train: pd.DataFrame, test_row: pd.Series) -> float:
    """Pooled OLS d.log(GDP) ~ d.log(SOL) on train; predict test_row's dgdp."""
    tr = train.dropna(subset=["dsol", "dgdp"])
    if len(tr) < 6 or np.isnan(test_row["dsol"]):
        return np.nan
    X = np.column_stack([np.ones(len(tr)), tr["dsol"].values])
    y = tr["dgdp"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[0] + beta[1] * test_row["dsol"])


def backtest(cfg: Config, gdp_csv: Path, level: str = "iso3",
             iso_col: str = "iso3", year_col: str = "year", gdp_col: str = "gdp",
             min_months: int = 10) -> dict:
    """Rolling-origin backtest of GDP-growth nowcasts from lights growth.

    For each year Y (after a burn-in), fit only on data through Y-1 and predict Y,
    then compare to the released figure. Returns per-observation predictions plus
    out-of-sample correlation, RMSE, and directional hit-rate.
    """
    panel = pd.read_parquet(cfg.panel_path)
    ann = _annual_lights(panel, level, min_months)

    gdp = pd.read_csv(gdp_csv).rename(
        columns={iso_col: "iso3", year_col: "year", gdp_col: "gdp"})
    gdp["log_gdp"] = np.log(gdp["gdp"].clip(lower=1))

    # Country GDP joins on iso3; district-level GDP joins on the region id if the
    # file carries one, else falls back to the district's iso3 (all its districts
    # share the national growth rate).
    if level == "id" and "region" in gdp.columns:
        join = ["region", "year"]
    else:
        join = ["iso3", "year"]

    m = ann.merge(gdp[[c for c in ("iso3", "region", "year", "log_gdp") if c in gdp.columns]],
                  on=join, how="inner")
    m = m.sort_values(["region", "year"])
    m["dsol"] = m.groupby("region")["log_sol"].diff()
    m["dgdp"] = m.groupby("region")["log_gdp"].diff()
    m = m.dropna(subset=["dsol", "dgdp"])
    if len(m) < 12:
        raise SystemExit(f"Only {len(m)} region-year growth obs after merge - "
                         "need real GDP with enough overlap.")

    years = sorted(m["year"].unique())
    burn = years[: max(3, len(years) // 3)]
    test_years = [y for y in years if y > burn[-1]]

    preds = []
    for y in test_years:
        train = m[m["year"] < y]
        for _, row in m[m["year"] == y].iterrows():
            yhat = _fit_predict(train, row)
            if not np.isnan(yhat):
                preds.append({"region": row["region"], "iso3": row.get("iso3", row["region"]),
                              "year": int(y), "actual": _c(row["dgdp"]),
                              "predicted": _c(yhat)})

    pdf = pd.DataFrame(preds)
    if pdf.empty:
        raise SystemExit("No out-of-sample predictions produced - widen the sample.")

    a, p = pdf["actual"].values, pdf["predicted"].values
    corr = float(np.corrcoef(a, p)[0, 1]) if len(a) > 1 else float("nan")
    rmse = float(np.sqrt(np.mean((a - p) ** 2)))
    mae = float(np.mean(np.abs(a - p)))
    hit = float(np.mean(np.sign(a) == np.sign(p)))

    return {
        "level": level, "n_obs": len(pdf),
        "n_regions": int(pdf["region"].nunique()),
        "years": [int(min(test_years)), int(max(test_years))],
        "oos_corr": _c(corr), "rmse": _c(rmse), "mae": _c(mae),
        "hit_rate": _c(hit),
        "predictions": pdf.to_dict("records"),
    }


def _c(v):
    if v is None:
        return None
    f = float(v)
    return None if not np.isfinite(f) else round(f, 4)
