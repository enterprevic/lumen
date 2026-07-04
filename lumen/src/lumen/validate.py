from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def elasticity(cfg: Config, gdp_csv: Path, iso_col: str = "iso3",
               year_col: str = "year", gdp_col: str = "gdp",
               min_months: int = 10) -> None:
    """Pooled OLS of annual GDP growth on lights growth: d.log(GDP) ~ d.log(SOL).

    gdp_csv needs columns iso3, year, gdp (constant-price GDP; World Bank WDI
    NY.GDP.MKTP.KD works). Benchmark: Henderson-Storeygard-Weil report an
    elasticity around 0.28-0.30 at the national level with annual DMSP data;
    monthly VIIRS at ADM2 is noisier, so expect a lower pooled coefficient.
    """
    panel = pd.read_parquet(cfg.panel_path)
    ok = panel[panel["tier"] != "C"].copy()
    ok["year"] = ok["month"].str[:4].astype(int)

    ann = (
        ok.groupby(["iso3", "year"])
        .agg(sol=("sol", "sum"), n_months=("month", "nunique"))
        .reset_index()
    )
    ann = ann[ann["n_months"] >= min_months]
    ann["log_sol"] = np.log(ann["sol"])

    gdp = pd.read_csv(gdp_csv).rename(
        columns={iso_col: "iso3", year_col: "year", gdp_col: "gdp"})
    gdp["log_gdp"] = np.log(gdp["gdp"])

    m = ann.merge(gdp[["iso3", "year", "log_gdp"]], on=["iso3", "year"]).sort_values(
        ["iso3", "year"])
    m["dsol"] = m.groupby("iso3")["log_sol"].diff()
    m["dgdp"] = m.groupby("iso3")["log_gdp"].diff()
    m = m.dropna(subset=["dsol", "dgdp"])
    if len(m) < 10:
        raise SystemExit(f"Only {len(m)} country-year growth obs after merge - check inputs.")

    X = np.column_stack([np.ones(len(m)), m["dsol"].values])
    y = m["dgdp"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(m) - 2
    sigma2 = resid @ resid / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))

    print(f"n = {len(m)} country-year obs, {m['iso3'].nunique()} countries")
    print(f"elasticity (d.log GDP / d.log SOL) = {beta[1]:.3f}  "
          f"(se {se[1]:.3f}, t {beta[1]/se[1]:.2f})")
    print(f"intercept = {beta[0]:.4f}, R2 = {r2:.3f}")
