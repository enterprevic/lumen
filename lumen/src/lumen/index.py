from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .config import Config

MAD_SCALE = 1.4826  # makes MAD comparable to a standard deviation under normality


def build(cfg: Config) -> pd.DataFrame:
    files = sorted(cfg.monthly_dir.glob("*.parquet"))
    if not files:
        raise SystemExit("No monthly files in data/out/monthly/. Run: lumen process <month>")

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["id", "month"], keep="last")
    meta = df.drop_duplicates("id")[[c for c in ("id", "iso3", "name") if c in df.columns]]

    # Complete (id x month) grid so 12-month lags align on calendar time.
    df["date"] = pd.PeriodIndex(df["month"], freq="M")
    ids = df["id"].unique()
    months = pd.period_range(df["date"].min(), df["date"].max(), freq="M")
    full = pd.MultiIndex.from_product([ids, months], names=["id", "date"])
    value_cols = ["sol", "rad_mean", "lit_frac", "valid_frac", "flare_frac", "cvg_mean"]
    d = df.set_index(["id", "date"])[value_cols].reindex(full).reset_index()

    d["usable"] = (d["valid_frac"] >= cfg.min_valid_frac) & d["sol"].notna()
    d["log_sol"] = np.where(d["usable"], np.log1p(d["sol"]), np.nan)
    d["cal"] = d["date"].dt.month

    # Robust seasonal baseline per (district, calendar month): median and MAD.
    g = d.groupby(["id", "cal"])["log_sol"]
    d["base_med"] = g.transform("median")
    d["absdev"] = (d["log_sol"] - d["base_med"]).abs()
    d["base_mad"] = d.groupby(["id", "cal"])["absdev"].transform("median")
    d["base_n"] = g.transform("count")

    # Floor the scale so near-deterministic districts don't produce absurd z values:
    # mad_floor is in log points, i.e. 0.02 ~= 2% typical monthly variation minimum.
    denom = np.maximum(MAD_SCALE * d["base_mad"], cfg.mad_floor)
    d["z"] = np.where(
        d["base_n"] >= cfg.baseline_min_obs,
        (d["log_sol"] - d["base_med"]) / denom,
        np.nan,
    )

    d = d.sort_values(["id", "date"]).reset_index(drop=True)
    d["z_3m"] = (
        d.groupby("id")["z"].rolling(3, min_periods=2).mean().droplevel(0)
    )
    d["yoy_log"] = d["log_sol"] - d.groupby("id")["log_sol"].shift(12)

    # Confidence tiers.
    tier_c = (
        (~d["usable"])
        | (d["lit_frac"] < cfg.min_lit_frac)
        | d["z"].isna()
    )
    tier_a = (
        d["usable"]
        & (d["cvg_mean"] >= cfg.tier_a_cvg)
        & (d["valid_frac"] >= cfg.tier_a_valid)
        & (d["flare_frac"] <= cfg.tier_a_flare)
        & (d["lit_frac"] >= cfg.min_lit_frac)
        & (d["base_n"] >= 6)
    )
    d["tier"] = np.select([tier_c, tier_a], ["C", "A"], default="B")

    # Anomaly flags: two consecutive months beyond the threshold, same sign.
    zf = cfg.z_flag
    z_prev = d.groupby("id")["z"].shift(1)
    scored = d["tier"] != "C"
    d["flag"] = np.select(
        [
            scored & (d["z"] <= -zf) & (z_prev <= -zf),
            scored & (d["z"] >= zf) & (z_prev >= zf),
        ],
        ["sustained_decline", "sustained_surge"],
        default="",
    )

    d["month"] = d["date"].astype(str)
    out = d.drop(columns=["date", "cal", "absdev"]).merge(meta, on="id", how="left")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cfg.panel_path, index=False)

    latest = out["month"].max()
    latest_df = out[(out["month"] == latest) & (out["tier"] != "C")].sort_values("z")
    latest_df.to_csv(cfg.out_dir / "latest.csv", index=False)

    con = duckdb.connect(str(cfg.out_dir / "lumen.duckdb"))
    con.register("panel", out)
    con.execute("CREATE OR REPLACE TABLE activity AS SELECT * FROM panel")
    con.close()

    n_flag = (out["flag"] != "").sum()
    print(f"[index] panel: {len(out):,} rows, {out['id'].nunique():,} districts, "
          f"{out['month'].nunique()} months, {n_flag:,} flagged district-months")
    print(f"[index] wrote {cfg.panel_path}, latest.csv, lumen.duckdb (latest month: {latest})")
    return out
