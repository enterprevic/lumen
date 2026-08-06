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

    # A large spread in district count across months usually means two different
    # datasets (e.g. leftover demo months) got mixed into data/out/monthly/.
    per_month = df.groupby("month")["id"].nunique()
    if len(per_month) > 1 and per_month.max() > 3 * per_month.min():
        print(f"[index] WARNING: district count varies {per_month.min()}..{per_month.max()} "
              "across months - data/out/monthly/ may mix datasets (demo + real?).")

    meta = df.drop_duplicates("id")[[c for c in ("id", "iso3", "name") if c in df.columns]]

    # Complete (id x month) grid so 12-month lags align on calendar time.
    df["date"] = pd.PeriodIndex(df["month"], freq="M")
    ids = df["id"].unique()
    months = pd.period_range(df["date"].min(), df["date"].max(), freq="M")
    full = pd.MultiIndex.from_product([ids, months], names=["id", "date"])
    value_cols = ["sol", "rad_mean", "lit_frac", "valid_frac", "flare_frac", "cvg_mean"]
    d = df.set_index(["id", "date"])[value_cols].reindex(full).reset_index()

    # Strict flag for single-month tier-A; soft flag lets partial-coverage months
    # (still mostly clear) feed the seasonal baseline and the 3-month smoother.
    d["usable"] = (d["valid_frac"] >= cfg.min_valid_frac) & d["sol"].notna()
    d["usable_soft"] = (d["valid_frac"] >= cfg.min_valid_frac_soft) & d["sol"].notna()
    d["log_sol"] = np.where(d["usable_soft"], np.log1p(d["sol"]), np.nan)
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
    #
    # A district-month is readable if it has a usable anomaly for that month OR a
    # valid 3-month smoothed anomaly (z_3m). Single-month VIIRS at ADM2 is noisy,
    # so dim/cloudy-but-lit districts that miss a clean single month are still
    # measurable once smoothed - excluding them was too strict. z_3m is exactly the
    # tool for this (the "never publish a single-month z alone" rule).
    lit_enough = d["lit_frac"] >= cfg.min_lit_frac
    has_month = d["usable_soft"] & d["z"].notna()   # readable this month (incl. partial coverage)
    has_smooth = d["z_3m"].notna()                  # or backed by the 3-month smoother

    tier_c = (~lit_enough) | (~(has_month | has_smooth))
    tier_a = (
        has_month
        & (d["cvg_mean"] >= cfg.tier_a_cvg)
        & (d["valid_frac"] >= cfg.tier_a_valid)
        & (d["flare_frac"] <= cfg.tier_a_flare)
        & lit_enough
        & (d["base_n"] >= 6)
    )
    d["tier"] = np.select([tier_c, tier_a], ["C", "A"], default="B")
    # Record which signal backs a reading, so consumers know a B came from smoothing.
    d["z_source"] = np.select(
        [d["tier"] == "C", has_month], ["none", "month"], default="smoothed")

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
