from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from . import blackmarble as bm
from . import boundaries as bnd
from . import demo as demo_mod
from . import download as dl
from . import events as events_mod
from . import index as idx
from . import nowcast as nowcast_mod
from . import serve as serve_mod
from . import states as states_mod
from . import trends as trends_mod
from . import validate as val
from . import zonal
from .config import Config

app = typer.Typer(help="LUMEN - monthly district-level nighttime-lights activity index.",
                  no_args_is_help=True, pretty_exceptions_show_locals=False)


def _cfg() -> Config:
    return Config.load()


def _months(start: str, end: str | None) -> list[str]:
    if end is None:
        return [start]
    return [str(p) for p in pd.period_range(start, end, freq="M")]


@app.command()
def boundaries(path: Path, layer: str = typer.Option(None),
               id_col: str = typer.Option(None), name_col: str = typer.Option(None),
               iso_col: str = typer.Option(None),
               iso3: str = typer.Option(None, help="Keep only these ISO3 countries, e.g. NGA or NGA,GHA")):
    """Prepare admin boundaries (geoBoundaries CGAZ ADM2 gpkg recommended)."""
    bnd.prepare(_cfg(), path, layer=layer, id_col=id_col, name_col=name_col,
                iso_col=iso_col, iso3=iso3)


@app.command()
def fetch(month: str, end: str = typer.Option(None, help="Fetch a range: MONTH..END")):
    """Download EOG monthly composite tiles. Month format: YYYY-MM."""
    cfg = _cfg()
    for ym in _months(month, end):
        dl.fetch_month(cfg, ym)


@app.command()
def process(month: str, end: str = typer.Option(None)):
    """Masked zonal statistics for downloaded months."""
    cfg = _cfg()
    for ym in _months(month, end):
        zonal.process_month(cfg, ym)


@app.command()
def backfill(start: str, end: str,
             keep_raw: bool = typer.Option(False, help="Keep raw tiles after processing")):
    """fetch + process a month range, deleting raw tiles as it goes (disk-bounded)."""
    cfg = _cfg()
    failed = []
    for ym in _months(start, end):
        try:
            if dl.fetch_month(cfg, ym):
                zonal.process_month(cfg, ym)
                if not keep_raw:
                    dl.delete_raw(cfg, ym)
            else:
                failed.append(ym)
        except Exception as e:  # keep going; report at the end
            print(f"[backfill] {ym} FAILED: {e}")
            failed.append(ym)
    if failed:
        print(f"[backfill] incomplete months: {', '.join(failed)}")


@app.command()
def update(keep_raw: bool = typer.Option(False)):
    """Fetch + process any months newer than the last processed one, then rebuild the index."""
    cfg = _cfg()
    done = sorted(p.stem for p in cfg.monthly_dir.glob("*.parquet"))
    if not done:
        raise SystemExit("Nothing processed yet - run backfill first.")
    start = (pd.Period(done[-1], freq="M") + 1)
    now = pd.Timestamp.utcnow().to_period("M") - 1  # last complete month
    if start > now:
        print("[update] up to date")
        return
    processed_any = False
    for p in pd.period_range(start, now, freq="M"):
        ym = str(p)
        if not dl.fetch_month(cfg, ym):
            break  # not published yet; stop, try again next run
        zonal.process_month(cfg, ym)
        if not keep_raw:
            dl.delete_raw(cfg, ym)
        processed_any = True
    if processed_any:
        idx.build(cfg)


@app.command(name="seed-flares")
def seed_flares():
    """Copy the bundled Nigeria/West-Africa flare-hub CSV into data/raw/flares/."""
    import shutil
    from pathlib import Path as _P
    src = _P(__file__).parent / "data" / "nigeria_west_africa_flares.csv"
    cfg = _cfg()
    cfg.flares_dir.mkdir(parents=True, exist_ok=True)
    dst = cfg.flares_dir / src.name
    shutil.copyfile(src, dst)
    print(f"[seed-flares] wrote {dst}. Replace with the full EOG catalog for production.")


@app.command(name="bm-fetch")
def bm_fetch(month: str, end: str = typer.Option(None, help="Fetch a range: MONTH..END")):
    """Download NASA Black Marble VNP46A3 for a month (EOG-free source). YYYY-MM."""
    cfg = _cfg()
    for ym in _months(month, end):
        bm.fetch_month(cfg, ym)


@app.command(name="bm-process")
def bm_process(month: str, end: str = typer.Option(None)):
    """Masked zonal statistics for downloaded Black Marble months."""
    cfg = _cfg()
    for ym in _months(month, end):
        bm.process_month(cfg, ym)


@app.command(name="bm-backfill")
def bm_backfill(start: str, end: str,
                keep_raw: bool = typer.Option(False, help="Keep raw rasters after processing")):
    """fetch + process a Black Marble month range, deleting rasters as it goes."""
    cfg = _cfg()
    failed = []
    for ym in _months(start, end):
        try:
            if bm.fetch_month(cfg, ym):
                bm.process_month(cfg, ym)
                if not keep_raw:
                    bm.delete_raw(cfg, ym)
            else:
                failed.append(ym)
        except Exception as e:
            print(f"[bm-backfill] {ym} FAILED: {e}")
            failed.append(ym)
    if failed:
        print(f"[bm-backfill] incomplete months: {', '.join(failed)}")


@app.command()
def index():
    """Build the activity index panel from all processed months."""
    idx.build(_cfg())


@app.command()
def movers(month: str = typer.Option(None), n: int = typer.Option(15)):
    """Largest anomalies (z) in a month, tiers A/B only."""
    cfg = _cfg()
    panel = pd.read_parquet(cfg.panel_path)
    m = month or panel["month"].max()
    sub = panel[(panel["month"] == m) & (panel["tier"] != "C")].dropna(subset=["z"])
    cols = ["iso3", "name", "z", "z_3m", "yoy_log", "tier", "flag"]
    pd.set_option("display.width", 160)
    print(f"\n== {m}: biggest declines ==")
    print(sub.nsmallest(n, "z")[cols].to_string(index=False))
    print(f"\n== {m}: biggest surges ==")
    print(sub.nlargest(n, "z")[cols].to_string(index=False))


@app.command()
def validate(gdp_csv: Path, iso_col: str = "iso3", year_col: str = "year",
             gdp_col: str = "gdp"):
    """Elasticity of lights growth vs GDP growth (country-year pooled OLS)."""
    val.elasticity(_cfg(), gdp_csv, iso_col=iso_col, year_col=year_col, gdp_col=gdp_col)


@app.command()
def states(adm1_path: Path,
           iso3: str = typer.Option(None, help="Restrict ADM1 to this country, e.g. NGA")):
    """Tag each district with its parent state (ADM1) for the map drill-down."""
    states_mod.assign(_cfg(), adm1_path, iso3=iso3)


@app.command()
def coverage(min_scored: float = typer.Option(0.5, help="Readable if scored this share of months")):
    """Which districts nightlights can actually measure (the addressable universe)."""
    trends_mod.coverage(_cfg(), min_scored=min_scored)


@app.command()
def trends(start_year: int = typer.Option(None), end_year: int = typer.Option(None),
           min_scored: float = typer.Option(0.7), min_sol: float = typer.Option(300.0),
           top: int = typer.Option(15)):
    """Multi-year structural change (growth/decline) for high-confidence lit districts."""
    trends_mod.structural_change(_cfg(), start_year=start_year, end_year=end_year,
                                 min_scored=min_scored, min_sol=min_sol, top=top)


@app.command()
def trajectory(name: str):
    """Full monthly SOL/z trajectory for one district (verify a trend is real)."""
    trends_mod.trajectory(_cfg(), name)


@app.command()
def demo(seed: int = typer.Option(7),
         force: bool = typer.Option(False, help="Overwrite even if real monthly data exists")):
    """Generate a West-Africa synthetic panel + boundaries + demo GDP (no EOG needed)."""
    demo_mod.generate(_cfg(), seed=seed, force=force)


@app.command()
def serve(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8000)):
    """Serve the local dashboard (map + event study + nowcast)."""
    serve_mod.serve(_cfg(), host=host, port=port)


@app.command()
def events(event: str = typer.Argument(None, help="Event key; omit to list the catalog"),
           pre: int = typer.Option(6), post: int = typer.Option(6)):
    """Difference-in-differences of activity around a policy shock."""
    if not event:
        for e in events_mod.CATALOG:
            print(f"  {e.key:22} {e.date}  {e.title}")
        return
    ev = events_mod.get_event(event)
    r = events_mod.study(_cfg(), ev, pre=pre, post=post)
    print(f"\n== {r['title']} ({r['date']}) ==")
    print(f"treated {r['treated_iso3']} (n={r['n_treated']})  vs  "
          f"control ECOWAS (n={r['n_control']})")
    print(f"treated Δz  = {r['treated_delta']}")
    print(f"control Δz  = {r['control_delta']}")
    print(f"DiD effect  = {r['did']}  (se {r['se']}, t {r['t_stat']})")
    print("\nmost-affected treated regions:")
    for row in r["regions"][:10]:
        print(f"  {row['iso3']:4} {str(row['name'])[:22]:22}  Δz {row['delta']}")


@app.command()
def nowcast(gdp_csv: Path, level: str = typer.Option("iso3", help="iso3 | id"),
            iso_col: str = "iso3", year_col: str = "year", gdp_col: str = "gdp"):
    """Rolling-origin backtest: nowcast GDP growth from lights, out-of-sample."""
    r = nowcast_mod.backtest(_cfg(), gdp_csv, level=level,
                             iso_col=iso_col, year_col=year_col, gdp_col=gdp_col)
    print(f"\n== GDP nowcast backtest ({r['level']}) ==")
    print(f"{r['n_obs']} out-of-sample region-years, {r['n_regions']} regions, "
          f"{r['years'][0]}-{r['years'][1]}")
    print(f"OOS correlation = {r['oos_corr']}")
    print(f"RMSE = {r['rmse']}   MAE = {r['mae']}   directional hit-rate = {r['hit_rate']}")


if __name__ == "__main__":
    app()
