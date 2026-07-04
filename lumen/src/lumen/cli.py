from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from . import boundaries as bnd
from . import demo as demo_mod
from . import download as dl
from . import index as idx
from . import serve as serve_mod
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
               iso_col: str = typer.Option(None)):
    """Prepare admin boundaries (geoBoundaries CGAZ ADM2 gpkg recommended)."""
    bnd.prepare(_cfg(), path, layer=layer, id_col=id_col, name_col=name_col, iso_col=iso_col)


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
def demo(years: int = typer.Option(3, help="Years of synthetic history to generate"),
         seed: int = typer.Option(7)):
    """Generate synthetic panel + boundaries so `lumen serve` is viewable without EOG."""
    demo_mod.generate(_cfg(), years=years, seed=seed)


@app.command()
def serve(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8000)):
    """Serve the local map dashboard for the activity index."""
    serve_mod.serve(_cfg(), host=host, port=port)


if __name__ == "__main__":
    app()
