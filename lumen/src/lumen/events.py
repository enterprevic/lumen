"""Event-study engine: measure how district activity responded to policy shocks.

A curated catalog of dated West-African shocks, plus a difference-in-differences
estimator over the activity panel. For an event with treated and control regions,
we compare the change in z across the event window in treated regions against the
same change in controls -- the DiD coefficient is the treatment effect net of any
common seasonal or continental drift.

Everything runs on the panel that `lumen index` (or `lumen demo`) produces. On
synthetic data the responses are the ones baked into demo.py; on real VIIRS they
are whatever the satellite saw.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config


@dataclass(frozen=True)
class Event:
    key: str
    date: str                       # YYYY-MM, the month the shock takes effect
    title: str
    description: str
    treated_iso3: tuple = ()        # countries directly hit
    treated_regions: tuple = ()     # specific district ids/name substrings, if narrower
    tags: tuple = ()


# Dates are the month a shock takes economic effect, not necessarily the announcement.
CATALOG: list[Event] = [
    Event("naira_float_2023", "2023-06",
          "Naira float / FX liberalisation",
          "CBN collapses the multiple exchange-rate windows; the naira loses "
          "~40% against the dollar within weeks. Import-dependent activity contracts.",
          treated_iso3=("NGA",), tags=("nigeria", "fx", "monetary")),
    Event("fuel_subsidy_2023", "2023-06",
          "Fuel-subsidy removal",
          "Tinubu ends the petrol subsidy on inauguration day; pump prices roughly "
          "triple. Transport-heavy and informal-economy districts hit hardest.",
          treated_iso3=("NGA",), tags=("nigeria", "fiscal", "energy")),
    Event("niger_border_2023", "2023-07",
          "Niger coup / ECOWAS border & sanctions",
          "After the July 2023 coup, ECOWAS closes borders and cuts power exports to "
          "Niger. Border districts and Niger-wide activity fall.",
          treated_iso3=("NER",), tags=("ecowas", "trade", "border", "sanctions")),
    Event("afcfta_trading_2021", "2021-01",
          "AfCFTA trading begins",
          "African Continental Free Trade Area formally starts trading. Gradual, "
          "trade-corridor and port districts expected to benefit over quarters.",
          treated_iso3=("NGA", "GHA", "CIV", "SEN", "BEN", "TGO"),
          tags=("afcfta", "trade")),
    Event("nga_border_close_2019", "2019-08",
          "Nigeria land-border closure",
          "Nigeria shuts land borders to curb smuggling; cross-border trade with "
          "Benin and Niger slumps until reopening in late 2020.",
          treated_iso3=("NGA", "BEN", "NER"), tags=("nigeria", "trade", "border")),
]

_ECOWAS = ("NGA", "GHA", "CIV", "SEN", "BEN", "TGO", "NER", "BFA", "MLI",
           "GIN", "SLE", "LBR", "GNB", "GMB", "CPV")


def get_event(key: str) -> Event:
    for e in CATALOG:
        if e.key == key:
            return e
    raise SystemExit(f"Unknown event '{key}'. Known: {', '.join(e.key for e in CATALOG)}")


def _window_means(panel: pd.DataFrame, ids: list, center: pd.Period,
                  pre: int, post: int) -> pd.DataFrame:
    """Mean z per district over the [center-pre, center-1] and [center, center+post] windows."""
    p = panel[panel["id"].isin(ids)].copy()
    p["per"] = pd.PeriodIndex(p["month"], freq="M")
    pre_lo, post_hi = center - pre, center + post
    scored = p[p["tier"] != "C"]
    before = scored[(scored["per"] >= pre_lo) & (scored["per"] < center)]
    after = scored[(scored["per"] >= center) & (scored["per"] <= post_hi)]
    b = before.groupby("id")["z"].mean().rename("z_pre")
    a = after.groupby("id")["z"].mean().rename("z_post")
    out = pd.concat([b, a], axis=1).reset_index()
    out["delta"] = out["z_post"] - out["z_pre"]
    return out


def study(cfg: Config, event: Event, pre: int = 6, post: int = 6,
          control_iso3: tuple | None = None) -> dict:
    """Difference-in-differences of activity z around an event.

    Treated = event.treated_iso3 districts. Control = other ECOWAS countries by
    default (or an explicit list), which absorbs continent-wide seasonal drift.
    Returns the DiD estimate plus per-region deltas for charting.
    """
    panel = pd.read_parquet(cfg.panel_path)
    center = pd.Period(event.date, freq="M")

    is_treated = panel["iso3"].isin(event.treated_iso3)
    if event.treated_regions:
        sub = panel["name"].fillna("").str.contains("|".join(event.treated_regions), case=False)
        is_treated &= sub

    controls = control_iso3 or tuple(c for c in _ECOWAS if c not in event.treated_iso3)
    is_control = panel["iso3"].isin(controls)

    treated_ids = panel.loc[is_treated, "id"].unique().tolist()
    control_ids = panel.loc[is_control, "id"].unique().tolist()
    if not treated_ids:
        raise SystemExit(f"No treated districts for {event.key} "
                         f"(iso3={event.treated_iso3}). Is that region in the panel?")

    t = _window_means(panel, treated_ids, center, pre, post)
    c = _window_means(panel, control_ids, center, pre, post)

    did = t["delta"].mean() - (c["delta"].mean() if len(c) else 0.0)
    # Two-sample SE of the difference in mean deltas.
    def _var(x):
        x = x.dropna()
        return x.var(ddof=1) / max(len(x), 1) if len(x) > 1 else 0.0
    se = float(np.sqrt(_var(t["delta"]) + (_var(c["delta"]) if len(c) else 0.0)))
    tstat = did / se if se > 0 else float("nan")

    meta = panel.drop_duplicates("id").set_index("id")
    regions = (
        t.dropna(subset=["delta"]).sort_values("delta")
        .assign(name=lambda d: d["id"].map(meta["name"]),
                iso3=lambda d: d["id"].map(meta["iso3"]))
        [["id", "iso3", "name", "z_pre", "z_post", "delta"]]
    )

    return {
        "event": event.key, "title": event.title, "date": event.date,
        "pre": pre, "post": post,
        "treated_iso3": list(event.treated_iso3),
        "control_iso3": list(controls),
        "n_treated": len(t), "n_control": len(c),
        "treated_delta": _clean(t["delta"].mean()),
        "control_delta": _clean(c["delta"].mean()) if len(c) else None,
        "did": _clean(did), "se": _clean(se), "t_stat": _clean(tstat),
        "regions": [
            {k: _clean(v) for k, v in row.items()}
            for row in regions.to_dict("records")
        ],
    }


def timeline(cfg: Config, event: Event, span: int = 12) -> dict:
    """Mean z per month across treated vs control regions, for a ±span-month plot."""
    panel = pd.read_parquet(cfg.panel_path)
    panel = panel[panel["tier"] != "C"].copy()
    panel["per"] = pd.PeriodIndex(panel["month"], freq="M")
    center = pd.Period(event.date, freq="M")
    lo, hi = center - span, center + span

    controls = tuple(c for c in _ECOWAS if c not in event.treated_iso3)
    grp = np.where(panel["iso3"].isin(event.treated_iso3), "treated",
                   np.where(panel["iso3"].isin(controls), "control", None))
    panel["grp"] = grp
    win = panel[(panel["per"] >= lo) & (panel["per"] <= hi) & panel["grp"].notna()]

    series = {}
    for g in ("treated", "control"):
        s = win[win["grp"] == g].groupby("month")["z"].mean()
        series[g] = [{"month": m, "z": _clean(z), "rel": (pd.Period(m, freq="M") - center).n}
                     for m, z in s.items()]
    return {"event": event.key, "title": event.title, "date": event.date,
            "center": event.date, "series": series}


def _clean(v):
    if v is None or isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return None if not np.isfinite(f) else round(f, 4)
