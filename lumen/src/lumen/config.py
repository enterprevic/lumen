from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

# The six EOG monthly composite tiles (named by upper-left corner).
TILES = ["75N180W", "75N060W", "75N060E", "00N180W", "00N060W", "00N060E"]


def load_env(path: Path = Path(".env")) -> None:
    """Minimal .env loader (no python-dotenv dependency)."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


@dataclass
class Config:
    # --- paths ---
    data_dir: Path = Path("data")

    # --- source: EOG VIIRS monthly composites ---
    eog_config: str = "vcmslcfg"  # stray-light corrected; "vcmcfg" = stricter, gaps at high latitudes
    eog_base_url: str = "https://eogdata.mines.edu/nighttime_light/monthly/v10"

    # --- pixel masking ---
    noise_floor: float = 0.5      # nW/cm2/sr; radiance below this is set to 0 (background noise)
    lit_threshold: float = 0.5    # pixel counts as "lit" at/above this radiance
    min_cf_cvg: int = 1           # pixel valid if observed cloud-free at least this many times
    flare_buffer_km: float = 5.0  # exclusion radius around gas-flare sites

    # --- index construction ---
    min_valid_frac: float = 0.6   # single-month usable (strict, for month-level z) if >= this share valid
    min_valid_frac_soft: float = 0.3  # partial-coverage floor: still feeds the baseline + z_3m
    min_lit_frac: float = 0.005   # below this the district is too dark to read
    baseline_min_obs: int = 3     # min historical obs for a (district, calendar-month) baseline
    z_flag: float = 2.0           # |z| threshold for anomaly flags (2 consecutive months)
    mad_floor: float = 0.02       # min scale for z denominator, in log points (~2%/month)
    tier_a_cvg: float = 3.0       # mean cloud-free obs required for tier A
    tier_a_valid: float = 0.8
    tier_a_flare: float = 0.1

    # --- derived paths ---
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def out_dir(self) -> Path:
        return self.data_dir / "out"

    @property
    def monthly_dir(self) -> Path:
        return self.out_dir / "monthly"

    @property
    def boundaries_path(self) -> Path:
        return self.interim_dir / "boundaries.parquet"

    @property
    def flares_dir(self) -> Path:
        return self.raw_dir / "flares"

    @property
    def panel_path(self) -> Path:
        return self.out_dir / "activity_panel.parquet"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.interim_dir, self.monthly_dir, self.flares_dir):
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, path: str | Path = "config.yaml") -> "Config":
        load_env()
        cfg = cls()
        p = Path(path)
        if p.exists():
            raw = yaml.safe_load(p.read_text()) or {}
            valid = {f.name for f in fields(cls)}
            for k, v in raw.items():
                if k in valid:
                    setattr(cfg, k, Path(v) if k == "data_dir" else v)
        cfg.ensure_dirs()
        return cfg
