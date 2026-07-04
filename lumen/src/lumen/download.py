from __future__ import annotations

import gzip
import os
import re
import shutil
import tarfile
from pathlib import Path
from urllib.parse import urljoin

import requests
from tqdm import tqdm

from .config import TILES, Config, load_env

AUTH_URL = "https://eogauth.mines.edu/auth/realms/master/protocol/openid-connect/token"
# This client secret is published by EOG in their own download documentation
# (https://eogdata.mines.edu/products/vnl/ -> "automated download"). Override via
# EOG_CLIENT_SECRET env var if EOG rotates it.
DEFAULT_CLIENT_SECRET = "2677ad81-521b-4869-8480-6d05b9e57d48"


def _token() -> str:
    load_env()
    user = os.environ.get("EOG_USERNAME")
    pw = os.environ.get("EOG_PASSWORD")
    if not user or not pw:
        raise SystemExit(
            "Set EOG_USERNAME / EOG_PASSWORD (free account at "
            "https://eogdata.mines.edu/products/register/). Put them in .env."
        )
    r = requests.post(
        AUTH_URL,
        data={
            "client_id": "eogdata_oidc",
            "client_secret": os.environ.get("EOG_CLIENT_SECRET", DEFAULT_CLIENT_SECRET),
            "username": user,
            "password": pw,
            "grant_type": "password",
        },
        timeout=60,
    )
    if r.status_code != 200:
        raise SystemExit(
            f"EOG auth failed ({r.status_code}). Check credentials, or check "
            "https://eogdata.mines.edu for updated auth instructions and set EOG_CLIENT_SECRET."
        )
    return r.json()["access_token"]


def _month_url(cfg: Config, ym: str) -> str:
    """ym is compact form e.g. '202605'."""
    return f"{cfg.eog_base_url}/{ym[:4]}/{ym}/{cfg.eog_config}/"


def _list_files(session: requests.Session, url: str, headers: dict) -> list[str]:
    r = session.get(url, headers=headers, timeout=120)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    links = re.findall(r'href="([^"]+)"', r.text)
    return sorted({l for l in links if l.endswith(".tgz") or l.endswith(".tif.gz")})


def _download(session: requests.Session, url: str, dest: Path, headers: dict) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, headers=headers, stream=True, timeout=600) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name, leave=False
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def tile_paths(cfg: Config, ym_dash: str, tile: str) -> dict[str, Path] | None:
    """Canonical extracted raster paths for a tile-month, or None if missing."""
    ym = ym_dash.replace("-", "")
    d = cfg.raw_dir / "viirs" / ym
    rad = d / f"{tile}_avg_rade9h.tif"
    cvg = d / f"{tile}_cf_cvg.tif"
    if rad.exists() and cvg.exists():
        return {"rad": rad, "cvg": cvg}
    return None


def _extract_from_tgz(tgz: Path, out_dir: Path, tile: str) -> None:
    with tarfile.open(tgz, "r:gz") as tf:
        for member in tf.getmembers():
            name = member.name
            if name.endswith("avg_rade9h.tif"):
                target = out_dir / f"{tile}_avg_rade9h.tif"
            elif name.endswith("cf_cvg.tif"):
                target = out_dir / f"{tile}_cf_cvg.tif"
            else:
                continue
            with tf.extractfile(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _gunzip(src: Path, dest: Path) -> None:
    with gzip.open(src, "rb") as f_in, open(dest, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    src.unlink()


def fetch_month(cfg: Config, ym_dash: str) -> bool:
    """Download + extract all 6 tiles for one month. Returns False if not yet published."""
    ym = ym_dash.replace("-", "")
    out_dir = cfg.raw_dir / "viirs" / ym
    out_dir.mkdir(parents=True, exist_ok=True)

    if all(tile_paths(cfg, ym_dash, t) for t in TILES):
        print(f"[fetch] {ym_dash}: already present, skipping")
        return True

    headers = {"Authorization": f"Bearer {_token()}"}
    session = requests.Session()
    url = _month_url(cfg, ym)
    files = _list_files(session, url, headers)
    if not files:
        print(f"[fetch] {ym_dash}: no files at {url} (not published yet, or path changed)")
        return False

    for tile in TILES:
        if tile_paths(cfg, ym_dash, tile):
            continue
        cand = [f for f in files if tile in f]
        if not cand:
            print(f"[fetch] {ym_dash}: WARNING no file for tile {tile}")
            continue
        individual = [f for f in cand if f.endswith(".tif.gz")]
        if individual:
            for pat, canon in (("avg_rade9h", "avg_rade9h"), ("cf_cvg", "cf_cvg")):
                matches = sorted(f for f in individual if pat in f)
                if not matches:
                    continue
                fname = matches[-1]  # latest creation stamp
                gz = out_dir / Path(fname).name
                _download(session, urljoin(url, fname), gz, headers)
                _gunzip(gz, out_dir / f"{tile}_{canon}.tif")
        else:
            fname = sorted(cand)[-1]
            tgz = out_dir / Path(fname).name
            if not tgz.exists():
                _download(session, urljoin(url, fname), tgz, headers)
            _extract_from_tgz(tgz, out_dir, tile)
            tgz.unlink()
        print(f"[fetch] {ym_dash}: tile {tile} done")
    return True


def delete_raw(cfg: Config, ym_dash: str) -> None:
    d = cfg.raw_dir / "viirs" / ym_dash.replace("-", "")
    if d.exists():
        shutil.rmtree(d)
