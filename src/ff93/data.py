"""Downloads and parsers for Ken French's data library and FRED. Files are cached in data/ (not in git)."""
from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

from .config import ROOT

DATA = ROOT / "data"


def _download(url: str, dest) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research replication)"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())


def _french_lines(cfg: dict, key: str) -> list[str]:
    name = cfg["data"]["french_files"][key]
    path = DATA / name
    if cfg["data"].get("refresh") or not path.exists():
        _download(cfg["data"]["french_url"] + name, path)
    zf = zipfile.ZipFile(path)
    return zf.read(zf.namelist()[0]).decode("latin1").splitlines()


def vintage(cfg: dict, key: str) -> str:
    """The file's first line, e.g. 'This file was created using the 202608 CRSP database.'"""
    return _french_lines(cfg, key)[0].strip()


def french(cfg: dict, key: str, table: str | None = None) -> pd.DataFrame:
    """One monthly table from a French CSV. table=None reads the first table (value-weighted monthly returns).

    Each file holds several tables, each a title line, a header line starting with a comma and rows keyed
    yyyymm. Reading stops at the first row whose key is not a six-digit month, which skips the annual tables.
    Missing values (-99.99, -999) become NaN.
    """
    lines = _french_lines(cfg, key)
    first = 0 if table is None else next(i for i, l in enumerate(lines) if l.strip().startswith(table))
    start = next(i for i in range(first, len(lines)) if lines[i].startswith(","))
    rows = []
    for line in lines[start + 1:]:
        k = line.split(",")[0].strip()
        if not (len(k) == 6 and k.isdigit()):
            break
        rows.append(line)
    df = pd.read_csv(io.StringIO(lines[start] + "\n" + "\n".join(rows)), index_col=0, skipinitialspace=True)
    df.index = pd.PeriodIndex(df.index.astype(str), freq="M")
    df.columns = [c.strip() for c in df.columns]
    df = df.astype(float)
    return df.mask(df.isin([-99.99, -999.0]))


def fred(cfg: dict, series_id: str) -> pd.Series:
    """Monthly FRED series in percent per year, indexed by month."""
    path = DATA / f"fred_{series_id}.csv"
    if cfg["data"].get("refresh") or not path.exists():
        _download(cfg["data"]["fred_url"] + series_id, path)
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = s.index.to_period("M")
    return s.groupby(level=0).last()


def load(cfg: dict) -> dict:
    """Every input the replication needs, as monthly DataFrames in percent."""
    out = {
        "ports25": french(cfg, "portfolios_25"),
        "n_firms25": french(cfg, "portfolios_25", "Number of Firms in Portfolios"),
        "avg_cap25": french(cfg, "portfolios_25", "Average Market Cap"),
        "beme25": french(cfg, "portfolios_25", "For portfolios formed in June of year t"),
        "ports6": french(cfg, "portfolios_6"),
        "ff": french(cfg, "factors"),
        "ep": french(cfg, "ep"),
        "dp": french(cfg, "dp"),
    }
    for k, sid in cfg["data"]["fred"].items():
        out[f"fred_{k}"] = fred(cfg, sid)
    out["vintage"] = {k: vintage(cfg, k) for k in cfg["data"]["french_files"]}
    return out
