"""The explanatory returns of the paper, built the paper's way (Table 2 note and Table 9c note)."""
from __future__ import annotations

import numpy as np
import pandas as pd

SMALL = ["SMALL LoBM", "ME1 BM2", "SMALL HiBM"]
BIG = ["BIG LoBM", "ME2 BM2", "BIG HiBM"]


def market_from_25(ports: pd.DataFrame, n_firms: pd.DataFrame, avg_cap: pd.DataFrame) -> pd.Series:
    """RM: value-weighted return on the 25 portfolios, weighted by each portfolio's total market value
    (number of firms times average firm size, as of the start of the month)."""
    cap = (n_firms * avg_cap).reindex(ports.index)
    w = cap.div(cap.sum(axis=1), axis=0)
    return (ports * w).sum(axis=1, min_count=25)


def smb_hml_from_6(p6: pd.DataFrame) -> pd.DataFrame:
    """SMB = mean(S/L, S/M, S/H) - mean(B/L, B/M, B/H); HML = mean(S/H, B/H) - mean(S/L, B/L)."""
    smb = p6[SMALL].mean(axis=1) - p6[BIG].mean(axis=1)
    hml = p6[["SMALL HiBM", "BIG HiBM"]].mean(axis=1) - p6[["SMALL LoBM", "BIG LoBM"]].mean(axis=1)
    return pd.DataFrame({"SMB": smb, "HML": hml})


def par_bond_price(coupon_pct: np.ndarray, yield_pct: np.ndarray, years: float, freq: int) -> np.ndarray:
    """Price per 100 face of a bond with the given annual coupon and annual yield (both in percent),
    `years` to maturity, `freq` coupons a year. Works for a fractional number of coupon periods."""
    c = coupon_pct / 100 / freq
    y = yield_pct / 100 / freq
    n = years * freq
    annuity = np.where(np.abs(y) > 1e-12, (1 - (1 + y) ** (-n)) / np.where(np.abs(y) > 1e-12, y, 1), n)
    return 100 * (c * annuity + (1 + y) ** (-n))


def bond_return(yields: pd.Series, years: float, freq: int) -> pd.Series:
    """Monthly percent return on a par bond: bought at par at last month's yield, sold one month later
    (one month shorter) at this month's yield, plus one month of coupon."""
    y_prev, y_now = yields.shift(1), yields
    price = par_bond_price(y_prev.values, y_now.values, years - 1 / 12, freq)
    ret = price / 100 - 1 + y_prev.values / 100 / 12
    return pd.Series(100 * ret, index=yields.index).iloc[1:]


def gov_long_yield(early: pd.Series, late: pd.Series) -> pd.Series:
    """LTGOVTBD while it exists, GS20 from the month after it ends."""
    cut = early.index.max()
    return pd.concat([early, late[late.index > cut]]).sort_index()


def build(raw: dict, cfg: dict) -> pd.DataFrame:
    """All explanatory returns in percent per month: RF, RM, RM-RF, SMB, HML, LTG, CB, TERM, DEF, plus the
    published French series for comparison (Mkt-RF, SMB_pub, HML_pub)."""
    ff = raw["ff"]
    rm = market_from_25(raw["ports25"], raw["n_firms25"], raw["avg_cap25"])
    sh = smb_hml_from_6(raw["ports6"])
    b = cfg["bonds"]
    ltg = bond_return(gov_long_yield(raw["fred_gov_long_early"], raw["fred_gov_long_late"]),
                      b["maturity_years"], b["coupons_per_year"])
    cb = bond_return(raw["fred_corporate"], b["maturity_years"], b["coupons_per_year"])
    df = pd.DataFrame({"RF": ff["RF"], "RM": rm})
    df["RM-RF"] = df["RM"] - df["RF"]
    df = df.join(sh).join(pd.DataFrame({"LTG": ltg, "CB": cb}))
    df["TERM"] = df["LTG"] - df["RF"]
    df["DEF"] = df["CB"] - df["LTG"]
    df = df.join(ff[["Mkt-RF"]]).join(ff[["SMB", "HML"]].add_suffix("_pub"))
    return df
