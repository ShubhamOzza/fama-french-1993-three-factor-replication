import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from ff93 import factors, regress
from ff93.config import ROOT, load_config, load_targets

PY = sys.executable


# ---------- formulas (synthetic data is fine here: these are unit tests of the maths)
def test_ols_matches_statsmodels():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 3))
    y = 0.2 + X @ np.array([1.0, 0.5, -0.3]) + rng.standard_normal(300)
    mine = regress.ols(y, X)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    assert np.allclose(mine.coef[:, 0], ref.params)
    assert np.allclose(mine.t[:, 0], ref.tvalues)
    assert mine.r2_adj[0] == pytest.approx(ref.rsquared_adj)


def test_paper_f_equals_grs_up_to_the_covariance_divisor():
    # Table 9c's statistic and GRS differ only in using T or T-1 in the factor covariance
    rng = np.random.default_rng(1)
    X = rng.standard_normal((342, 3)) + 0.3
    Y = X @ rng.standard_normal((3, 25)) + rng.standard_normal((342, 25)) + 0.05
    fp = regress.f_paper(regress.ols(Y, X))
    fg, _ = regress.grs(Y, X)
    assert fp == pytest.approx(fg, rel=0.01)


def test_bootstrap_is_not_extreme_under_the_null():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((342, 1))
    Y = X @ rng.standard_normal((1, 10)) + rng.standard_normal((342, 10))   # true intercepts are zero
    _, prob = regress.bootstrap_f(Y, X, 300, rng)
    assert 0.02 < prob < 0.98


def test_smb_hml_formulas():
    p6 = pd.DataFrame([[1, 2, 3, 4, 5, 6]], columns=factors.SMALL[:2] + ["SMALL HiBM"] + factors.BIG[:2] + ["BIG HiBM"],
                      dtype=float)
    out = factors.smb_hml_from_6(p6).iloc[0]
    assert out.SMB == pytest.approx((1 + 2 + 3) / 3 - (4 + 5 + 6) / 3)
    assert out.HML == pytest.approx((3 + 6) / 2 - (1 + 4) / 2)


def test_market_weights_by_total_value():
    idx = pd.period_range("2000-01", periods=1, freq="M")
    ports = pd.DataFrame([np.arange(25, dtype=float)], index=idx)
    n = pd.DataFrame([np.ones(25)], index=idx)
    cap = pd.DataFrame([np.r_[np.zeros(24), 1.0]], index=idx)
    assert factors.market_from_25(ports, n, cap).iloc[0] == pytest.approx(24.0)


def test_bond_return_at_a_constant_yield_is_the_coupon():
    y = pd.Series(6.0, index=pd.period_range("2000-01", periods=13, freq="M"))
    r = factors.bond_return(y, 20, 2)
    # a par bond stays near par when the yield does not move, so it earns about one month of coupon
    assert np.allclose(r.values, 0.5, atol=0.01)


def test_bond_return_falls_when_yields_rise():
    y = pd.Series([6.0, 7.0], index=pd.period_range("2000-01", periods=2, freq="M"))
    assert factors.bond_return(y, 20, 2).iloc[0] < -9


def test_targets_are_complete_grids():
    tg = load_targets()
    for tab, keys in {"table1": ["avg_size", "avg_beme", "pct_market_value", "n_firms"], "table3": ["m", "d", "R2"],
                      "table4": ["b", "R2"], "table5": ["s", "h", "R2"], "table6": ["b", "s", "h", "R2"],
                      "table7a": ["m", "d", "R2"]}.items():
        for k in keys:
            assert np.asarray(tg[tab][k]).shape == (5, 5), (tab, k)
    for m in ("term_def", "capm", "smb_hml", "three_factor", "five_factor"):
        assert np.asarray(tg["table9"][m]["a"]).shape == (5, 5)


# ---------- results and documents
RESULTS = ROOT / "reports" / "results.json"
need_results = pytest.mark.skipif(not RESULTS.exists(), reason="run python -m ff93.run_all first")


@need_results
def test_sample_is_the_papers_342_months():
    r, tg = json.loads(RESULTS.read_text(encoding="utf-8")), load_targets()
    assert r["paper_period"]["months"] == tg["sample"]["months"]


@need_results
def test_registered_checks_recorded():
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    cfg = load_config()
    assert r["checks"]["n"] == len(r["checks"]["pass"])
    assert set(r["paper_period"]["claims"]["verdict"]) == set(cfg["claims"])
    assert r["paper_period"]["factor_rebuild"]["smb_corr"] > 0.99


@need_results
def test_readme_and_docs_are_rendered_from_results():
    out = subprocess.run([PY, str(ROOT / "tools" / "render.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout


@need_results
def test_notebook_text_in_sync_with_results():
    out = subprocess.run([PY, str(ROOT / "tools" / "make_notebook.py"), "--check"], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
