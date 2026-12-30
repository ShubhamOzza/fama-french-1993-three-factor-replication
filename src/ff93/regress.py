"""Time-series regressions and the joint tests on their intercepts (Sections 3-6 and Table 9c)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_dist


@dataclass
class OLS:
    coef: np.ndarray      # (1 + K) x N: intercept first, then one row per factor
    t: np.ndarray         # same shape
    r2_adj: np.ndarray    # N
    s_e: np.ndarray       # N, residual standard error adjusted for degrees of freedom
    resid: np.ndarray     # T x N
    xtx_inv: np.ndarray   # (1 + K) x (1 + K)


def ols(Y: np.ndarray, X: np.ndarray) -> OLS:
    """OLS of every column of Y (T x N) on a constant and X (T x K), with the classical standard errors the
    paper reports. R^2 and s(e) are adjusted for degrees of freedom (Table 3 note)."""
    Y = np.asarray(Y, float)
    Y = Y[:, None] if Y.ndim == 1 else Y
    X1 = np.column_stack([np.ones(len(Y)), np.asarray(X, float).reshape(len(Y), -1)])
    T, k = X1.shape
    xtx_inv = np.linalg.inv(X1.T @ X1)
    coef = xtx_inv @ X1.T @ Y
    resid = Y - X1 @ coef
    s2 = (resid ** 2).sum(axis=0) / (T - k)
    se = np.sqrt(np.outer(np.diag(xtx_inv), s2))
    tss = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    r2_adj = 1 - s2 / (tss / (T - 1))
    return OLS(coef, coef / se, r2_adj, np.sqrt(s2), resid, xtx_inv)


def f_paper(fit: OLS) -> float:
    """Table 9c: F = (A' S^-1 A)(N - K - L + 1) / (L (N - K) w11), with N months, K = 1 + factors,
    L regressions, S the unbiased residual covariance and w11 the intercept element of (X'X)^-1."""
    T, L = fit.resid.shape
    K = fit.coef.shape[0]
    a = fit.coef[0]
    S = fit.resid.T @ fit.resid / (T - K)
    return float(a @ np.linalg.solve(S, a) * (T - K - L + 1) / (L * (T - K) * fit.xtx_inv[0, 0]))


def f_paper_pvalue(stat: float, T: int, K: int, L: int) -> float:
    """Upper-tail probability of the Table 9c statistic under F(L, N - K - L + 1)."""
    return float(f_dist.sf(stat, L, T - K - L + 1))


def grs(Y: np.ndarray, X: np.ndarray) -> tuple[float, float]:
    """Gibbons, Ross and Shanken (1989) test that all intercepts are zero. Returns (F, p)."""
    fit = ols(Y, X)
    X = np.asarray(X, float).reshape(len(Y), -1)
    T, N = fit.resid.shape
    L = X.shape[1]
    a = fit.coef[0]
    S = fit.resid.T @ fit.resid / (T - L - 1)
    mu = X.mean(axis=0)
    omega = np.atleast_2d(np.cov(X, rowvar=False, ddof=1))
    stat = (T / N) * ((T - N - L) / (T - L - 1)) * (a @ np.linalg.solve(S, a)) / (1 + mu @ np.linalg.solve(omega, mu))
    return float(stat), float(f_dist.sf(stat, N, T - N - L))


def bootstrap_f(Y: np.ndarray, X: np.ndarray, reps: int, rng: np.random.Generator) -> tuple[float, float]:
    """The paper's bootstrap of Table 9c: returns are rebuilt from the fitted slopes with the intercepts set
    to zero plus the fitted residuals; each draw resamples months with replacement (factors and residuals of
    the same month stay together) and recomputes F. Returns (empirical F, share of draws below it)."""
    Y = np.asarray(Y, float)
    X = np.asarray(X, float).reshape(len(Y), -1)
    fit = ols(Y, X)
    stat = f_paper(fit)
    model = X @ fit.coef[1:] + fit.resid          # returns under a = 0
    T = len(Y)
    below = 0
    for _ in range(reps):
        idx = rng.integers(0, T, T)
        below += f_paper(ols(model[idx], X[idx])) < stat
    return stat, below / reps


def january(y: np.ndarray, is_jan: np.ndarray) -> dict:
    """Table 10: y = a + b JAN + e. Returns a, b, t(a), t(b) and adjusted R^2 for each column of y."""
    fit = ols(y, is_jan.astype(float))
    return {"a": fit.coef[0], "b": fit.coef[1], "t_a": fit.t[0], "t_b": fit.t[1], "r2": fit.r2_adj}


def describe(x: np.ndarray) -> dict:
    """Table 2 summary: mean, standard deviation, t(mean) and autocorrelations at lags 1, 2 and 12."""
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1)

    def ac(k):
        return float(np.corrcoef(x[:-k], x[k:])[0, 1])
    return {"mean": float(m), "std": float(s), "t": float(m / (s / np.sqrt(len(x)))),
            "ac1": ac(1), "ac2": ac(2), "ac12": ac(12)}
