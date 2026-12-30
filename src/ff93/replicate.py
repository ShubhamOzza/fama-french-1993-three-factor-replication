"""Each table of the paper, computed for one period and set next to the paper's numbers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import regress

SIZE = ["Small", "2", "3", "4", "Big"]
BM = ["Low", "2", "3", "4", "High"]
SLOPE_NAMES = {"term_def": ["m", "d"], "capm": ["b"], "smb_hml": ["s", "h"],
               "three_factor": ["b", "s", "h"], "five_factor": ["b", "s", "h", "m", "d"]}
PAPER_TABLE = {"term_def": "table3", "capm": "table4", "smb_hml": "table5", "three_factor": "table6",
               "five_factor": "table7a"}
MODEL_LABEL = {"term_def": "TERM and DEF", "capm": "Market only (CAPM)", "smb_hml": "SMB and HML",
               "three_factor": "Three-factor", "five_factor": "Five-factor"}


def grid(v) -> list[list[float]]:
    return np.asarray(v, float).reshape(5, 5).round(6).tolist()


def compare(mine, paper) -> dict:
    """Gap statistics between a computed grid and the paper's."""
    m, p = np.asarray(mine, float).ravel(), np.asarray(paper, float).ravel()
    return {"mean_abs_gap": float(np.mean(np.abs(m - p))), "max_abs_gap": float(np.max(np.abs(m - p))),
            "mean_signed_gap": float(np.mean(m - p)), "corr": float(np.corrcoef(m, p)[0, 1])}


def window(df: pd.DataFrame | pd.Series, start: str, end: str):
    return df.loc[start:end]


def factor_rebuild(fac: pd.DataFrame) -> dict:
    return {"smb_corr": float(fac[["SMB", "SMB_pub"]].corr().iloc[0, 1]),
            "hml_corr": float(fac[["HML", "HML_pub"]].corr().iloc[0, 1]),
            "smb_max_abs_diff": float((fac.SMB - fac.SMB_pub).abs().max()),
            "hml_max_abs_diff": float((fac.HML - fac.HML_pub).abs().max()),
            "rm_rf_mean": float(fac["RM-RF"].mean()), "mkt_rf_mean": float(fac["Mkt-RF"].mean()),
            "rm_mkt_corr": float(fac[["RM-RF", "Mkt-RF"]].corr().iloc[0, 1])}


def table1(raw: dict, start: str, end: str, month: int) -> dict:
    """Averages of the values at portfolio formation (July of each year)."""
    def at_formation(df):
        d = window(df, start, end)
        return d[d.index.month == month]
    n = at_formation(raw["n_firms25"])
    cap = at_formation(raw["avg_cap25"])
    total = n * cap
    share = 100 * total.div(total.sum(axis=1), axis=0)
    beme = at_formation(raw["beme25"])
    return {"years": int(len(n)), "avg_size": grid(cap.mean()), "avg_beme": grid(beme.mean()),
            "pct_market_value": grid(share.mean()), "n_firms": grid(n.mean())}


def rmo(fac: pd.DataFrame) -> pd.Series:
    """The orthogonal market: intercept plus residuals of RM-RF on SMB, HML, TERM and DEF (Table 2 note)."""
    fit = regress.ols(fac["RM-RF"].values, fac[["SMB", "HML", "TERM", "DEF"]].values)
    return pd.Series(fit.coef[0, 0] + fit.resid[:, 0], index=fac.index)


def table2(fac: pd.DataFrame, ex25: pd.DataFrame) -> dict:
    f = fac.copy()
    f["TB"] = f["RF"]
    f["RMO"] = rmo(f)
    names = ["RM", "TB", "LTG", "CB", "RM-RF", "RMO", "SMB", "HML", "TERM", "DEF"]
    pairs = [("RM-RF", "SMB"), ("RM-RF", "HML"), ("RM-RF", "TERM"), ("RM-RF", "DEF"), ("SMB", "HML"),
             ("SMB", "TERM"), ("SMB", "DEF"), ("HML", "TERM"), ("HML", "DEF"), ("TERM", "DEF")]
    T = len(ex25)
    return {"explanatory": {k: regress.describe(f[k].values) for k in names},
            "correlations": {f"{a}|{b}": float(f[[a, b]].corr().iloc[0, 1]) for a, b in pairs},
            "means": grid(ex25.mean()), "stds": grid(ex25.std(ddof=1)),
            "t_means": grid(ex25.mean() / (ex25.std(ddof=1) / np.sqrt(T)))}


def regressions(ex: pd.DataFrame, fac: pd.DataFrame, models: dict, f_cfg: dict | None = None,
                rng: np.random.Generator | None = None) -> dict:
    """The five time-series regressions for the portfolios in `ex` (any number of columns)."""
    out = {}
    for name, cols in models.items():
        X = fac[cols].values
        fit = regress.ols(ex.values, X)
        r = {"a": fit.coef[0].tolist(), "t_a": fit.t[0].tolist(), "R2": fit.r2_adj.tolist(),
             "s_e": fit.s_e.tolist(), "resid": fit.resid}
        for i, s in enumerate(SLOPE_NAMES[name]):
            r[s] = fit.coef[i + 1].tolist()
            r[f"t_{s}"] = fit.t[i + 1].tolist()
        r["mean_abs_a"] = float(np.mean(np.abs(fit.coef[0])))
        r["mean_R2"] = float(np.mean(fit.r2_adj))
        r["n_abs_t_above_2"] = int(np.sum(np.abs(fit.t[0]) > 2))
        T, L, K = len(ex), ex.shape[1], len(cols) + 1
        r["F"] = regress.f_paper(fit)
        r["F_prob"] = 1 - regress.f_paper_pvalue(r["F"], T, K, L)
        r["grs"], r["grs_p"] = regress.grs(ex.values, X)
        if f_cfg is not None:
            _, r["F_boot_prob"] = regress.bootstrap_f(ex.values, X, f_cfg["bootstrap_reps"], rng)
        out[name] = r
    return out


def regressions_vs_paper(reg: dict, tg: dict) -> dict:
    """Slopes and R^2 against Tables 3-7a, intercepts against Table 9."""
    out = {}
    for name, tab in PAPER_TABLE.items():
        cmp = {}
        for s in SLOPE_NAMES[name] + ["R2"]:
            if s in tg[tab]:
                cmp[s] = compare(reg[name][s], tg[tab][s])
        cmp["a"] = compare(reg[name]["a"], tg["table9"][name]["a"])
        cmp["t_a"] = compare(reg[name]["t_a"], tg["table9"][name]["t"])
        out[name] = cmp
    return out


def table10(fac: pd.DataFrame, ex25: pd.DataFrame, resid3: np.ndarray, jan_month: int) -> dict:
    is_jan = (fac.index.month == jan_month)
    fcols = ["RM-RF", "SMB", "HML", "TERM", "DEF"]
    fj = regress.january(fac[fcols].values, is_jan)
    ej = regress.january(ex25.values, is_jan)
    rj = regress.january(resid3, is_jan)

    def pack(j, names):
        return {n: {k: float(j[k][i]) for k in ("a", "b", "t_a", "t_b", "r2")} for i, n in enumerate(names)}
    return {"factors": pack(fj, fcols), "excess_b": grid(ej["b"]), "excess_t_b": grid(ej["t_b"]),
            "resid3_b": grid(rj["b"]), "resid3_t_b": grid(rj["t_b"])}


def table11(raw: dict, fac: pd.DataFrame, start: str, end: str, cols: list[str]) -> dict:
    out = {}
    for key in ("ep", "dp"):
        p = window(raw[key][cols], start, end)
        ex = p.sub(fac["RF"].reindex(p.index), axis=0)
        T = len(ex)
        capm = regress.ols(ex.values, fac.loc[ex.index, ["RM-RF"]].values)
        ff3 = regress.ols(ex.values, fac.loc[ex.index, ["RM-RF", "SMB", "HML"]].values)
        out[key] = {"mean": ex.mean().tolist(), "std": ex.std(ddof=1).tolist(),
                    "t_mean": (ex.mean() / (ex.std(ddof=1) / np.sqrt(T))).tolist(),
                    "capm_a": capm.coef[0].tolist(), "capm_t": capm.t[0].tolist(), "capm_b": capm.coef[1].tolist(),
                    "capm_R2": capm.r2_adj.tolist(),
                    "ff3_a": ff3.coef[0].tolist(), "ff3_t": ff3.t[0].tolist(), "ff3_b": ff3.coef[1].tolist(),
                    "ff3_s": ff3.coef[2].tolist(), "ff3_h": ff3.coef[3].tolist(), "ff3_R2": ff3.r2_adj.tolist()}
    return out


def table11_vs_paper(t11: dict, tg: dict) -> dict:
    out = {}
    for key in ("ep", "dp"):
        out[key] = {k: compare(t11[key][k], tg["table11"][key][k])
                    for k in ("mean", "capm_a", "capm_b", "ff3_a", "ff3_s", "ff3_h")}
    return out


def claims(reg: dict, t11: dict, t10: dict, near_zero: float) -> dict:
    b3 = {k: np.asarray(reg["three_factor"][k]).reshape(5, 5) for k in ("s", "h")}
    r2_capm = np.asarray(reg["capm"]["R2"])
    r2_3f = np.asarray(reg["three_factor"]["R2"])
    td = {k: float(np.mean(np.abs(reg["term_def"][k]))) for k in ("m", "d")}
    f5 = {k: float(np.mean(np.abs(reg["five_factor"][k]))) for k in ("m", "d")}
    ep_pos_3f = np.asarray(t11["ep"]["ff3_a"][1:])
    ep_pos_capm = np.asarray(t11["ep"]["capm_a"][1:])
    detail = {
        "c1_cols_falling": int(sum(np.all(np.diff(b3["s"][:, j]) < 0) for j in range(5))),
        "c2_rows_rising": int(sum(np.all(np.diff(b3["h"][i, :]) > 0) for i in range(5))),
        "c3_n_raised": int(np.sum(r2_3f > r2_capm)),
        "c4_term_def_abs": td, "c4_five_factor_abs": f5,
        "c4_ratio_m": f5["m"] / td["m"], "c4_ratio_d": f5["d"] / td["d"],
        "c5_ratio": reg["three_factor"]["mean_abs_a"] / reg["capm"]["mean_abs_a"],
        "c6_F": {k: reg[k]["F"] for k in ("capm", "smb_hml", "three_factor")},
        "c7_max_abs_a": float(np.max(np.abs(ep_pos_3f))),
        "c8_capm_a": ep_pos_capm.tolist(),
        "c9_t": {k: t10["factors"][k]["t_b"] for k in ("SMB", "HML")},
    }
    verdict = {
        "c1": detail["c1_cols_falling"] == 5,
        "c2": detail["c2_rows_rising"] == 5,
        "c3": detail["c3_n_raised"] == 25,
        "c4": detail["c4_ratio_m"] < 0.25 and detail["c4_ratio_d"] < 0.25,
        "c5": detail["c5_ratio"] <= 0.5,
        "c6": reg["three_factor"]["F"] < min(reg["capm"]["F"], reg["smb_hml"]["F"]),
        "c7": detail["c7_max_abs_a"] <= near_zero,
        "c8": bool(np.all(np.diff(ep_pos_capm) > 0)),
        "c9": all(v > 2 for v in detail["c9_t"].values()),
    }
    return {"verdict": verdict, "detail": detail, "n_hold": int(sum(verdict.values())), "n": len(verdict)}


def paper_claims(tg: dict, near_zero: float) -> dict:
    """The same claims scored on the paper's own printed numbers, as a check that I read them correctly."""
    reg = {}
    for name, tab in PAPER_TABLE.items():
        r = {s: tg[tab][s] for s in SLOPE_NAMES[name] if s in tg[tab]}
        r["R2"] = tg[tab].get("R2")
        r["a"] = tg["table9"][name]["a"]
        r["mean_abs_a"] = float(np.mean(np.abs(r["a"])))
        r["F"] = tg["table9c"]["F"][name]
        reg[name] = r
    reg["three_factor"]["b"] = tg["table6"]["b"]
    reg["capm"]["R2"] = tg["table4"]["R2"]
    t11 = {"ep": {"ff3_a": tg["table11"]["ep"]["ff3_a"], "capm_a": tg["table11"]["ep"]["capm_a"]}}
    t10 = {"factors": {k: {"t_b": v["t_b"]} for k, v in tg["table10"]["factors"].items()}}
    for name in reg:
        for s in SLOPE_NAMES[name]:
            reg[name].setdefault(s, tg["table6"].get(s) if name == "three_factor" else None)
    return claims(reg, t11, t10, near_zero)
