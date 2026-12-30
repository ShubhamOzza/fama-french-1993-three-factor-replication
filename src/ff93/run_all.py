"""Run the whole replication and write reports/results.json and the figures.

    python -m ff93.run_all
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data, factors, figures, replicate as R
from .config import ROOT, load_config, load_targets


def period_run(raw: dict, fac_all: pd.DataFrame, cfg: dict, start: str, end: str, seed: int) -> dict:
    fac = R.window(fac_all, start, end)
    ex25 = R.window(raw["ports25"], start, end).sub(fac["RF"], axis=0)
    rng = np.random.default_rng(seed)
    reg = R.regressions(ex25, fac, cfg["regressions"]["models"], cfg["f_test"], rng)
    t10 = R.table10(fac, ex25, reg["three_factor"]["resid"], cfg["table10"]["january_month"])
    t11 = R.table11(raw, fac, start, end, cfg["table11"]["portfolios"])
    for r in reg.values():
        r.pop("resid")
    return {"start": start, "end": end, "months": int(len(fac)),
            "factor_rebuild": R.factor_rebuild(fac),
            "table2": R.table2(fac, ex25), "regressions": reg, "table10": t10, "table11": t11,
            "claims": R.claims(reg, t11, t10, cfg["regressions"]["near_zero_intercept"])}


def checks(res: dict, tg: dict, cfg: dict) -> dict:
    """Every registered tolerance, scored."""
    tol = cfg["tolerance"]
    p = res["paper_period"]
    out = {}
    fr = p["factor_rebuild"]
    out["factor_rebuild"] = min(fr["smb_corr"], fr["hml_corr"]) >= tol["factor_rebuild_corr"]
    t1 = res["table1_vs_paper"]
    out["table1_size"] = t1["log_size"]["corr"] >= tol["table1_log_size_corr"]
    out["table1_beme"] = t1["beme_rel_avg"] <= tol["table1_beme_rel_avg"]
    out["table1_share"] = t1["pct_market_value"]["corr"] >= tol["table1_share_corr"]
    out["table1_firms"] = t1["n_firms"]["corr"] >= tol["table1_firms_corr"]
    ex = p["table2"]["explanatory"]
    tex = tg["table2"]["explanatory"]
    out["table2_factor_means"] = all(abs(ex[k]["mean"] - tex[k]["mean"]) <= tol["table2_factor_mean_abs"]
                                     for k in ("RM-RF", "SMB", "HML"))
    out["table2_factor_stds"] = all(abs(ex[k]["std"] - tex[k]["std"]) <= tol["table2_factor_std_abs"]
                                    for k in ("RM-RF", "SMB", "HML"))
    t2 = res["table2_vs_paper"]
    out["table2_port_means"] = (t2["means"]["mean_abs_gap"] <= tol["table2_port_mean_abs_avg"]
                                and t2["means"]["corr"] >= tol["table2_port_corr"])
    out["bond_stds"] = all(abs(ex[k]["std"] / tex[k]["std"] - 1) <= tol["bond_std_rel"] for k in ("LTG", "CB"))
    rv = res["regressions_vs_paper"]
    for name in ("capm", "smb_hml", "three_factor"):
        for s in R.SLOPE_NAMES[name]:
            out[f"{name}_{s}"] = (rv[name][s]["mean_abs_gap"] <= tol["slope_abs_avg"]
                                  and rv[name][s]["corr"] >= tol["slope_corr"])
        out[f"{name}_R2"] = rv[name]["R2"]["mean_abs_gap"] <= tol["r2_abs_avg"]
        out[f"{name}_a"] = rv[name]["a"]["mean_abs_gap"] <= tol["intercept_abs_avg"]
    tf = p["table10"]["factors"]
    out["table10_factors"] = all(abs(tf[k]["b"] - v["b"]) <= tol["table10_factor_b_abs"]
                                 for k, v in tg["table10"]["factors"].items())
    t11 = res["table11_vs_paper"]
    out["table11"] = all(t11[k][s]["mean_abs_gap"] <= tol["table11_abs_avg"]
                         for k in ("ep", "dp") for s in ("capm_a", "ff3_a", "ff3_h"))
    return {"pass": out, "n_pass": int(sum(out.values())), "n": len(out)}


def _f(v, d=2):
    return f"{v:.{d}f}"


def _near_zero(a, cut):
    return int(np.sum(np.abs(np.asarray(a)) < cut))


def build_tables(res: dict, tg: dict, cfg: dict) -> dict:
    T = {}
    p, o = res["paper_period"], res["out_of_sample"]
    ex, tex = p["table2"]["explanatory"], tg["table2"]["explanatory"]
    rows = []
    for k in ("RM", "TB", "LTG", "CB", "RM-RF", "RMO", "SMB", "HML", "TERM", "DEF"):
        rows.append({"Series": k, "Mean (paper)": _f(tex[k]["mean"]), "Mean (mine)": _f(ex[k]["mean"]),
                     "Std (paper)": _f(tex[k]["std"]), "Std (mine)": _f(ex[k]["std"]),
                     "t(mean) (paper)": _f(tex[k]["t"]), "t(mean) (mine)": _f(ex[k]["t"]),
                     "Lag-1 autocorr (paper)": _f(tex[k]["ac1"]), "Lag-1 autocorr (mine)": _f(ex[k]["ac1"])})
    T["table2_factors"] = {"columns": list(rows[0]), "rows": rows}

    rows = []
    for name, tab in R.PAPER_TABLE.items():
        reg, cmp = p["regressions"][name], res["regressions_vs_paper"][name]
        slopes = ", ".join(f"{s} {cmp[s]['mean_abs_gap']:.3f}" for s in R.SLOPE_NAMES[name] if s in cmp)
        rows.append({"Model": R.MODEL_LABEL[name], "Paper table": tab.replace("table", "Table "),
                     "Avg R² (paper)": _f(float(np.mean(tg[tab]["R2"]))), "Avg R² (mine)": _f(reg["mean_R2"]),
                     "Mean |a| (paper)": _f(float(np.mean(np.abs(tg["table9"][name]["a"])))),
                     "Mean |a| (mine)": _f(reg["mean_abs_a"]),
                     "Slope gap, mean |mine - paper|": slopes,
                     "F (paper, 32 regressions)": _f(tg["table9c"]["F"][name]), "F (mine, 25)": _f(reg["F"]),
                     "GRS p (mine)": _f(reg["grs_p"], 3)})
    T["models"] = {"columns": list(rows[0]), "rows": rows}

    a3, pa3 = np.asarray(p["regressions"]["three_factor"]["a"]).reshape(5, 5), np.asarray(tg["table9"]["three_factor"]["a"])
    T["a_three_factor"] = {"columns": ["Size"] + R.BM,
                           "rows": [{"Size": R.SIZE[i], **{R.BM[j]: f"{a3[i, j]:+.2f} ({pa3[i][j]:+.2f})" for j in range(5)}}
                                    for i in range(5)]}
    t1, tt1 = res["table1"], tg["table1"]
    rows = []
    for key, lab, fmt in (("avg_size", "Average firm size, $ millions", ".1f"), ("avg_beme", "BE/ME", ".2f"),
                          ("pct_market_value", "Share of market value, %", ".2f"), ("n_firms", "Number of firms", ".1f")):
        m, q = np.asarray(t1[key]), np.asarray(tt1[key])
        rows.append({"Characteristic": lab,
                     "Small-Low (paper / mine)": f"{q[0, 0]:{fmt}} / {m[0, 0]:{fmt}}",
                     "Small-High": f"{q[0, 4]:{fmt}} / {m[0, 4]:{fmt}}",
                     "Big-Low": f"{q[4, 0]:{fmt}} / {m[4, 0]:{fmt}}",
                     "Big-High": f"{q[4, 4]:{fmt}} / {m[4, 4]:{fmt}}",
                     "Correlation over 25 cells": _f(float(np.corrcoef(m.ravel(), q.ravel())[0, 1]), 3)})
    T["table1"] = {"columns": list(rows[0]), "rows": rows}

    rows = []
    for i, lab in enumerate(tg["table11"]["labels"]):
        e, te = p["table11"]["ep"], tg["table11"]["ep"]
        rows.append({"E/P portfolio": lab, "CAPM a (paper)": _f(te["capm_a"][i]), "CAPM a (mine)": _f(e["capm_a"][i]),
                     "3F a (paper)": _f(te["ff3_a"][i]), "3F a (mine)": _f(e["ff3_a"][i]),
                     "h (paper)": _f(te["ff3_h"][i]), "h (mine)": _f(e["ff3_h"][i])})
    T["table11_ep"] = {"columns": list(rows[0]), "rows": rows}

    yn = {True: "holds", False: "fails"}
    rows = [{"Claim": cfg["claims"][c], "Paper's own numbers": yn[res["paper_claims"]["verdict"][c]],
             f"{p['start'][:4]}-{p['end'][:4]}": yn[p["claims"]["verdict"][c]],
             f"{o['start'][:4]}-{o['end'][:4]}": yn[o["claims"]["verdict"][c]]} for c in cfg["claims"]]
    T["claims"] = {"columns": list(rows[0]), "rows": rows}

    rows = []
    for lab, d in ((f"{p['start'][:4]}-{p['end'][:4]}", p), (f"{o['start'][:4]}-{o['end'][:4]}", o)):
        e = d["table2"]["explanatory"]
        rg = d["regressions"]
        rows.append({"Period": lab, "Months": str(d["months"]),
                     "RM-RF mean (t)": f"{e['RM-RF']['mean']:.2f} ({e['RM-RF']['t']:.1f})",
                     "SMB mean (t)": f"{e['SMB']['mean']:.2f} ({e['SMB']['t']:.1f})",
                     "HML mean (t)": f"{e['HML']['mean']:.2f} ({e['HML']['t']:.1f})",
                     "Mean |a| CAPM": _f(rg["capm"]["mean_abs_a"]), "Mean |a| 3F": _f(rg["three_factor"]["mean_abs_a"]),
                     "Avg R² 3F": _f(rg["three_factor"]["mean_R2"]),
                     "GRS p CAPM": _f(rg["capm"]["grs_p"], 3), "GRS p 3F": _f(rg["three_factor"]["grs_p"], 3)})
    T["periods"] = {"columns": list(rows[0]), "rows": rows}

    rows = [{"Registered check": k.replace("_", " "), "Result": "pass" if v else "fail"}
            for k, v in res["checks"]["pass"].items()]
    T["checks"] = {"columns": ["Registered check", "Result"], "rows": rows}
    return T


def prose(res: dict, tg: dict, cfg: dict) -> dict:
    """Derived numbers quoted in the text, so no number is typed by hand."""
    p, o = res["paper_period"], res["out_of_sample"]
    cut = cfg["regressions"]["near_zero_intercept"]
    pr, orr = p["regressions"], o["regressions"]
    t1 = res["table1_vs_paper"]
    ep, tep = p["table11"]["ep"], tg["table11"]["ep"]
    out = {
        "months_paper": p["months"], "months_oos": o["months"], "oos_end": o["end"], "oos_start": o["start"],
        "oos_years": round(o["months"] / 12, 1),
        "crsp_vintage": res["vintage"]["portfolios_25"].split("using the ")[1].split(" ")[0],
        "near_zero_cut": cut,
        "n_near_zero_3f": _near_zero(pr["three_factor"]["a"], cut),
        "n_near_zero_3f_paper": _near_zero(tg["table9"]["three_factor"]["a"], cut),
        "n_near_zero_capm": _near_zero(pr["capm"]["a"], cut),
        "n_near_zero_capm_paper": _near_zero(tg["table9"]["capm"]["a"], cut),
        "n_near_zero_3f_oos": _near_zero(orr["three_factor"]["a"], cut),
        "n_t2_3f": pr["three_factor"]["n_abs_t_above_2"],
        "n_t2_3f_paper": int(np.sum(np.abs(tg["table9"]["three_factor"]["t"]) > 2)),
        "n_t2_3f_oos": orr["three_factor"]["n_abs_t_above_2"],
        "n_t2_capm": pr["capm"]["n_abs_t_above_2"],
        "n_t2_capm_paper": int(np.sum(np.abs(tg["table9"]["capm"]["t"]) > 2)),
        "mean_abs_a3_paper": float(np.mean(np.abs(tg["table9"]["three_factor"]["a"]))),
        "mean_abs_capm_paper": float(np.mean(np.abs(tg["table9"]["capm"]["a"]))),
        "small_growth_a3": pr["three_factor"]["a"][0], "small_growth_t3": pr["three_factor"]["t_a"][0],
        "small_growth_a3_paper": tg["table9"]["three_factor"]["a"][0][0],
        "small_growth_a3_oos": orr["three_factor"]["a"][0], "small_growth_t3_oos": orr["three_factor"]["t_a"][0],
        "big_growth_a3": pr["three_factor"]["a"][20], "big_growth_a3_paper": tg["table9"]["three_factor"]["a"][4][0],
        "r2_3f_min": float(np.min(pr["three_factor"]["R2"])), "r2_3f_max": float(np.max(pr["three_factor"]["R2"])),
        "r2_capm_min": float(np.min(pr["capm"]["R2"])), "r2_capm_max": float(np.max(pr["capm"]["R2"])),
        "r2_3f_oos_min": float(np.min(orr["three_factor"]["R2"])),
        "size_ratio_pct": 100 * (t1["size_ratio_median"] - 1),
        "firms_total": t1["n_firms_total"], "firms_total_paper": t1["n_firms_total_paper"],
        "beme_high_rel_pct": 100 * t1["beme_rel_by_col"][4], "beme_low_rel_pct": 100 * t1["beme_rel_by_col"][0],
        "ltg_std_rel_pct": 100 * (p["table2"]["explanatory"]["LTG"]["std"] / tg["table2"]["explanatory"]["LTG"]["std"] - 1),
        "cb_std_rel_pct": 100 * (p["table2"]["explanatory"]["CB"]["std"] / tg["table2"]["explanatory"]["CB"]["std"] - 1),
        "def_std_rel_pct": 100 * (p["table2"]["explanatory"]["DEF"]["std"] / tg["table2"]["explanatory"]["DEF"]["std"] - 1),
        "td_mean_abs_m": float(np.mean(np.abs(pr["term_def"]["m"]))),
        "td_mean_abs_d": float(np.mean(np.abs(pr["term_def"]["d"]))),
        "td_mean_abs_m_paper": float(np.mean(np.abs(tg["table3"]["m"]))),
        "td_mean_abs_d_paper": float(np.mean(np.abs(tg["table3"]["d"]))),
        "f5_mean_abs_m": float(np.mean(np.abs(pr["five_factor"]["m"]))),
        "f5_mean_abs_d": float(np.mean(np.abs(pr["five_factor"]["d"]))),
        "f5_mean_abs_m_paper": float(np.mean(np.abs(tg["table7a"]["m"]))),
        "f5_mean_abs_d_paper": float(np.mean(np.abs(tg["table7a"]["d"]))),
        "ep_capm_low": ep["capm_a"][1], "ep_capm_low_t": ep["capm_t"][1],
        "ep_capm_high": ep["capm_a"][5], "ep_capm_high_t": ep["capm_t"][5],
        "ep_capm_low_paper": tep["capm_a"][1], "ep_capm_high_paper": tep["capm_a"][5],
        "ep_ff3_max_abs": float(np.max(np.abs(ep["ff3_a"][1:]))),
        "ep_ff3_max_abs_paper": float(np.max(np.abs(tep["ff3_a"][1:]))),
        "ep_h_low": ep["ff3_h"][1], "ep_h_high": ep["ff3_h"][5],
        "ep_h_low_paper": tep["ff3_h"][1], "ep_h_high_paper": tep["ff3_h"][5],
        "ep_capm_oos_low": o["table11"]["ep"]["capm_a"][1], "ep_capm_oos_high": o["table11"]["ep"]["capm_a"][5],
        "claims_paper_hold": p["claims"]["n_hold"], "claims_oos_hold": o["claims"]["n_hold"],
        "claims_paper_numbers_hold": res["paper_claims"]["n_hold"], "claims_n": p["claims"]["n"],
        "checks_pass": res["checks"]["n_pass"], "checks_n": res["checks"]["n"],
        "jan_smb_b": p["table10"]["factors"]["SMB"]["b"], "jan_smb_t": p["table10"]["factors"]["SMB"]["t_b"],
        "jan_hml_b": p["table10"]["factors"]["HML"]["b"], "jan_hml_t": p["table10"]["factors"]["HML"]["t_b"],
        "jan_smb_b_oos": o["table10"]["factors"]["SMB"]["b"], "jan_smb_t_oos": o["table10"]["factors"]["SMB"]["t_b"],
        "jan_hml_b_oos": o["table10"]["factors"]["HML"]["b"], "jan_hml_t_oos": o["table10"]["factors"]["HML"]["t_b"],
        "jan_small_low_b": p["table10"]["excess_b"][0][0], "jan_small_high_b": p["table10"]["excess_b"][0][4],
        "jan_resid_small_mean": float(np.mean(p["table10"]["resid3_b"][0])),
        "jan_resid_small_max_t": float(np.max(np.abs(p["table10"]["resid3_t_b"][0]))),
        "jan_excess_small_mean": float(np.mean(p["table10"]["excess_b"][0])),
        "smb_hml_a_gap": res["regressions_vs_paper"]["smb_hml"]["a"]["mean_abs_gap"],
        "c5_ratio_oos": o["claims"]["detail"]["c5_ratio"],
        "oos_grs3_tiny": bool(orr["three_factor"]["grs_p"] < 0.001), "c5_ratio": p["claims"]["detail"]["c5_ratio"],
    }
    return {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in out.items()}


def main() -> dict:
    cfg, tg = load_config(), load_targets()
    raw = data.load(cfg)
    fac_all = factors.build(raw, cfg)
    P = cfg["periods"]["paper"]
    last = min(raw["ports25"].index.max(), raw["ff"].index.max(), raw["ep"].index.max(), fac_all["DEF"].dropna().index.max())
    O = {"start": cfg["periods"]["out_of_sample"]["start"], "end": str(last)}

    res = {"vintage": raw["vintage"], "periods": {"paper": P, "out_of_sample": O}}
    res["paper_period"] = period_run(raw, fac_all, cfg, P["start"], P["end"], cfg["f_test"]["seed"])
    res["out_of_sample"] = period_run(raw, fac_all, cfg, O["start"], O["end"], cfg["f_test"]["seed"] + 1)

    t1 = R.table1(raw, P["start"], P["end"], cfg["table1"]["formation_month"])
    res["table1"] = t1
    rel = np.abs(np.asarray(t1["avg_beme"]) / np.asarray(tg["table1"]["avg_beme"]) - 1)
    res["table1_vs_paper"] = {
        "log_size": R.compare(np.log(t1["avg_size"]), np.log(tg["table1"]["avg_size"])),
        "size_ratio_median": float(np.median(np.asarray(t1["avg_size"]) / np.asarray(tg["table1"]["avg_size"]))),
        "beme": R.compare(t1["avg_beme"], tg["table1"]["avg_beme"]), "beme_rel_avg": float(rel.mean()),
        "beme_rel_by_col": rel.mean(axis=0).tolist(),
        "pct_market_value": R.compare(t1["pct_market_value"], tg["table1"]["pct_market_value"]),
        "n_firms": R.compare(t1["n_firms"], tg["table1"]["n_firms"]),
        "n_firms_total": float(np.sum(t1["n_firms"])), "n_firms_total_paper": float(np.sum(tg["table1"]["n_firms"])),
    }
    pp = res["paper_period"]
    res["table2_vs_paper"] = {k: R.compare(pp["table2"][k], tg["table2"][k]) for k in ("means", "stds", "t_means")}
    res["regressions_vs_paper"] = R.regressions_vs_paper(pp["regressions"], tg)
    res["table11_vs_paper"] = R.table11_vs_paper(pp["table11"], tg)
    res["paper_claims"] = R.paper_claims(tg, cfg["regressions"]["near_zero_intercept"])
    res["checks"] = checks(res, tg, cfg)
    res["tables"] = build_tables(res, tg, cfg)
    res["prose"] = prose(res, tg, cfg)

    fp, fo = R.window(fac_all, P["start"], P["end"]), R.window(fac_all, O["start"], O["end"])
    labels = (f"{P['start'][:4]}-{P['end'][:4]}", f"{O['start'][:4]}-{O['end'][:4]}")
    figures.factor_growth(R.window(fac_all, P["start"], O["end"]), O["start"])
    figures.slopes_vs_paper(pp["regressions"], tg)
    figures.r2_by_model(pp["regressions"], tg)
    figures.intercept_maps([("Market only (CAPM)", pp["regressions"]["capm"]["a"]),
                            ("Three-factor", pp["regressions"]["three_factor"]["a"])],
                           "fig_intercepts_paper_period.png", f"Intercepts of the 25 portfolios, {labels[0]}")
    po = res["out_of_sample"]
    figures.intercept_maps([("Market only (CAPM)", po["regressions"]["capm"]["a"]),
                            ("Three-factor", po["regressions"]["three_factor"]["a"])],
                           "fig_intercepts_after.png", f"Intercepts of the 25 portfolios, {labels[1]}")
    figures.ep_intercepts(pp["table11"], tg, tg["table11"]["labels"])
    figures.january(pp["table10"], po["table10"], tg, labels)
    figures.premia_by_period(pp, po, labels)
    del fp, fo

    out = ROOT / "reports" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    print("wrote", out.relative_to(ROOT))
    return res


if __name__ == "__main__":
    main()
