"""Write notebooks/Fama_French_1993_Replication.ipynb (executed afterwards with nbconvert).

Every regression runs live in the notebook from the downloaded data. Only the bootstrap of the F-test (10,000
draws per model) is read from reports/results.json, which `python -m ff93.run_all` writes. Numbers in the prose are
{{tokens}} filled from results.json, paper/targets.json and config.yaml by tools/render.py, so no result is typed
by hand.

    python tools/make_notebook.py           write the notebook
    python tools/make_notebook.py --check   exit 1 if the notebook's text is out of date (used by the tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from render import load_context, render_text  # noqa: E402

OUT = ROOT / "notebooks" / "Fama_French_1993_Replication.ipynb"

CELLS = [
("md", """# Do size and value stand for real risks? A replication of Fama & French (1993)

Replication of Fama, E. F. and French, K. R. (1993), "Common risk factors in the returns on stocks and bonds",
Journal of Financial Economics 33, 3-56. Built for my portfolio of paper replications.

Short version. Fama and French showed that three stock-market factors, the market, a size factor (SMB) and a value
factor (HML), explain both the month-to-month movements and the average returns of 25 portfolios sorted on size and
book-to-market, where the market alone fails. I rebuilt the factors their way and every stock-side table that free
data allows, for the paper's {{results.prose.months_paper}} months from July 1963 to December 1991, and then ran the
same code on the {{results.prose.months_oos}} months from {{results.prose.oos_start}} to {{results.prose.oos_end}}.

Main results. The three-factor slopes match the paper's almost exactly (correlations of
{{results.regressions_vs_paper.three_factor.s.corr:.3f}} for size and {{results.regressions_vs_paper.three_factor.h.corr:.3f}}
for value), {{results.prose.checks_pass}} of {{results.prose.checks_n}} registered checks pass, and all
{{results.prose.claims_n}} of the paper's claims I tested hold on its own period. After 1991,
{{results.prose.claims_oos_hold}} of {{results.prose.claims_n}} hold: the factors still explain how portfolios move,
but the size premium and the January effect are gone, and the three-factor model no longer prices the 25
portfolios. Section 16 goes through what replicates and what does not."""),

("md", """## 0. Setup

The package `ff93` holds the code, one module per stage of the paper. `config.yaml` holds every setting,
`paper/targets.json` every number I copied from the paper with its page and table, and `reports/results.json`
everything the full run produced. The cell below loads all three and the downloaded data."""),

("code", """import json, sys
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np, pandas as pd
from IPython.display import Image, display

from ff93 import data, factors, regress, replicate as R
from ff93.config import load_config, load_targets

cfg, tg = load_config(), load_targets()
res = json.loads((ROOT / "reports" / "results.json").read_text(encoding="utf-8"))
tab = lambda name: pd.DataFrame(res["tables"][name]["rows"])
fig = lambda name: display(Image(str(ROOT / "figures" / name)))
grid = lambda v: pd.DataFrame(np.asarray(v, float).reshape(5, 5), index=R.SIZE, columns=R.BM)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda v: f"{v:,.2f}")"""),

("md", """## 1. The paper in one page

In 1992 Fama and French showed that two firm characteristics, size (market equity, ME) and the ratio of book equity
to market equity (BE/ME), explain the cross-section of average stock returns and that market beta adds almost
nothing. That left a question: are size and BE/ME proxies for risks that move many stocks together, or just
patterns in average returns? The 1993 paper tests this with time-series regressions, which ask two things at once.
If a factor captures a shared source of risk, its slopes are large and the R² is high. If the factors also explain
average returns, the regression intercepts are zero.

The steps:

1. Each June from 1963 to 1991, sort NYSE, Amex and NASDAQ stocks into five size groups and five BE/ME groups
   with NYSE breakpoints, giving 25 portfolios. Their value-weighted monthly returns from July to June are the
   dependent variables (Sections 2 and 3, Table 1).
2. Build the explanatory returns (Section 2, Table 2). RM-RF is the market's excess return. SMB is
   the average return on three small-stock portfolios minus three big-stock portfolios, and HML the average of two
   high-BE/ME portfolios minus two low ones, all from a separate 2x3 sort. TERM is the long government bond return
   minus the bill rate, and DEF the corporate bond return minus the government bond return.
3. Regress each portfolio's excess return on the bond factors alone (Table 3), the market alone (Table 4), SMB
   and HML alone (Table 5), all three stock factors (Table 6) and all five (Table 7a). This is Section 4.
4. Test whether the intercepts are zero, one at a time and jointly with an F-test (Section 5, Table 9).
5. Check January seasonals (Table 10) and portfolios formed on E/P and D/P, which the factors were not built from
   (Section 6, Table 11).

```
for each model in [TERM+DEF, RM-RF, SMB+HML, RM-RF+SMB+HML, all five]:
    for each of the 25 portfolios p, months July 1963 to December 1991:
        R_p - RF = a + b (RM - RF) + s SMB + h HML + m TERM + d DEF + e      # only the model's factors
        record a, slopes, t-statistics, adjusted R^2, residuals
    F = a' S^-1 a (T - K - L + 1) / (L (T - K) w11)                          # Table 9c
    bootstrap F with the intercepts set to zero, resampling months
```

The paper's conclusion (Section 7): three stock-market factors and two bond factors capture common
variation in returns, and the three stock factors also do a good job of explaining average stock returns, with
intercepts close to zero.

What is the same and what is different here:

| | Paper | This replication |
|---|---|---|
| Stock data | CRSP and Compustat as of the early 1990s | Ken French's library, built from the {{results.prose.crsp_vintage}} CRSP file |
| 25 portfolios | NYSE breakpoints, formed each June | French's 25, the same rules |
| RM | value-weighted 25 portfolios plus negative-BE stocks | value-weighted 25 portfolios (the negative-BE firms are not published) |
| SMB and HML | six 2x3 portfolios | the same formulas on French's six portfolios |
| TERM and DEF | Ibbotson long government and corporate bond returns | approximated from FRED yields with a 20-year par bond |
| Bond portfolios | seven government and corporate portfolios | left out, not free |
| F-test | 25 stock and 7 bond regressions | 25 stock regressions |
| Sample | July 1963 to December 1991 | the same, plus {{results.prose.oos_start}} to {{results.prose.oos_end}} |

Background I leaned on from my own library: Fama and MacBeth (1973) for the cross-section regressions this paper
replaces with time-series ones; Fama and French (2015) and Carhart (1997) for where the model went next; and
Jansen, Machine Learning for Algorithmic Trading (2nd ed.), Chapter 4 ("Building on decades of factor research")
and Chapter 7 ("How to build a linear factor model") for factor models as linear models with chosen features."""),

("md", """## 2. The data

All stock data come from Ken French's data library, which publishes the paper's portfolios rebuilt every year from
the current CRSP and Compustat files. I use five files: the 25 size-BE/ME portfolios (returns, number of firms,
average firm size and BE/ME for each month), the six 2x3 portfolios behind SMB and HML, the factor file (for the
one-month bill rate RF and the published factors), and the portfolios formed on E/P and on D/P. Bond yields come
from FRED: the long-term government yield (LTGOVTBD, which ends in June 2000, then the 20-year Treasury GS20) and
Moody's Aaa corporate yield. `ff93.data` downloads each file once into `data/` and records the CRSP vintage line
of each French file. The cell prints the size and span of each table and checks for missing values in the paper's
period."""),

("code", """raw = data.load(cfg)
P, O = res["periods"]["paper"], res["periods"]["out_of_sample"]
prof = pd.DataFrame({k: {"columns": v.shape[1] if v.ndim > 1 else 1, "first": str(v.index[0]), "last": str(v.index[-1]),
                         "missing in paper period": int(v.loc[P["start"]:P["end"]].isna().sum().sum())}
                     for k, v in raw.items() if hasattr(v, "index")}).T
display(prof)
display(pd.Series(raw["vintage"], name="vintage line").to_frame())
display(raw["ports25"].loc[P["start"]:P["end"]].iloc[:3, :6])"""),

("md", """Every table covers the paper's period with no missing values. The stock files come from the
{{results.prose.crsp_vintage}} CRSP vintage (the E/P and D/P files from a slightly later one), so they include every
correction made to CRSP and Compustat since 1993. That is the main reason the numbers below will differ from the
paper's in the second decimal. The returns are in percent per month: a value of 2.0 means 2%."""),

("md", """## 3. Building the factors the paper's way

The paper's market return covers the stocks in its 25 portfolios, not all of CRSP, so I weight the 25 portfolio
returns by each portfolio's total market value at the start of the month (number of firms times average size).
SMB and HML come from the six 2x3 portfolios with the formulas in the Table 9c note. French still publishes SMB and
HML built this way, so comparing mine with his checks that I have the formulas right.

TERM and DEF need bond returns, and the paper's Ibbotson indexes are not free. FRED has yields, so I turn a yield
series into a return by pricing a 20-year bond: each month I buy it at par at last month's yield and sell it a month
later, one month shorter, at this month's yield, and add a month of coupon. TERM is that government return minus
RF, and DEF the Aaa corporate return minus the government return."""),

("code", """fac_all = factors.build(raw, cfg)
fp = fac_all.loc[P["start"]:P["end"]]
display(pd.Series(R.factor_rebuild(fp)).to_frame("paper period"))
display(fp[["RF", "RM-RF", "SMB", "HML", "LTG", "CB", "TERM", "DEF"]].head())"""),

("md", """The rebuilt SMB and HML correlate with French's published series at
{{results.paper_period.factor_rebuild.smb_corr:.6f}} and {{results.paper_period.factor_rebuild.hml_corr:.6f}}, and the
largest monthly difference is {{results.paper_period.factor_rebuild.smb_max_abs_diff:.3f}} percentage points, which
is rounding. My market factor averages {{results.paper_period.factor_rebuild.rm_rf_mean:.3f}}% a month against
{{results.paper_period.factor_rebuild.mkt_rf_mean:.3f}}% for French's all-CRSP market; the two correlate at
{{results.paper_period.factor_rebuild.rm_mkt_corr:.4f}}. The bond factors are checked against the paper's Table 2 in
Section 6."""),

("md", """## 4. Design choices

Every choice below was fixed in `config.yaml` before the new run (Tables 2, 6 and 9 had been run in October, so
their tolerances were set after seeing those results).

| Choice | Setting | Why |
|---|---|---|
| Sample | {{config.periods.paper.start}} to {{config.periods.paper.end}} | the paper's {{targets.sample.months}} months |
| Market factor | value-weighted 25 portfolios | the paper's definition; in October it halved the gap in the size slopes |
| SMB and HML | rebuilt from the six portfolios | the paper's formulas, checked against the published series |
| Bond return | {{config.bonds.maturity_years}}-year par bond, {{config.bonds.coupons_per_year}} coupons a year | closest free stand-in for Ibbotson's long-term indexes |
| Government yield | LTGOVTBD, then GS20 | GS20 is missing from 1987 to 1993; LTGOVTBD covers the paper's years |
| Corporate yield | Moody's Aaa | a long high-grade corporate yield, like Ibbotson's corporate index |
| R² | adjusted | the paper reports adjusted R² (Table 3 note) |
| Standard errors | classical OLS | what the paper reports |
| F-test bootstrap | {{config.f_test.bootstrap_reps:,}} draws, months resampled | the paper's method (Table 9c note) |
| Near-zero intercept | {{config.regressions.near_zero_intercept}}% a month | the paper's own yardstick (p.49) |
| Held-out period | {{results.prose.oos_start}} to {{results.prose.oos_end}}, run once | a test the paper could not have seen |"""),

("md", """## 5. Table 1: what is in the 25 portfolios

Table 1 describes the portfolios: average firm size, BE/ME, share of total market value and number of firms. It is
not a test, but it shows what the factors have to explain. The paper averages the values at formation each year,
so I take each July from 1963 to 1991 and average them. The table shows the four corner portfolios and the
correlation over all 25 cells."""),

("code", """t1 = R.table1(raw, P["start"], P["end"], cfg["table1"]["formation_month"])
display(tab("table1"))
display(pd.concat({"BE/ME, paper": grid(tg["table1"]["avg_beme"]), "BE/ME, mine": grid(t1["avg_beme"])}, axis=1))"""),

("md", """The structure is the paper's. Small portfolios hold many tiny firms and a sliver of market value; the
Big-Low portfolio alone holds {{results.table1.pct_market_value.4.0:.1f}}% of it (the paper:
{{targets.table1.pct_market_value.4.0:.1f}}%). Firm sizes are about {{results.prose.size_ratio_pct:.0f}}% larger in
French's current data, and the portfolios hold {{results.prose.firms_total:,.0f}} firms in total against the paper's
{{results.prose.firms_total_paper:,.0f}}, because CRSP and Compustat have added firms since 1993. BE/ME is within
{{results.prose.beme_low_rel_pct:.0f}}% in the low-BE/ME column but {{results.prose.beme_high_rel_pct:.0f}}% higher in
the high column. French's BE/ME is a value-weighted average, and a handful of large distressed firms in the
high-BE/ME groups pull it up. All four characteristics correlate above
{{config.tolerance.table1_firms_corr}} with the paper's over the 25 cells, so the registered checks pass."""),

("md", """## 6. Table 2: the explanatory returns and the 25 portfolios

Before any regression I check the inputs: mean, standard deviation, t-statistic of the mean and lag-1
autocorrelation of every explanatory return, then the average excess returns of the 25 portfolios. If the factors
or portfolios were built wrongly, it would show here first."""),

("code", """ex25 = raw["ports25"].loc[P["start"]:P["end"]].sub(fp["RF"], axis=0)
t2 = R.table2(fp, ex25)
display(tab("table2_factors"))
display(pd.Series(t2["correlations"]).to_frame("mine").join(pd.Series(tg["table2"]["correlations"]).rename("paper")))
display(pd.concat({"mean excess return, paper": grid(tg["table2"]["means"]), "mine": grid(t2["means"])}, axis=1))"""),

("md", """The stock factors line up. RM-RF averages {{results.paper_period.table2.explanatory.RM-RF.mean:.2f}}% a month
(paper {{targets.table2.explanatory.RM-RF.mean:.2f}}), SMB {{results.paper_period.table2.explanatory.SMB.mean:.2f}}%
({{targets.table2.explanatory.SMB.mean:.2f}}) and HML {{results.paper_period.table2.explanatory.HML.mean:.2f}}%
({{targets.table2.explanatory.HML.mean:.2f}}), with standard deviations within a few hundredths. HML is the only
stock factor whose mean is reliably above zero (t = {{results.paper_period.table2.explanatory.HML.t:.2f}}, paper
{{targets.table2.explanatory.HML.t:.2f}}). The 25 average excess returns are
{{results.table2_vs_paper.means.mean_abs_gap:.3f}}% a month from the paper's on average and correlate at
{{results.table2_vs_paper.means.corr:.2f}}; in every size row, high-BE/ME portfolios earn more than low ones.

The bond factors are rougher, as expected from a yield-based approximation. My LTG volatility is
{{results.prose.ltg_std_rel_pct:+.0f}}% off the paper's and CB {{results.prose.cb_std_rel_pct:+.0f}}%, both inside the
registered 25%, but DEF is {{results.prose.def_std_rel_pct:+.0f}}% off. My LTG has a lag-1 autocorrelation of
{{results.paper_period.table2.explanatory.LTG.ac1:.2f}} against the paper's {{targets.table2.explanatory.LTG.ac1:.2f}}.
The cause is the data: FRED's yields are monthly averages, not month-end values, and averaging carries part of each
month's move into the next. The TERM-DEF correlation is {{results.paper_period.table2.correlations.TERM|DEF:.2f}}
against {{targets.table2.correlations.TERM|DEF:.2f}}. Sections 7 and 11, which rest on TERM and DEF,
can check the direction of the paper's argument but cannot match its cells."""),

("md", """## 7. Table 3: the bond factors alone

The first regression puts only TERM and DEF on the right-hand side. The paper finds that both slopes are large
and highly significant for every stock portfolio (stocks share the bond market's interest rate and default
risks), but the R² is low because those factors explain little of what moves stocks. The table shows my slopes
next to the paper's."""),

("code", """models = cfg["regressions"]["models"]
reg = R.regressions(ex25, fp, models)       # all five models; the bootstrap runs in run_all
td = reg["term_def"]
display(pd.concat({"m, paper": grid(tg["table3"]["m"]), "m, mine": grid(td["m"]),
                   "d, paper": grid(tg["table3"]["d"]), "d, mine": grid(td["d"])}, axis=1))
display(pd.concat({"R², paper": grid(tg["table3"]["R2"]), "R², mine": grid(td["R2"])}, axis=1))"""),

("md", """The pattern holds with weaker numbers. Every m slope is near the paper's (mean |m|
{{results.prose.td_mean_abs_m:.2f}} against {{results.prose.td_mean_abs_m_paper:.2f}}) and the R² values are small,
as in the paper ({{results.paper_period.regressions.term_def.mean_R2:.2f}} on average against
{{results.tables.models.rows.0.Avg R² (paper)}}). The DEF slopes are about a third of the paper's (mean |d| {{results.prose.td_mean_abs_d:.2f}} against
{{results.prose.td_mean_abs_d_paper:.2f}}). This is the approximation showing: my DEF uses Aaa bonds only and
smoothed yields, so it has less of the stock-like default risk that Ibbotson's corporate index carries."""),

("md", """## 8. Table 4: the market alone (the baseline)

The CAPM is the baseline every other model has to beat. With RM-RF alone, the paper finds slopes near 1 for all 25
portfolios and R² from about 0.6 for small stocks to 0.9 for big ones: the market captures a lot of the shared
variation but not all of it."""),

("code", """display(pd.concat({"b, paper": grid(tg["table4"]["b"]), "b, mine": grid(reg["capm"]["b"]),
                   "R², paper": grid(tg["table4"]["R2"]), "R², mine": grid(reg["capm"]["R2"])}, axis=1))"""),

("md", """The market-only regression replicates almost exactly: the b slopes are
{{results.regressions_vs_paper.capm.b.mean_abs_gap:.3f}} from the paper's on average and the R² values
{{results.regressions_vs_paper.capm.R2.mean_abs_gap:.3f}}. R² runs from {{results.prose.r2_capm_min:.2f}} to
{{results.prose.r2_capm_max:.2f}}. The lowest values are the small portfolios, where something besides the market
moves returns."""),

("md", """## 9. Table 5: SMB and HML alone

Next the paper drops the market and keeps only SMB and HML. If size and value proxy for shared risks, their slopes
should line up with the sort: size slopes falling from small to big portfolios, value slopes rising from low to
high BE/ME."""),

("code", """display(pd.concat({"s, paper": grid(tg["table5"]["s"]), "s, mine": grid(reg["smb_hml"]["s"]),
                   "h, paper": grid(tg["table5"]["h"]), "h, mine": grid(reg["smb_hml"]["h"])}, axis=1))"""),

("md", """The slopes match the paper's to {{results.regressions_vs_paper.smb_hml.s.mean_abs_gap:.3f}} (s) and
{{results.regressions_vs_paper.smb_hml.h.mean_abs_gap:.3f}} (h) on average, and both patterns are clear: s falls
with size and h rises with BE/ME. R² is low for big portfolios (the market is missing), averaging
{{results.paper_period.regressions.smb_hml.mean_R2:.2f}} (paper {{results.tables.models.rows.2.Avg R² (paper)}})."""),

("md", """## 10. Table 6: the three-factor model

This is the paper's main regression: RM-RF, SMB and HML together. The question is whether the three slopes keep
their patterns and whether R² rises well above the market-only regression. Figure 2 plots my 75 slopes against the
paper's."""),

("code", """ff3 = reg["three_factor"]
display(pd.concat({"s, mine": grid(ff3["s"]), "h, mine": grid(ff3["h"]), "R², mine": grid(ff3["R2"])}, axis=1))
fig("fig2_slopes_vs_paper.png")
fig("fig3_r2_by_model.png")"""),

("md", """This is the strongest part of the replication. The b, s and h slopes are within
{{results.regressions_vs_paper.three_factor.b.mean_abs_gap:.3f}}, {{results.regressions_vs_paper.three_factor.s.mean_abs_gap:.3f}}
and {{results.regressions_vs_paper.three_factor.h.mean_abs_gap:.3f}} of the paper's on average. Size slopes fall
from small to big in every BE/ME column and value slopes rise from low to high BE/ME in every size row (claims c1
and c2). R² runs from {{results.prose.r2_3f_min:.2f}} to {{results.prose.r2_3f_max:.2f}} and averages
{{results.paper_period.regressions.three_factor.mean_R2:.2f}}, against {{results.paper_period.regressions.capm.mean_R2:.2f}}
for the market alone. Adding SMB and HML raises R² for {{results.paper_period.claims.detail.c3_n_raised}} of the 25
portfolios. The market slopes are the least exact (correlation {{results.regressions_vs_paper.three_factor.b.corr:.2f}}),
because they are all close to 1 and small revisions in the data move them relative to each other."""),

("md", """## 11. Table 7a: all five factors

With TERM and DEF added to the three stock factors, the paper finds that the bond slopes collapse toward zero.
The stock factors already carry the bond-market risk that stocks share, through the market factor. If my rough TERM
and DEF behave the same way, the paper's point holds even with an approximation."""),

("code", """f5 = reg["five_factor"]
display(pd.concat({"m, paper": grid(tg["table7a"]["m"]), "m, mine": grid(f5["m"]),
                   "d, paper": grid(tg["table7a"]["d"]), "d, mine": grid(f5["d"])}, axis=1))"""),

("md", """The collapse is clear. Mean |m| falls from {{results.prose.td_mean_abs_m:.2f}} to
{{results.prose.f5_mean_abs_m:.2f}} (paper: {{results.prose.td_mean_abs_m_paper:.2f}} to
{{results.prose.f5_mean_abs_m_paper:.2f}}) and mean |d| from {{results.prose.td_mean_abs_d:.2f}} to
{{results.prose.f5_mean_abs_d:.2f}} (paper: {{results.prose.td_mean_abs_d_paper:.2f}} to
{{results.prose.f5_mean_abs_d_paper:.2f}}). The five-factor slopes are almost the same size as the paper's even though
my Table 3 DEF slopes were a third of its, and the R² barely moves from the three-factor model. Claim c4 holds."""),

("md", """## 12. Table 9: are the intercepts zero?

Slopes and R² say whether factors capture shared variation. Intercepts say whether they explain average returns:
an intercept is the part of a portfolio's average excess return that its factor exposures do not account for. I
show the intercepts of each model, count how many are within {{config.regressions.near_zero_intercept}}% a month of
zero, and test all 25 jointly with the paper's F-statistic and the Gibbons, Ross and Shanken (GRS) test. The
bootstrap probabilities come from the full run."""),

("code", """display(tab("models"))
display(tab("a_three_factor"))
boot = {k: res["paper_period"]["regressions"][k]["F_boot_prob"] for k in models}
display(pd.DataFrame({"F (mine)": {k: reg[k]["F"] for k in models}, "F prob (mine)": {k: reg[k]["F_prob"] for k in models},
                      "bootstrap prob (mine)": boot, "F (paper, 32)": tg["table9c"]["F"],
                      "F prob (paper)": tg["table9c"]["F_prob"]}).round(3))
fig("fig_intercepts_paper_period.png")"""),

("md", """The intercepts follow the paper's pattern. With the market alone, intercepts rise from negative for growth stocks
to about +0.5% a month for value stocks: {{results.prose.n_t2_capm}} have |t| above 2 (paper
{{results.prose.n_t2_capm_paper}}). SMB and HML without the market leave large positive intercepts everywhere
(mean |a| {{results.paper_period.regressions.smb_hml.mean_abs_a:.2f}}), because only the market factor carries the
average premium of stocks over bills. With all three factors the mean |a| falls to
{{results.paper_period.regressions.three_factor.mean_abs_a:.2f}} (paper {{results.prose.mean_abs_a3_paper:.2f}}) and
{{results.prose.n_near_zero_3f}} of 25 are within {{config.regressions.near_zero_intercept}}% of zero (paper
{{results.prose.n_near_zero_3f_paper}}).

The joint test agrees. My F-statistic falls from {{results.paper_period.regressions.capm.F:.2f}} for the CAPM to
{{results.paper_period.regressions.three_factor.F:.2f}} for three factors, the same ordering as the paper's pooled test
(claim c6). On the 25 stock portfolios alone the three-factor model is not rejected at 5% (GRS p =
{{results.paper_period.regressions.three_factor.grs_p:.3f}}), while the CAPM is (p =
{{results.paper_period.regressions.capm.grs_p:.3f}}). The paper's pooled test, with seven bond portfolios added,
rejects even the three-factor model at the 5% level (probability {{targets.table9c.F_prob.three_factor}}), so my
stock-only test is the friendlier of the two.

One portfolio stands out in both: small growth stocks (Small-Low) have a three-factor intercept of
{{results.prose.small_growth_a3:+.2f}}% a month, meaning they earn less than their exposures predict (t =
{{results.prose.small_growth_t3:.1f}}, paper {{results.prose.small_growth_a3_paper:+.2f}}). It is the largest
three-factor intercept in the paper too. The SMB+HML intercepts are the one registered check that fails: their average gap to the paper is
{{results.prose.smb_hml_a_gap:.3f}}% against a tolerance of {{config.tolerance.intercept_abs_avg}}%. Their slopes pass,
so the gap comes from the average returns of the portfolios, which differ slightly in French's revised data."""),

("md", """## 13. Table 10: January

Small stocks earned much of their premium in January in this period. The paper regresses each return on a January
dummy to see whether the factors carry that seasonal, and whether anything is left in the residuals of the factor
regressions. I run the same regression on the factors, on the 25 excess returns and on the three-factor residuals
(the paper uses five-factor residuals; mine would differ only through the approximate TERM and DEF)."""),

("code", """t10 = R.table10(fp, ex25, regress.ols(ex25.values, fp[["RM-RF", "SMB", "HML"]].values).resid, 1)
display(pd.DataFrame(t10["factors"]).T[["a", "b", "t_b"]].join(pd.DataFrame(tg["table10"]["factors"]).T, rsuffix=" (paper)"))
display(pd.concat({"January b, excess": grid(t10["excess_b"]), "January b, residual": grid(t10["resid3_b"])}, axis=1))"""),

("md", """SMB earns {{results.prose.jan_smb_b:.2f}}% more in January than in other months (t =
{{results.prose.jan_smb_t:.1f}}) and HML {{results.prose.jan_hml_b:.2f}}% (t = {{results.prose.jan_hml_t:.1f}}), close to
the paper's {{targets.table10.factors.SMB.b}} and {{targets.table10.factors.HML.b}}. The smallest stocks earn about
{{results.prose.jan_excess_small_mean:.1f}}% extra in January. After the three factors, the residual January effect
for small stocks shrinks to about {{results.prose.jan_resid_small_mean:.1f}}% but stays significant (the largest t is
{{results.prose.jan_resid_small_max_t:.1f}}), so the factors carry most of the January seasonal, not all of it. The paper's five-factor residuals show the same, with a
January slope of {{targets.table10.five_factor_resid_b_small.0}} for the smallest growth portfolio."""),

("md", """## 14. Table 11: portfolios the factors were not built from

The hardest test in the paper uses portfolios sorted on earnings/price (E/P) and dividend/price (D/P), which SMB and
HML were not built from. With the market alone, average returns rise with E/P and the intercepts follow. If the
three factors are real, the intercepts should vanish and the HML slopes should take over the pattern. French
publishes both sorts; I use the firms with negative earnings or no dividends and the five quintiles, as in the
paper."""),

("code", """t11 = R.table11(raw, fac_all, P["start"], P["end"], cfg["table11"]["portfolios"])
display(tab("table11_ep"))
fig("fig4_ep_intercepts.png")"""),

("md", """The CAPM leaves the E/P pattern: intercepts rise from {{results.prose.ep_capm_low:+.2f}}% a month for the lowest
positive-E/P quintile (t = {{results.prose.ep_capm_low_t:.1f}}) to {{results.prose.ep_capm_high:+.2f}}% for the highest
(t = {{results.prose.ep_capm_high_t:.1f}}); the paper has {{results.prose.ep_capm_low_paper:+.2f}} and
{{results.prose.ep_capm_high_paper:+.2f}}. The three-factor model removes it: the largest positive-E/P intercept is
{{results.prose.ep_ff3_max_abs:.2f}}% (paper {{results.prose.ep_ff3_max_abs_paper:.2f}}), within the paper's
{{config.regressions.near_zero_intercept}}% yardstick (claim c7). The work is done by HML, whose slope rises from
{{results.prose.ep_h_low:+.2f}} to {{results.prose.ep_h_high:+.2f}} across the quintiles (paper
{{results.prose.ep_h_low_paper:+.2f}} to {{results.prose.ep_h_high_paper:+.2f}}). The D/P portfolios behave the same way,
and both pass the registered tolerance."""),

("md", """## 15. Out of sample: {{results.prose.oos_start}} to {{results.prose.oos_end}}

The paper's conclusions come from 1963 to 1991. The {{results.prose.months_oos}} months since then are a test it
could not have seen. I run every regression again on them, unchanged, and score the same nine claims. This is the
held-out test of the project: nothing was tuned on it."""),

("code", """po = res["out_of_sample"]
display(tab("periods"))
display(tab("claims"))
fig("fig6_premia_by_period.png")
fig("fig_intercepts_after.png")
fig("fig5_january.png")
fig("fig1_factor_growth.png")"""),

("md", """The model's two jobs come out differently after 1991.

As a description of risk it still works. The three factors explain {{results.out_of_sample.regressions.three_factor.mean_R2:.0%}}
of monthly variation on average (lowest {{results.prose.r2_3f_oos_min:.2f}}), the size and value slopes keep their
patterns (c1, c2), adding SMB and HML still raises R² everywhere (c3), and the bond factors still drop out (c4).
The E/P intercepts are still small under three factors (c7).

As a model of average returns it works much less well. The size premium has gone: SMB averaged
{{results.out_of_sample.table2.explanatory.SMB.mean:.2f}}% a month (t = {{results.out_of_sample.table2.explanatory.SMB.t:.1f}}).
HML averaged {{results.out_of_sample.table2.explanatory.HML.mean:.2f}}% (t = {{results.out_of_sample.table2.explanatory.HML.t:.1f}}),
down from {{results.paper_period.table2.explanatory.HML.mean:.2f}}% before 1992. The January seasonal in SMB and HML has disappeared (c9 fails: January b of
{{results.prose.jan_smb_b_oos:.2f}} and {{results.prose.jan_hml_b_oos:.2f}}). The three-factor intercepts are now
{{results.prose.c5_ratio_oos:.2f}} times the CAPM's, not under half (c5 fails), and the GRS test rejects the
three-factor model as firmly as the CAPM ({{results.prose.oos_grs3_tiny?p below 0.001|p above 0.001}}). Small
growth stocks are the worst cell again, at {{results.prose.small_growth_a3_oos:+.2f}}% a month (t =
{{results.prose.small_growth_t3_oos:.1f}}). The CAPM no longer shows a clean E/P pattern (c8 fails), mostly because
the value premium behind it shrank."""),

("md", """## 16. Re-evaluation

This section scores the replication against the paper, against my proposal and against the registered settings,
and lists what went wrong.

### What replicates

{{table:claims}}

All {{results.prose.claims_n}} claims hold on the paper's period. The three-factor slopes and R² match the paper's to
about two hundredths, the intercept patterns and the F-test ordering are the paper's, and the E/P and D/P results
carry over. {{results.prose.checks_pass}} of the {{results.prose.checks_n}} registered checks pass:

{{table:checks}}

### What does not, and why, in order of importance

1. After 1991 the three-factor model stops pricing the 25 portfolios. The same code that matches the paper on its
   sample fails the GRS test after it, so this is about the later data and not about the replication. The likely reasons are that
   the premiums changed and that small growth stocks became even more of an outlier.
2. The bond factors are approximations. My DEF has about a third of the paper's slope in Table 3 and too little
   volatility, because it uses Aaa yields only and FRED's yields are monthly averages. The five-factor result
   holds anyway.
3. The SMB+HML intercepts miss the registered tolerance: their average gap to the paper is
   {{results.prose.smb_hml_a_gap:.3f}}% a month against {{config.tolerance.intercept_abs_avg}}%. The average excess returns of a few portfolios differ from the paper's in French's revised
   data, and a model without the market puts all of that into the intercept.
4. Table 1's BE/ME for the high-BE/ME column is {{results.prose.beme_high_rel_pct:.0f}}% above the paper's. French's
   value-weighted BE/ME and the paper's average differ where a few large firms have extreme ratios.

### What I got wrong

Claim c3 as I registered it ("raises R² for all 25") fails on the paper's own printed numbers: the Big-2 portfolio
shows 0.92 in both Table 4 and Table 6, a tie at two decimals. On the paper's numbers
{{results.prose.claims_paper_numbers_hold}} of {{results.prose.claims_n}} claims hold, and the ninth is that tie. I kept
c3 as registered. In October I also used French's published SMB and HML without building them; building them took
ten lines and confirmed the published ones are still the 1993 definition.

### Against my proposal

The proposal listed Tables 1 to 7a, 9, 10 and 11 and an out-of-sample run. All of them are here. The bond side
(Tables 7b and 8 for bond portfolios), Table 1's E/P and D/P rows and the split-sample tests are left out, as the
proposal said, because they need data that is not free.

### Changes after pre-registration

None to the design or the tolerances. One thing was added for reading the results, not for testing them: the
claims are also scored on the paper's own printed numbers.

### The ML life cycle, item by item

| Step | Where |
|---|---|
| Question | Section 1: do size and value stand for shared risks that also explain average returns? |
| Data and profiling | Section 2 |
| Cleaning | Section 2: missing-value codes in French's files become NaN; none fall in the paper's period |
| Features | Section 3: the factors are the features, built the paper's way and checked against the published ones |
| Baseline | the market-only model (Section 8) and the bond-only model (Section 7) |
| Model comparison | five nested linear models (Sections 7 to 11), compared on R², intercepts and the F-test |
| Uncertainty | t-statistics, the F distribution and a {{config.f_test.bootstrap_reps:,}}-draw bootstrap |
| Held-out test | Section 15, run once with the registered settings |
| Overfitting check | no parameters were tuned; the held-out period is where the model weakens |
| Fairness, monitoring | not applicable: no people are scored and nothing is deployed |

### If I took this further

Add momentum (Carhart 1997) and profitability and investment (Fama and French 2015) and see whether the post-1991
intercepts shrink. Run the cross-section regressions of Fama and MacBeth (1973) on the same portfolios to see if
the premiums are priced in the cross-section after 1991. Replace the yield-based bond returns with a measured
long-bond index if one becomes available."""),

("md", """## 17. Wrap up

Do size and value stand for real risks? On the paper's data, yes, in the sense the paper tests. SMB and HML capture
strong shared variation in stock returns that the market misses, they absorb the bond-market factors, and with the
market they leave intercepts close to zero on the 25 portfolios and on E/P and D/P portfolios they were not built
from. I reproduced that from today's version of the data, with slopes within a few hundredths of the paper's.
After 1991 the risk side holds and the pricing side does not: the factors still explain about
{{results.out_of_sample.regressions.three_factor.mean_R2:.0%}} of monthly variation, but the size premium and the
January effect vanished and the three-factor model is rejected. The main caveats are the approximated bond factors
and the missing bond portfolios."""),

("md", """## References

- Carhart, M. M. (1997). On persistence in mutual fund performance. Journal of Finance 52, 57-82.
- Fama, E. F. and French, K. R. (1992). The cross-section of expected stock returns. Journal of Finance 47, 427-465.
- Fama, E. F. and French, K. R. (1993). Common risk factors in the returns on stocks and bonds. Journal of Financial
  Economics 33, 3-56.
- Fama, E. F. and French, K. R. (2015). A five-factor asset pricing model. Journal of Financial Economics 116, 1-22.
- Fama, E. F. and MacBeth, J. D. (1973). Risk, return, and equilibrium: empirical tests. Journal of Political
  Economy 81, 607-636.
- Gibbons, M. R., Ross, S. A. and Shanken, J. (1989). A test of the efficiency of a given portfolio. Econometrica 57,
  1121-1152.
- Jansen, S. (2020). Machine Learning for Algorithmic Trading, 2nd ed. Packt.
- French, K. R. Data library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Federal Reserve Bank of St. Louis. FRED series LTGOVTBD, GS20 and AAA."""),
]


def build(ctx: dict) -> nbf.NotebookNode:
    cells = []
    for kind, text in CELLS:
        if kind == "md":
            cells.append(nbf.v4.new_markdown_cell(render_text(text, ctx)))
        else:
            cells.append(nbf.v4.new_code_cell(text))
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def markdown_of(nb) -> list[str]:
    return [c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    nb = build(load_context(ROOT))
    if args.check:
        current = nbf.read(OUT, as_version=4) if OUT.exists() else None
        if current is None or markdown_of(current) != markdown_of(nb):
            print("out of date:", OUT.relative_to(ROOT))
            sys.exit(1)
        print("up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        nbf.write(nb, OUT)
        print(OUT.relative_to(ROOT))
