# Do size and value stand for real risks? A replication of Fama & French (1993)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Fama and French (1993), "Common risk factors in the returns on stocks and bonds" (Journal of
Financial Economics 33, 3-56), done for my portfolio of paper replications.

The paper regresses the monthly returns of 25 stock portfolios, sorted on size and book-to-market, on the market, a
size factor (SMB), a value factor (HML) and two bond factors (TERM and DEF). It finds that the three stock factors
explain both how the portfolios move together and what they earn on average, where the market alone fails. I built
the factors the paper's way from Ken French's data library and FRED, rebuilt every stock-side table that free data
allows for the paper's {{results.prose.months_paper}} months (July 1963 to December 1991), and ran the same code on
the {{results.prose.months_oos}} months from {{results.prose.oos_start}} to {{results.prose.oos_end}}.

**Start with the notebook:** [`notebooks/Fama_French_1993_Replication.ipynb`](notebooks/Fama_French_1993_Replication.ipynb).
It explains every step, what it shows and how it compares with the paper. Every number here and there is read from
`reports/results.json`; the tests fail if either document falls out of date.

Project page: https://shubhamozza.github.io/fama-french-1993-three-factor-replication/

![Three-factor slopes against the paper's](figures/fig2_slopes_vs_paper.png)

## Results in one table

{{table:models}}

Slope gaps are the average absolute difference from the paper over the 25 portfolios. The paper's F-test pools 25
stock and 7 bond regressions; mine uses the 25 stock regressions, so the two are comparable in ordering, not in
level. {{results.prose.checks_pass}} of {{results.prose.checks_n}} registered checks pass; the one that fails is the
SMB+HML intercepts, {{results.prose.smb_hml_a_gap:.3f}}% a month from the paper's on average against a tolerance of
{{config.tolerance.intercept_abs_avg}}%.

The paper's claims, tested on its own printed numbers, on my rebuild of its period and on the years after it (the
claims and pass rules were committed in `config.yaml` before the run):

{{table:claims}}

On the paper's own numbers claim c3 fails by a tie: the Big-2 portfolio prints 0.92 in both Table 4 and Table 6.

## The paper's period and after it

{{table:periods}}

The three factors still describe risk after 1991: they explain
{{results.out_of_sample.regressions.three_factor.mean_R2:.0%}} of monthly variation and the slope patterns hold. They
no longer explain average returns: SMB averaged {{results.out_of_sample.table2.explanatory.SMB.mean:.2f}}% a month,
the January seasonal in SMB and HML vanished, and the GRS test rejects the three-factor model as firmly as the CAPM.
Small growth stocks are the worst-priced portfolio in both periods
({{results.prose.small_growth_a3:+.2f}}% a month before 1992, {{results.prose.small_growth_a3_oos:+.2f}}% after).

![Intercepts after 1991](figures/fig_intercepts_after.png)

## Three-factor intercepts, 1963-1991 (each cell: mine (paper), % per month)

{{table:a_three_factor}}

## What matched and what did not

- Matched: the factor rebuild (my SMB and HML correlate with French's at
  {{results.paper_period.factor_rebuild.smb_corr:.5f}}), Table 2's stock factors, the slopes and R² of Tables 4, 5 and
  6, the intercept pattern and F-test ordering of Table 9, the January factor seasonals of Table 10 and the E/P and
  D/P results of Table 11.
- Approximate: everything that uses TERM and DEF (Tables 3 and 7a). The paper's Ibbotson bond returns are not free,
  so I priced a {{config.bonds.maturity_years}}-year bond off FRED yields. My DEF slopes in Table 3 are about a third
  of the paper's, but the paper's Table 7a finding, that the bond slopes collapse once the stock factors are in,
  holds (mean |m| {{results.prose.f5_mean_abs_m:.2f}} against the paper's {{results.prose.f5_mean_abs_m_paper:.2f}}).
- Not replicated: the seven bond portfolios, Table 1's E/P and D/P rows and the split-sample tests, which need data
  that is not free.

Changes after pre-registration: none to the design or tolerances. Scoring the claims on the paper's own numbers was
added afterwards, as a check on my reading of the tables.

## What is in the repo

| Path | What it is |
|---|---|
| `notebooks/Fama_French_1993_Replication.ipynb` | the write-up, executed, in the paper's order |
| `src/ff93/` | the package: `data` (French and FRED), `factors` (RM, SMB, HML, bond returns), `regress` (OLS, the Table 9c F-test, bootstrap, GRS, January dummies), `replicate` (tables next to the paper), `figures`, `run_all` |
| `config.yaml` | every setting, tolerance and claim, committed before the new results |
| `paper/targets.json` | the paper's numbers with table and page |
| `reports/results.json` | every result the run produced |
| `figures/` | every chart, made by `ff93.figures` |
| `docs/proposal.md`, `HISTORY.md`, `MODEL_CARD.md` | the plan, the research log, the model's scope |
| `tests/` | OLS, the F-test, the bootstrap, factor formulas, bond returns, targets, README and notebook sync |
| `tools/render.py`, `tools/make_notebook.py` | build README, project page and notebook text from `results.json` |

## How to run it

```
pip install -r requirements.txt
cd src
python -m ff93.run_all            # downloads the data once, then about 20 seconds
cd ..
python tools/render.py && python tools/make_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/Fama_French_1993_Replication.ipynb
pytest
```

No login or GPU is needed. The bootstrap seed is in `config.yaml`, so the run repeats exactly. French updates his
files every year, so a later download will move the numbers in the second or third decimal; `results.json` records
the CRSP vintage of each file (this run: {{results.prose.crsp_vintage}}).

## Data

- Ken French's data library (Dartmouth): the 25 size-BE/ME portfolios with firm counts, average sizes and BE/ME;
  the six 2x3 portfolios; the Fama/French factors (for RF and the published SMB and HML); portfolios formed on E/P
  and D/P.
- FRED: long-term government bond yield (LTGOVTBD to June 2000, then GS20) and Moody's Aaa corporate yield.
- The files are downloaded into `data/`, which is not committed. The paper's PDF is not in the repo.

## Limitations

- TERM and DEF are approximations from monthly-average yields, so they are smoother than real bond returns (lag-1
  autocorrelation {{results.paper_period.table2.explanatory.LTG.ac1:.2f}} for my LTG against the paper's
  {{targets.table2.explanatory.LTG.ac1:.2f}}).
- French's portfolios are rebuilt from today's CRSP and Compustat, so they hold more firms than the paper's and
  differ in the second decimal.
- The F-test covers 25 regressions, not the paper's 32.

## Links

- Paper: https://doi.org/{{config.paper.doi}}
- Ken French's data library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/
