# Do size and value stand for real risks? A replication of Fama & French (1993)

<!-- README.md is generated from README.template.md by tools/render.py. Edit the template, not README.md. -->

A replication of Fama and French (1993), "Common risk factors in the returns on stocks and bonds" (Journal of
Financial Economics 33, 3-56), done for my portfolio of paper replications.

The paper regresses the monthly returns of 25 stock portfolios, sorted on size and book-to-market, on the market, a
size factor (SMB), a value factor (HML) and two bond factors (TERM and DEF). It finds that the three stock factors
explain both how the portfolios move together and what they earn on average, where the market alone fails. I built
the factors the paper's way from Ken French's data library and FRED, rebuilt every stock-side table that free data
allows for the paper's 342 months (July 1963 to December 1991), and ran the same code on
the 416 months from 1992-01 to 2026-08.

**Start with the notebook:** [`notebooks/Fama_French_1993_Replication.ipynb`](notebooks/Fama_French_1993_Replication.ipynb).
It explains every step, what it shows and how it compares with the paper. Every number here and there is read from
`reports/results.json`; the tests fail if either document falls out of date.

Project page: https://shubhamozza.github.io/fama-french-1993-three-factor-replication/

![Three-factor slopes against the paper's](figures/fig2_slopes_vs_paper.png)

## Results in one table

| Model | Paper table | Avg R² (paper) | Avg R² (mine) | Mean \|a\| (paper) | Mean \|a\| (mine) | Slope gap, mean \|mine - paper\| | F (paper, 32 regressions) | F (mine, 25) | GRS p (mine) |
|---|---|---|---|---|---|---|---|---|---|
| TERM and DEF | Table 3 | 0.13 | 0.09 | 0.59 | 0.62 | m 0.163, d 0.732 | 2.09 | 2.18 | 0.001 |
| Market only (CAPM) | Table 4 | 0.78 | 0.79 | 0.26 | 0.25 | b 0.011 | 1.91 | 1.90 | 0.007 |
| SMB and HML | Table 5 | 0.38 | 0.39 | 0.55 | 0.50 | s 0.039, h 0.045 | 1.78 | 1.54 | 0.051 |
| Three-factor | Table 6 | 0.93 | 0.93 | 0.09 | 0.09 | b 0.016, s 0.021, h 0.016 | 1.56 | 1.33 | 0.138 |
| Five-factor | Table 7a | 0.93 | 0.93 | 0.09 | 0.10 | m 0.039, d 0.103 | 1.66 | 1.48 | 0.068 |

Slope gaps are the average absolute difference from the paper over the 25 portfolios. The paper's F-test pools 25
stock and 7 bond regressions; mine uses the 25 stock regressions, so the two are comparable in ordering, not in
level. 22 of 23 registered checks pass; the one that fails is the
SMB+HML intercepts, 0.053% a month from the paper's on average against a tolerance of
0.05%.

The paper's claims, tested on its own printed numbers, on my rebuild of its period and on the years after it (the
claims and pass rules were committed in `config.yaml` before the run):

| Claim | Paper's own numbers | 1963-1991 | 1992-2026 |
|---|---|---|---|
| SMB slopes fall from the smallest to the biggest size quintile in every BE/ME column (three-factor model) | holds | holds | holds |
| HML slopes rise from the lowest to the highest BE/ME quintile in every size row (three-factor model) | holds | holds | holds |
| Adding SMB and HML to the market raises adjusted R2 for all 25 portfolios | fails | holds | holds |
| With the three stock factors added, mean \|m\| and mean \|d\| fall below a quarter of their TERM+DEF-only values | holds | holds | holds |
| Mean \|a\| of the three-factor model is at most half that of the CAPM | holds | holds | fails |
| The intercept F-statistic is lower for the three-factor model than for the CAPM and for SMB+HML | holds | holds | holds |
| Three-factor intercepts on the five positive E/P portfolios are all within 0.1% a month of zero | holds | holds | holds |
| CAPM intercepts on the positive E/P portfolios rise from the lowest to the highest E/P quintile | holds | holds | fails |
| SMB and HML have January dummies with t above 2 | holds | holds | fails |

On the paper's own numbers claim c3 fails by a tie: the Big-2 portfolio prints 0.92 in both Table 4 and Table 6.

## The paper's period and after it

| Period | Months | RM-RF mean (t) | SMB mean (t) | HML mean (t) | Mean \|a\| CAPM | Mean \|a\| 3F | Avg R² 3F | GRS p CAPM | GRS p 3F |
|---|---|---|---|---|---|---|---|---|---|
| 1963-1991 | 342 | 0.42 (1.7) | 0.26 (1.7) | 0.38 (2.7) | 0.25 | 0.09 | 0.93 | 0.007 | 0.138 |
| 1992-2026 | 416 | 0.77 (3.7) | 0.06 (0.4) | 0.23 (1.4) | 0.16 | 0.12 | 0.90 | 0.000 | 0.000 |

The three factors still describe risk after 1991: they explain
90% of monthly variation and the slope patterns hold. They
no longer explain average returns: SMB averaged 0.06% a month,
the January seasonal in SMB and HML vanished, and the GRS test rejects the three-factor model as firmly as the CAPM.
Small growth stocks are the worst-priced portfolio in both periods
(-0.39% a month before 1992, -0.57% after).

![Intercepts after 1991](figures/fig_intercepts_after.png)

## Three-factor intercepts, 1963-1991 (each cell: mine (paper), % per month)

| Size | Low | 2 | 3 | 4 | High |
|---|---|---|---|---|---|
| Small | -0.39 (-0.34) | -0.11 (-0.12) | -0.07 (-0.05) | +0.04 (+0.01) | +0.04 (+0.00) |
| 2 | -0.16 (-0.11) | -0.05 (-0.01) | +0.11 (+0.08) | +0.12 (+0.03) | +0.04 (+0.02) |
| 3 | -0.06 (-0.11) | +0.03 (+0.04) | +0.00 (-0.04) | +0.10 (+0.05) | +0.04 (+0.05) |
| 4 | +0.10 (+0.09) | -0.17 (-0.22) | -0.02 (-0.08) | +0.08 (+0.03) | +0.02 (+0.13) |
| Big | +0.17 (+0.21) | -0.05 (-0.05) | -0.07 (-0.13) | -0.08 (-0.05) | -0.19 (-0.16) |

## What matched and what did not

- Matched: the factor rebuild (my SMB and HML correlate with French's at
  1.00000), Table 2's stock factors, the slopes and R² of Tables 4, 5 and
  6, the intercept pattern and F-test ordering of Table 9, the January factor seasonals of Table 10 and the E/P and
  D/P results of Table 11.
- Approximate: everything that uses TERM and DEF (Tables 3 and 7a). The paper's Ibbotson bond returns are not free,
  so I priced a 20-year bond off FRED yields. My DEF slopes in Table 3 are about a third
  of the paper's, but the paper's Table 7a finding, that the bond slopes collapse once the stock factors are in,
  holds (mean |m| 0.06 against the paper's 0.06).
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
the CRSP vintage of each file (this run: 202608).

## Data

- Ken French's data library (Dartmouth): the 25 size-BE/ME portfolios with firm counts, average sizes and BE/ME;
  the six 2x3 portfolios; the Fama/French factors (for RF and the published SMB and HML); portfolios formed on E/P
  and D/P.
- FRED: long-term government bond yield (LTGOVTBD to June 2000, then GS20) and Moody's Aaa corporate yield.
- The files are downloaded into `data/`, which is not committed. The paper's PDF is not in the repo.

## Limitations

- TERM and DEF are approximations from monthly-average yields, so they are smoother than real bond returns (lag-1
  autocorrelation 0.33 for my LTG against the paper's
  0.05).
- French's portfolios are rebuilt from today's CRSP and Compustat, so they hold more firms than the paper's and
  differ in the second decimal.
- The F-test covers 25 regressions, not the paper's 32.

## Links

- Paper: https://doi.org/10.1016/0304-405X(93)90023-5
- Ken French's data library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Portfolio: https://shubhamozza.github.io/shubhamoza.github.io/
