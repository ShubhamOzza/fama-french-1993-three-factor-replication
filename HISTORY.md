# Research log

I kept this log while working on the replication. Each entry matches one commit, so the commit history and this file tell the same story.

## 1. Starting point

The repo already held an October 2026 version: one notebook that rebuilt Tables 2, 6 and 9 (CAPM, SMB+HML and three-factor intercepts) from Ken French's data library, added the Gibbons, Ross and Shanken test, and ran the three-factor model on 1992 to 2026. It matched the paper closely, and it found one real fix: the paper's market return covers only the stocks in the 25 portfolios, so I rebuilt it from the portfolios' market values instead of using French's all-CRSP market.

That version covered less than half of the paper. Table 1, the market-only and SMB+HML regressions (Tables 4 and 5), everything with the bond factors TERM and DEF (Tables 3 and 7a and the first intercept panel of Table 9), the F-test of Table 9c, the January seasonals (Table 10) and the E/P and D/P portfolios (Table 11) were missing. SMB and HML were French's published series, not built. There were no tests, and every number in the text was typed by hand.

I read the paper again end to end, wrote down what has to be rebuilt (docs/proposal.md) and typed every number to compare against into paper/targets.json with its page and table. My copy is a scan whose OCR text is unusable for numbers, so I read each table from page images at 150 dpi and checked the October targets against them. They were all right.

Two decisions from the reading:

- TERM and DEF come from Ibbotson bond returns, which are not free. FRED has the yields, so I will approximate the returns by repricing a 20-year bond each month. The paper's Table 2 gives the mean and standard deviation of the real series, which tells me how good the approximation is.
- The paper's F-test (Table 9c) pools 25 stock and 7 bond regressions. Without the bond portfolios I can only run it on the 25 stock regressions, so its values are context, not targets.

The old notebook moved to notebooks/_october_version.ipynb so its numbers can be compared with the new code. The tutor notes and LinkedIn draft stay local.

## 2. Pre-registration

Before computing anything new I wrote every setting into config.yaml and committed it on its own: the sample (July 1963 to December 1991, 342 months), how RM, SMB, HML, TERM and DEF are built, the five regression models, the bootstrap for the F-test, a tolerance for each table and nine of the paper's claims to test on both periods. Tables 2, 6 and 9 and the GRS test had already been run in October, so the file says their tolerances were set after seeing them. Everything else was registered blind.

## 3. The package and its tests

I split the work into a package, src/ff93, with one module per stage: data.py (French and FRED downloads, cached in data/ and not committed), factors.py (RM from the 25 portfolios' market values, SMB and HML from the six 2x3 portfolios, LTG and CB from yields), regress.py (OLS with the paper's adjusted R², the Table 9c F-statistic and its bootstrap, the GRS test, the January dummy regression) and replicate.py, which builds each table and sets it next to the paper's numbers.

Two pieces needed care:

- The bond return. FRED gives yields, not returns. Each month I price a 20-year bond with last month's yield as its coupon (so it starts at par) at this month's yield and one month less to maturity, and add a month of coupon. A unit test checks that the return is the coupon when the yield does not move, and another that a one-point rise in yields costs about 10%.
- The F-test. Table 9c's formula and the GRS statistic look different, but they are the same quadratic form in the intercepts once the factor covariance is written out. A test checks they agree to within 1% on synthetic data; the only difference is dividing the factor covariance by T or T-1.

Tests use synthetic data only to check formulas: OLS against statsmodels, the SMB and HML formulas, the market weights, the bond return, the bootstrap under the null, and that every 5x5 target grid in paper/targets.json is complete.

Code: src/ff93/*.py, tests/test_ff93.py.

## 4. The full run

One command, python -m ff93.run_all, downloads the data, builds the factors, runs every table on both periods with 10,000 bootstrap draws per model, and writes reports/results.json and the figures. It takes about 20 seconds.

What I saw first:

- The rebuilt SMB and HML correlate with French's published series at 0.99999 and never differ by more than half a basis point a month, so the six-portfolio formulas are right and the published factors are still built the 1993 way.
- 22 of the 23 registered checks pass. The one that fails is the SMB+HML intercepts: their average gap to the paper is 0.053% a month against a tolerance of 0.05%. The slopes and R² of the same regressions pass easily.
- All nine claims hold on 1963 to 1991. After 1991 six hold. The three that fail are the CAPM's E/P pattern, the January seasonals in SMB and HML, and the three-factor intercepts being less than half the CAPM's. The last is the most important, and the notebook spends a section on it.
- The bond approximation is good for LTG and CB levels and volatility but shows lag-1 autocorrelation of about 0.3 against the paper's 0.05. FRED's yields are monthly averages, not month-end values, and averaging smooths the series. DEF is the weakest part: its slopes in the TERM+DEF regression come out at about a third of the paper's.
- Scoring the claims on the paper's own printed numbers found a mistake in my registration. Claim c3 says adding SMB and HML raises R² for all 25 portfolios, but the paper prints 0.92 for the Big-2 portfolio in both Table 4 and Table 6, so on its own numbers the claim fails by a tie at two decimals. My computed R² rises in all 25. I keep c3 as registered and report both.

The October figures moved to the local archive; the new ones are in figures/.

## 5. The write-up

The notebook (notebooks/Fama_French_1993_Replication.ipynb) follows the paper's order: data, the factor rebuild, design choices, then Tables 1 to 11, the years after the paper and a re-evaluation. Every regression runs live in the notebook from the downloaded data; only the bootstrap draws are read from results.json. Each step has a cell before it that says what it does and why, and a cell after it that reads the result against the paper. Every number in those cells, in the README and on the project page is a token filled from results.json, targets.json or config.yaml, and two tests fail if any document falls out of date.

Fact-checking the text against the paper turned up three things I fixed: my section references were wrong (the regressions are Section 4, the intercepts Section 5 and the January and E/P checks Section 6, not the subsections I first wrote), a "paper flags this cell" sentence I could not find in the paper became a statement about its numbers, and pipe characters in claim text broke two markdown tables until the renderer escaped them. I ran the humanizer pass and the deliverable linter on every prose file; the linter's remaining hits are minus signs in formulas and command-line flags.

## 6. Portfolio card

tools/make_card.py writes reports/card.json for the portfolio site. Its text is rendered from results.json and its thumbnail is drawn from the 25 CAPM and three-factor intercepts of 1963 to 1991, so the card has no typed numbers.
