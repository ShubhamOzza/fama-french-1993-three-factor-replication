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
