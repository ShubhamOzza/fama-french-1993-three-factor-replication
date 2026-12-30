# Proposal: rebuilding Fama and French (1993) in full

Paper: Fama, E. F. and French, K. R. (1993), "Common risk factors in the returns on stocks and bonds", Journal of Financial Economics 33, 3-56. My copy is the journal scan in my Finance with R course folder.

## What the paper is about

By 1992 the CAPM had a problem. Fama and French (1992) had shown that two simple firm characteristics, size and the ratio of book equity to market equity (BE/ME), explain the cross-section of average stock returns and the market beta adds almost nothing. That paper used cross-section regressions on individual stocks. It left open whether size and BE/ME stand in for real risks that move many stocks together.

The 1993 paper answers that with time-series regressions. It builds two mimicking portfolios from six portfolios sorted on size and BE/ME: SMB (small minus big) and HML (high minus low BE/ME). It also uses three market-wide returns: the excess market return RM-RF, a term premium TERM (long government bonds minus bills) and a default premium DEF (corporate minus government bonds). Then it regresses the monthly excess returns of 25 stock portfolios, sorted on size and BE/ME, on these factors, one model at a time:

- TERM and DEF alone (Table 3)
- the market alone, the CAPM (Table 4)
- SMB and HML alone (Table 5)
- all three stock factors (Table 6)
- all five factors (Table 7a)

Two tests run through every table. Slopes and R² show whether a factor captures shared variation in returns. Intercepts show whether it explains average returns: if the factors price the portfolios, every intercept should be zero (Table 9, with an F-test in 9c). The paper ends with checks on January seasonals (Table 10) and on portfolios formed on earnings/price and dividend/price (Table 11), which the factors were not built from.

## Why I am rebuilding it

I replicated Tables 2, 6 and 9 in October 2026 from Ken French's data library, and they matched closely. That version left out more than half of the paper: the size and BE/ME profile of the portfolios (Table 1), the one-factor and two-factor regressions that show why all three factors are needed (Tables 4 and 5), the bond factors (Tables 3 and 7a), the January seasonals (Table 10) and the E/P and D/P portfolios (Table 11). It also used French's published SMB and HML instead of building them. This time every table I can build from free data goes into a package with tests, and the numbers in the text come from one results file.

## What I plan to do

1. Data. Download from French's library the 25 size-BE/ME portfolios (returns, firm counts, average size, BE/ME), the six 2x3 portfolios, the factor file (RF and the published factors) and the E/P and D/P sorted portfolios. Download long-term government, Aaa corporate yields and the T-bill rate from FRED.
2. Build the factors the paper's way. RM is the value-weighted return on the 25 portfolios, weighted by each portfolio's total market value at the start of the month. SMB and HML come from the six 2x3 portfolios with the paper's formulas (Table 9c note, p.39). French's published SMB and HML serve as a check.
3. Table 1: average firm size, BE/ME, share of market value and number of firms for the 25 portfolios, 1963-1991.
4. Table 2: means, standard deviations, t-statistics, autocorrelations and correlations of the factors, and the means and standard deviations of the 25 portfolios.
5. Tables 3 to 7a: the five regressions above for the 25 portfolios, with slopes, t-statistics and adjusted R².
6. Table 9: intercepts and t-statistics of all five regressions, and the Table 9c F-statistic on the 25 stock regressions with its bootstrap, plus the Gibbons, Ross and Shanken (1989) test.
7. Table 10: January dummies on the factors, on the 25 portfolios and on their three-factor residuals.
8. Table 11: CAPM and three-factor regressions on the six E/P and six D/P portfolios.
9. Out of sample: the same regressions on January 1992 to the last month of French's file.

Pseudo code for the core step:

```
for each model in [TERM+DEF, CAPM, SMB+HML, three-factor, five-factor]:
    X = factor returns for the model, July 1963 to December 1991 (342 months)
    for each of the 25 portfolios p:
        y = R_p - RF
        OLS of y on [1, X] -> a, slopes, t-statistics, adjusted R^2, residuals
    F = a' S^-1 a (N - K - L + 1) / (L (N - K) w11)      # Table 9c, S = residual covariance
    bootstrap the F under a = 0 by resampling months with replacement
compare every slope, R^2 and intercept with the paper's table
```

## Problems I expect

- TERM and DEF need Ibbotson's long-term government and corporate bond returns, which are not free. I will approximate them from FRED yields by pricing a 20-year par bond each month at last month's yield and this month's yield. That is a model of a bond return, not a measured one, so Tables 3 and 7a are a check of the paper's argument, not a cell-by-cell replication. I will compare my LTG and CB means and standard deviations with the paper's Table 2 to see how close the approximation is.
- The seven bond portfolios (Tables 3, 7b and 8 for bonds) are Ibbotson and Moody's indexes that are not free. I leave out the bond side and the Table 9c bond regressions. The F-test runs on 25 regressions instead of 32.
- French rebuilds his library every year from the current CRSP and Compustat files, so the portfolios will not match the paper's to the cent. October showed gaps of a few hundredths in means and slopes.
- Table 1's E/P and D/P rows and the paper's split-sample tests need firm-level data. I leave them out.
- Tables 2, 6 and 9 were already run in October, so their tolerances are set after seeing results. I will say that in the pre-registration. Tables 1, 3, 4, 5, 7a, 10 and 11 and the factor rebuild are new, and their tolerances are set before I run them.
