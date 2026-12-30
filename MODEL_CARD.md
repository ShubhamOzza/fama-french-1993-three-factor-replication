# Model card: the Fama and French three-factor model

This card describes the model in this repository, what it was tested on, and where it should not be trusted. The numbers behind each statement are in `README.md` and the notebook.

## What it is

A linear time-series model of monthly excess stock returns, following Fama and French (1993). Each portfolio's return over the one-month bill rate is regressed on the market's excess return (RM-RF), a size factor (SMB, small minus big) and a value factor (HML, high minus low book-to-market), with the paper's two bond factors (TERM and DEF) as an extension. The factors are built from Ken French's portfolios with the paper's formulas, and the bond factors are approximated from FRED yields. The model has no tuned parameters: every slope is an OLS estimate on the stated sample.

## Intended use

- Teaching and research: seeing how size and value exposures explain the movements and average returns of diversified stock portfolios.
- Performance attribution: splitting a portfolio's return into market, size and value exposures plus an intercept (alpha).
- A baseline for newer factor models (momentum, profitability, investment).

## Out of scope

- Forecasting returns. The model explains returns with factors measured in the same month; it does not predict next month's returns.
- Treating the intercepts as alpha after 1991 without further work. Out of sample the three-factor model is rejected on the 25 portfolios, and small growth stocks have a large negative intercept.
- Individual stocks. The model was tested on diversified portfolios, where idiosyncratic noise is small.
- Any claim about bond portfolios: they were not tested here.

## Data

Ken French's data library (built from CRSP and Compustat) and FRED yields, July 1963 to the last month of French's file. No synthetic data is used for any result; synthetic samples appear only in unit tests of the formulas.

## Evaluation

Slopes, adjusted R² and intercepts compared with the paper's Tables 3 to 11, the paper's F-test on the intercepts with a 10,000-draw bootstrap, the Gibbons, Ross and Shanken test, and nine of the paper's claims scored on the paper's period and on 1992 onwards. The settings and pass rules were committed in `config.yaml` before the run.

## Limitations

- The bond factors are yield-based approximations, smoother than real bond returns; the DEF slopes on their own are about a third of the paper's.
- French's data are revised every year, so results move slightly with each download.
- Classical OLS standard errors, as in the paper; they ignore the small autocorrelation in SMB and HML.
