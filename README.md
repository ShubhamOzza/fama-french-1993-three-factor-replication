# Fama-French three factors: replicating Fama & French (1993)

A replication of Eugene Fama and Kenneth French, *Common Risk Factors in the Returns on Stocks and Bonds* (Journal of Financial Economics, 1993), on the stock side, followed by an out-of-sample test from 1992 to 2026.

Everything is in one notebook: [`Fama_French_1993_Replication.ipynb`](Fama_French_1993_Replication.ipynb).

## What was replicated (July 1963 – December 1991, 342 months)

| Paper | Result here |
|---|---|
| Table 2: factor means (RM−RF, SMB, HML) | 0.42 / 0.26 / 0.38% a month vs 0.43 / 0.27 / 0.40 |
| Table 2: 25 portfolio average excess returns | mean absolute gap 0.04% a month, correlation 0.98 |
| Table 6: slopes b, s, h (75 numbers) | mean absolute gap 0.02 for each; correlation 0.97–1.00 |
| Table 6: R² | within 0.01 on average |
| Tables 9a–9b: intercepts (CAPM, SMB+HML, three-factor) | mean absolute intercept 0.25 / 0.51 / 0.09 vs 0.26 / 0.55 / 0.09 |
| Text: three-factor intercepts within 0.1% of zero | 17 of 25 (paper: 16) |

The paper's market return covers only the stocks in its 25 portfolios. Rebuilding it that way from French's firm counts and average sizes (instead of using French's all-CRSP market factor) halves the gap in the size slopes. Both versions are shown in the notebook.

![Table 6 slopes](figures/table6_scatter.png)

## Beyond the paper

- **GRS joint test of the 25 intercepts, 1963–1991.** The CAPM is rejected (p = 0.007); the three-factor model isn't (p = 0.14).
- **Out of sample, January 1992 – August 2026 (416 months).**
  - The three factors still explain about 90% of the portfolios' monthly variation.
  - The GRS test now rejects the three-factor model too, led by small growth stocks (−0.57% a month).
  - The size premium has averaged 0.06% a month and the value premium 0.23% (t = 1.40).

![Intercepts](figures/intercepts_1963_1991.png)

## Data

Kenneth French's data library: monthly Fama/French factors and the 25 portfolios formed on size and book-to-market (value-weighted returns, number of firms, average firm size). The results above use the files built from the **August 2026 CRSP database**. The notebook downloads the files on first run and keeps them in `data/`. French rebuilds his files each year from revised CRSP and Compustat data, so a later download can move results in the second decimal place.

The paper's bond factors (TERM, DEF) and bond portfolios aren't included: they need Ibbotson bond indices, which aren't free.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Fama_French_1993_Replication.ipynb
```

## References

- Fama, E. and French, K. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1), 3–56.
- Gibbons, M., Ross, S. and Shanken, J. (1989). A test of the efficiency of a given portfolio. *Econometrica*, 57(5), 1121–1152.
- Kenneth R. French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
