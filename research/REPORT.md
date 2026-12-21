# Historical variance sort and SPX option pricing

**The gross spread did not survive a 5 bp trading cost.** From January 2022 through July 2023, a daily stock portfolio ranked by the gap between option-implied and trailing variance returned 3.83% annualized before costs with next-close execution. Average daily traded value was 69% of capital. The same portfolio lost 4.89% annualized after 5 bp per dollar traded. The estimated mean was imprecise even before costs.

A separate pricing experiment tests how well a Heston model interpolates a single SPX weekly option snapshot. It yields small held-out pricing errors on two nearby expiries. It supplies no evidence that the portfolio can earn a premium.

## Data and exclusions

[Download and SHA-256 checks](sources.py) · [Coverage and exact missing dates](results/coverage.json)

| Source and scope | Fields used | Coverage and handling |
| --- | --- | --- |
| [gauss314, Options IV SP500](https://huggingface.co/datasets/gauss314/options-IV-SP500), dataset card lists Apache-2.0 | Symbol, date, ATM implied volatility and 20-day historical volatility | 3,161,661 observations for 3,893 symbols on 938 sessions, 2019-10-14 to 2023-07-28. Divide quoted percentages by 100. Both values must be positive and at most 300%. |
| [EduDevCommons, S&P 500 Complete Historical Dataset](https://huggingface.co/datasets/EduDevCommons/SP-500-Complete-Historical-Dataset), dataset card lists MIT | Ticker, local trading date and Close from the first master CSV | 1,014,000 rows, 1970-01-02 to 2026-02-20. The file actually covers 98 names. Use only overlapping dates. All 93,492 closes over 954 sessions were present and positive. |
| [Cboe DataShop, VIX Index EOD Calculation Inputs](https://datashop.cboe.com/vix-index-eod-calculation-inputs), [public evaluation sample](https://datashop.cboe.com/download/sample/224) | SPXW bid, ask, strike, call/put, forward, rate and minutes remaining | One 2022-05-09 snapshot with 806 quote rows, two expiries and no missing required pricing fields. The analysis retains 324 after filtering. No source quotes are redistributed. |

Use an exact ticker and date join, with no forward fills or inferred ticker renames. Across the full overlap, 5,669 ticker-days lack an IV match, including 16 absent sessions and four unmatched names (BRK-B, LIN, META and RTX). Five additional observations fail the volatility bounds, leaving **87,818** pairs. Neither input has duplicate date/ticker keys. The evaluation window contains 36,767 usable pairs and a median 94 names per session. The inputs were downloaded for this analysis and are excluded from Git. Check the linked providers' terms before reuse.

## Held-out portfolio experiment

[Implementation](spreads.py) · [All 12 cost and delay combinations](results/spreads.csv) · [Daily returns at one session and 5 bp](results/daily.csv)

The rule is fixed, with no fitted parameters. Reserve the data from 2022-01-03 through 2023-07-28 for evaluation. Start flat at the first close. Earlier observations are used only to describe coverage. This retrospective date split is not a live forward test.

Each session, rank eligible stocks by ATM IV squared minus 20-day historical volatility squared. This is a proxy using trailing volatility. A realized future variance swap payoff would answer a different question. Hold equal weights in the highest fifth and short equal weights in the lowest fifth, rounding down and using ticker order to break ties. Each side has unit notional per unit of capital. Below 50 valid names hold cash. All 394 evaluation sessions cleared that threshold.

After a signal, wait one, two or five trading sessions to trade at the close. Apply the positions to the next close-to-close returns. Deduct one-way costs on the absolute change from marked holdings, including entry and final liquidation. There are 393 intervals including initial idle days. Annualized spread equals 252 times daily mean, Sharpe uses zero financing and sample standard deviation, and drawdown uses compounded wealth including starting capital. The t-statistic uses a Bartlett Newey–West estimate of the daily mean with five lags.

| Delay | Cost (bp) | Annual net | NW t | Sharpe | Max drawdown |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 3.83% | 0.38 | 0.28 | -10.41% |
| 1 | 5 | -4.89% | -0.48 | -0.36 | -15.16% |
| 1 | 10 | -13.62% | -1.34 | -1.00 | -22.31% |
| 1 | 25 | -39.83% | -3.93 | -2.92 | -47.86% |
| 2 | 0 | 1.67% | 0.15 | 0.12 | -13.06% |
| 2 | 5 | -7.03% | -0.64 | -0.51 | -19.13% |
| 2 | 10 | -15.73% | -1.44 | -1.14 | -25.85% |
| 2 | 25 | -41.87% | -3.83 | -3.01 | -48.83% |
| 5 | 0 | 0.50% | 0.04 | 0.04 | -17.04% |
| 5 | 5 | -8.15% | -0.71 | -0.59 | -23.29% |
| 5 | 10 | -16.80% | -1.47 | -1.21 | -30.84% |
| 5 | 25 | -42.78% | -3.68 | -3.07 | -50.45% |

The one-session, 5 bp case lost 8.68% cumulatively. Delays eroded the gross result. All three gross t-statistics were below 0.4 in magnitude. The historical universe is small and survivor-selected. Exact ticker matching loses renamed companies. Adjustment conventions for Close, the ATM option horizon and timestamp alignment were not independently audited. Borrow availability, financing, market impact and corporate actions are not separately modeled. The scenarios share dates, so their estimates are dependent.

## Heston calibration and interpolation

[Pricing and simulation](heston.py) · [Fitted parameters](results/fit.json) · [Signed and absolute error at every held-out strike](results/by_strike.csv)

For each expiry, use the supplied forward and rate with minutes divided by 525,600. Retain out-of-the-money options with strike/forward from 0.85 to 1.15, positive bid, ask at least bid and spread at most 25% of the midpoint. Sort by strike and reserve the third observation of each five, independently by expiry. The 65 held-out prices never enter the objective.

Fit 259 midpoints by bounded least squares in index points, choosing the lowest training error of three starting points. Invert the characteristic function of the normalized log-forward with 160 Gauss–Legendre nodes up to frequency 240. Doubling both settings moved held-out values by less than 0.000001 points. The fitted initial variance, reversion, long-run variance, volatility of variance and correlation are 0.11496, 10.42453, 0.08548, 1.57276 and −0.76835 respectively. Training RMSE was 0.380 points.

| Expiry | Held-out strikes | MAE (points) | RMSE (points) |
| --- | ---: | ---: | ---: |
| 2022-06-03 | 35 | 0.243 | 0.341 |
| 2022-06-10 | 30 | 0.225 | 0.360 |

This is interpolation within a single snapshot. Two short maturities do not establish long-run parameter stability or future-date pricing accuracy. Midpoint errors ignore execution costs. The fit violates the sufficient Feller condition for strictly positive variance, which makes the numerical treatment of low variance important.

## Monte Carlo cross-check

[Simulation estimates, standard errors and intervals](results/monte_carlo.csv)

Select held-out strikes nearest 97% and 103% of each forward. Use 100,000 independent paths per expiry, seeds 7701 and 7702, 256 full-truncation Euler steps and log-price updates. Reuse the paths for both strikes at a given expiry. Each 95% interval is the mean discounted payoff ±1.96 sample standard errors.

| Expiry | Option | Fourier | Monte Carlo | 95% interval |
| --- | --- | ---: | ---: | --- |
| Jun 3 | 3,880 put | 85.47 | 84.68 | 83.53–85.83 |
| Jun 3 | 4,130 call | 66.27 | 66.74 | 66.03–67.44 |
| Jun 10 | 3,880 put | 99.59 | 99.53 | 98.19–100.86 |
| Jun 10 | 4,125 call | 81.16 | 81.15 | 80.34–81.96 |

All four Fourier prices fell within the pointwise intervals. These intervals cover sampling error only. Time-step bias, calibration uncertainty and model misspecification remain.

## Reproduce

From a fresh Python 3.11 virtual environment in this directory, allow about 1 GB for the three compressed or flat inputs. The scripts read the master CSV directly from the archive. A changed source hash stops the run. An updated Cboe sample would require the matching historical snapshot.

```sh
python -m pip install -r requirements.txt
python sources.py
python -m unittest -v
python spreads.py
python heston.py
```

Two consecutive local runs produced byte-identical copies of all six result files. Nine tests cover trade timing, marked turnover, drawdown, the HAC calculation, quote filters, characteristic-function normalization, put–call parity and the constant-variance limit.
