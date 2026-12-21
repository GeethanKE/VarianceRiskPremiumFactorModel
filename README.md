# ⚡ VRP Factor Model — Real-Time Tick Stream (Alpaca)

Live tick-by-tick variance risk premium model using Alpaca's free WebSocket API.

## Historical research

[Historical data, costs and SPX calibration](research/REPORT.md) · [Reproduction code](research/) · [Results](research/results/)

On 393 held-out daily intervals the next-close quintile spread fell from 3.83% annualized gross to −4.89% net at 5 bp per dollar traded. The report separates this stock portfolio from an SPX weekly option interpolation experiment on 65 held-out quotes.

## Simulation results

The [data pipeline](notebooks/01_data_pipeline.ipynb) generates 100 synthetic stocks over 300 months (January 2000 through December 2024, seed 42) and injects a decaying signal. These outputs measure recovery of that signal. They cannot establish profitability on market data.

| Experiment | Saved result |
|---|---:|
| [Fama–MacBeth](notebooks/02_fama_macbeth.ipynb), 288 periods, Newey–West HAC with 6 lags | VRP slope 0.6180, t = 4.4171 |
| [Value-weighted quintile spread](notebooks/03_portfolio_sorts.ipynb), annualized gross | 10.15% |
| Annualized net spread with 5 bp cost setting | 8.55% |
| Net Sharpe ratio | 0.6890 |
| Net maximum drawdown | −33.36% |

The t-statistic applies to the regression slope. The portfolio summary precedes a failed CAPM cell, so no CAPM alpha is reported. The live Alpaca demo below uses a high–low variance proxy, not option-implied variance.

## Walk-forward benchmark

Monthly return RMSE in basis points, lower is better. A pooled linear regression on cross-sectional VRP rank and a pooled historical mean use the same expanding training sample. The first fit uses 60 signal–return pairs per stock. Each subsequent fit adds one month. The synthetic signal reaches zero at index 233.

| Forecast sample | VRP rank | Historical mean |
|---|---:|---:|
| All 239 months (23,900 predictions) | 600.18 | 600.25 |
| First 173 months | 599.75 | 599.97 |
| Last 66 months, zero injected signal | 601.30 | 600.99 |

The overall difference is just 0.07 bp. The regression underperformed after the injected signal disappeared. This is a simulation check, with no claim of statistical significance.

### Reproduce with NumPy and pandas

    import numpy as np
    import pandas as pd
    np.random.seed(42)
    shape = (300, 100)
    iv = abs(np.random.normal(.04, .012, shape))
    rv = iv - np.random.normal(.005, .003, shape)
    x = pd.DataFrame(iv-rv).rank(axis=1, pct=True).to_numpy() - .5
    y = np.random.normal(.008, .06, shape)
    for t in range(299):
        y[t+1] += max(0, .5-.004*max(0,t-108))*x[t]*.02
    errors = []
    for t in range(60,299):
        a, b = x[:t].ravel(), y[1:t+1].ravel()
        slope = ((a-a.mean())*(b-b.mean())).mean()/a.var()
        pred = b.mean()+slope*(x[t]-a.mean())
        errors.append([((pred-y[t+1])**2).mean(), ((b.mean()-y[t+1])**2).mean()])
    for block in [errors, errors[:173], errors[173:]]:
        print(len(block), np.sqrt(np.mean(block,axis=0))*10000)

## Setup (one time)

1. Sign up free at [alpaca.markets](https://alpaca.markets) → Paper Trading → Generate API Keys
2. Open `.env` in this folder and paste your keys:

```
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
```

3. In Terminal:

```bash
pip3 install jupyterlab
jupyter lab
```

4. Open **VRP_Live_Alpaca.ipynb** → **Run → Run All Cells**

## What it does

| Cell | What happens |
|------|-------------|
| 1 | Installs `alpaca-py`, `pandas`, `numpy`, `matplotlib` |
| 2 | Loads keys from `.env`, connects to Alpaca |
| 3 | Seeds 90 days of historical bars, builds VRP functions |
| 4 | Opens WebSocket tick stream + live refreshing dashboard |

## Formula

```
VRP = IV² − RV²

IV²  = Parkinson (1980) high-low estimator — no options data needed
         IV² = mean[(ln(H/L))² / 4ln2] × 252

RV²  = rolling 21-bar realised variance from tick prices
         RV² = Σ(log return)² × 252/21
```

## Signals

| VRP | Signal |
|-----|--------|
| > +0.01 | 🟢 LONG |
| < −0.01 | 🔴 SHORT |
| between | ⚪ FLAT |

## Security

`.env` is in `.gitignore` — your keys will never be pushed to GitHub.
Never commit your keys or paste them in public.

## License
MIT
