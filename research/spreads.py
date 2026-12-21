"""A fixed, untrained daily IV² minus trailing variance sort on held-out dates."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from sources import verified

START = "2022-01-03"
END = "2023-07-28"


def read(root):
    with (
        ZipFile(verified(root, "equities.zip")) as z,
        z.open("sp500_comprehensive/sp500_master_50years.csv") as f,
    ):
        prices = pd.read_csv(f, usecols=["Date", "Ticker", "Close"])
    prices["Date"] = prices.Date.str.slice(0, 10)
    iv = pd.read_csv(
        verified(root, "data_IV_USA.csv"), usecols=["symbol", "date", "ATM_IV", "hv_20"]
    )
    if (
        prices.duplicated(["Date", "Ticker"]).any()
        or iv.duplicated(["date", "symbol"]).any()
    ):
        raise ValueError("duplicate keys")
    period = prices[prices.Date.between(iv.date.min(), iv.date.max())]
    close = period.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    if not np.isfinite(close).all().all() or (close <= 0).any().any():
        raise ValueError("incomplete or invalid price panel")
    panel = iv[iv.symbol.isin(close.columns)].copy()
    valid = panel.ATM_IV.between(0, 300, inclusive="right") & panel.hv_20.between(
        0, 300, inclusive="right"
    )
    panel["signal"] = ((panel.ATM_IV / 100) ** 2 - (panel.hv_20 / 100) ** 2).where(
        valid
    )
    signals = panel.pivot(index="date", columns="symbol", values="signal").reindex_like(
        close
    )
    info = {
        "equity_rows": len(prices),
        "equity_dates": [prices.Date.min(), prices.Date.max()],
        "equity_names": len(close.columns),
        "equity_sessions_in_overlap": len(close),
        "equity_missing_in_overlap": int(close.isna().sum().sum()),
        "option_rows": len(iv),
        "option_dates": [iv.date.min(), iv.date.max()],
        "option_names": iv.symbol.nunique(),
        "option_sessions": iv.date.nunique(),
        "no_iv_dates": sorted(set(close.index) - set(iv.date)),
        "no_iv_symbols": sorted(set(close.columns) - set(panel.symbol)),
        "expected_pairs": close.size,
        "missing_iv_pairs": close.size - len(panel),
        "invalid_iv_or_hv_pairs": int((~valid).sum()),
        "usable_pairs": int(signals.notna().sum().sum()),
        "usable_pairs_holdout": int(signals.loc[START:END].notna().sum().sum()),
    }
    return close.loc[START:END], signals.loc[START:END], info


def weights(signal):
    # Require at least ten names per tail. The ticker order breaks rank ties.
    n = signal.notna().sum(axis=1)
    k = (n // 5).where(n >= 50)
    rank = signal.rank(axis=1, method="first")
    long = rank.gt(n - k, axis=0)
    short = rank.le(k, axis=0)
    return (long.astype(float) - short.astype(float)).div(k, axis=0).fillna(0)


def returns(close, target, lag, bp):
    # Equal capital in each tail at entry. Rebalance against marked positions.
    if lag < 1:
        raise ValueError("a close-derived signal needs a later execution close")
    goal = target.shift(lag, fill_value=0).to_numpy()
    changes = close.pct_change(fill_method=None).to_numpy()[1:]
    held = np.zeros(goal.shape[1])
    rows = []
    for i, r in enumerate(changes):
        traded = np.abs(goal[i] - held).sum()
        gross = goal[i] @ r
        marked = goal[i] * (1 + r)
        if i == len(changes) - 1:
            traded += np.abs(marked).sum()
        net = gross - traded * bp / 10000
        if net <= -1:
            raise ValueError("nonpositive NAV")
        held = marked / (1 + net)
        rows.append((gross, traded, net))
    return pd.DataFrame(
        rows, index=close.index[1:], columns=["gross", "turnover", "net"]
    )


def nw_t(x, lags=5):
    values = np.asarray(x, float)
    z = values - values.mean()
    n = len(z)
    lrv = z @ z / n
    for j in range(1, min(lags + 1, n)):
        lrv += 2 * (1 - j / (lags + 1)) * (z[j:] @ z[:-j]) / n
    return values.mean() / np.sqrt(lrv / n) if lrv > 0 else np.nan


def summary(r):
    x = r.net.to_numpy()
    wealth = np.r_[1.0, np.cumprod(1 + x)]
    return {
        "days": len(x),
        "annual_gross": 252 * r.gross.mean(),
        "mean_daily_traded": r.turnover.mean(),
        "annual_net": 252 * x.mean(),
        "nw_t": nw_t(x),
        "sharpe": np.sqrt(252) * x.mean() / x.std(ddof=1),
        "max_drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
        "cumulative_net": wealth[-1] - 1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, nargs="?", default=Path("inputs"))
    root = parser.parse_args().data
    close, signal, info = read(root)
    w = weights(signal)
    info["holdout_sessions"] = len(close)
    info["holdout_signal_days"] = int((w.abs().sum(axis=1) > 0).sum())
    info["usable_names_median"] = float(signal.notna().sum(axis=1).median())
    path = Path("results")
    path.mkdir(exist_ok=True)
    (path / "coverage.json").write_text(json.dumps(info, indent=2) + "\n")
    summary_rows = []
    for delay in [1, 2, 5]:
        for cost in [0, 5, 10, 25]:
            pnl = returns(close, w, delay, cost)
            summary_rows.append({"delay": delay, "bp": cost, **summary(pnl)})
            if (delay, cost) == (1, 5):
                pnl.to_csv(path / "daily.csv", float_format="%.12g")
    table = pd.DataFrame(summary_rows)
    table.to_csv(path / "spreads.csv", index=False, float_format="%.10g")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
