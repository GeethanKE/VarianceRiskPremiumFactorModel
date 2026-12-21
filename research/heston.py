"""Fit a Heston cross-section on Cboe's two SPXW samples, holding out strikes."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import roots_legendre

from sources import verified

SEED = 7701
PATHS = 100_000
STEPS = 256


def characteristic(u, time, params):
    """Characteristic function of log(S_T/F_T), normalized to unit forward."""
    v0, kappa, theta, sigma, rho = params
    b = kappa - rho * sigma * 1j * u
    d = np.sqrt(b**2 + sigma**2 * (u**2 + 1j * u))
    g = (b - d) / (b + d)
    decay = np.exp(-d * time)
    c = (
        kappa
        * theta
        / sigma**2
        * ((b - d) * time - 2 * (np.log1p(-g * decay) - np.log1p(-g)))
    )
    dv = (b - d) / sigma**2 * (1 - decay) / (1 - g * decay)
    return np.exp(c + dv * v0)


@lru_cache
def quadrature(n, upper):
    x, w = roots_legendre(n)
    return (x + 1) * upper / 2, w * upper / 2


def prices(strikes, calls, forward, time, rate, params, n=160, upper=240):
    """Fourier inversion for discounted calls, then puts via parity."""
    u, w = quadrature(n, upper)
    phase = np.exp(-1j * np.outer(np.log(strikes / forward), u)) / (1j * u)

    def probability(shift):
        integral = (
            phase * (w * characteristic(u - shift * 1j, time, params))
        ).real.sum(axis=1)
        return 0.5 + integral / np.pi

    call = forward * probability(1) - strikes * probability(0)
    return np.exp(-rate * time) * np.where(calls, call, call + strikes - forward)


def select(raw):
    if (
        raw[["bid", "ask", "strike", "forward_price", "irate", "min_to_expire"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("missing pricing input")
    ratio = raw.strike / raw.forward_price
    mid = (raw.ask + raw.bid) / 2
    keep = (
        (raw.root == "SPXW")
        & ratio.between(0.85, 1.15)
        & (raw.ask >= raw.bid)
        & (raw.bid > 0)
        & (raw.ask - raw.bid <= mid * 0.25)
        & (raw.call_put_flag == np.where(ratio >= 1, "C", "P"))
    )
    q = raw.loc[keep].copy().sort_values(["expr_date", "strike"])
    q["mid"] = mid[keep]
    if q.duplicated(["expr_date", "strike"]).any():
        raise ValueError("duplicate quote")
    q["held_out"] = q.groupby("expr_date").cumcount() % 5 == 2
    return q


def inputs(frame):
    if len(frame[["forward_price", "min_to_expire", "irate"]].drop_duplicates()) != 1:
        raise ValueError("ambiguous term")
    row = frame.iloc[0]
    return (
        frame.strike.to_numpy(),
        (frame.call_put_flag == "C").to_numpy(),
        row.forward_price,
        row.min_to_expire / (365 * 1440),
        row.irate,
    )


def fit(train):
    terms = [(inputs(g), g.mid.to_numpy()) for _, g in train.groupby("expr_date")]

    def error(p):
        return np.concatenate([prices(*args, p) - mid for args, mid in terms])

    starts = [
        [0.10, 2, 0.06, 0.8, -0.65],
        [0.14, 5, 0.10, 1.5, -0.4],
        [0.08, 1, 0.04, 0.4, -0.85],
    ]
    bounds = ([0.002, 0.1, 0.002, 0.05, -0.99], [0.6, 15, 0.6, 3.0, -0.01])
    fits = [
        least_squares(error, x, bounds=bounds, max_nfev=500, ftol=1e-11) for x in starts
    ]
    best = min((f for f in fits if f.success), key=lambda f: f.cost)
    return best.x, np.sqrt(np.mean(best.fun**2))


def simulate(args, params, seed):
    """Full truncation Euler with log-price updates, independent paths."""
    strikes, calls, forward, time, rate = args
    v0, kappa, theta, sigma, rho = params
    dt = time / STEPS
    rng = np.random.default_rng(seed)
    x = np.zeros(PATHS)
    v = np.full(PATHS, v0)
    for _ in range(STEPS):
        zv, independent = rng.standard_normal((2, PATHS))
        zp = rho * zv + np.sqrt(1 - rho**2) * independent
        vp = np.maximum(v, 0)
        vol = np.sqrt(vp * dt)
        x += -0.5 * vp * dt + vol * zp
        v += kappa * (theta - vp) * dt + sigma * vol * zv
    terminal = forward * np.exp(x)
    payoff = np.maximum(
        np.where(calls, 1, -1) * (terminal[:, None] - strikes), 0
    ) * np.exp(-rate * time)
    return payoff.mean(axis=0), payoff.std(axis=0, ddof=1) / np.sqrt(PATHS)


def run(root):
    raw = pd.read_csv(verified(root, "vix_sample"))
    quotes = select(raw)
    train = quotes[~quotes.held_out]
    params, train_rmse = fit(train)
    results = {
        "quote_date": raw.quote_date.iloc[0],
        "raw": len(raw),
        "kept": len(quotes),
        "fit": len(train),
        "v0_kappa_theta_sigma_rho": params.tolist(),
        "train_rmse": float(train_rmse),
        "paths": PATHS,
        "steps": STEPS,
        "held_out": {},
    }
    errors, mc = [], []
    for i, (expiry, frame) in enumerate(quotes[quotes.held_out].groupby("expr_date")):
        args = inputs(frame)
        estimate = prices(*args, params)
        fine = prices(*args, params, n=320, upper=480)
        err = estimate - frame.mid.to_numpy()
        results["held_out"][expiry] = {
            "n": len(err),
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "max_quadrature_change": float(np.max(np.abs(fine - estimate))),
        }
        errors.append(
            pd.DataFrame(
                {
                    "expiry": expiry,
                    "strike": args[0],
                    "type": frame.call_put_flag.to_numpy(),
                    "model_minus_mid": err,
                    "absolute_error": abs(err),
                }
            )
        )
        # Select one put and one call for a simulation check without choosing on error.
        selected = [np.argmin(abs(args[0] / args[2] - k)) for k in [0.97, 1.03]]
        subset = frame.iloc[selected]
        mean, se = simulate(inputs(subset), params, SEED + i)
        for j, k in enumerate(selected):
            mc.append(
                {
                    "expiry": expiry,
                    "type": subset.call_put_flag.iloc[j],
                    "strike": args[0][k],
                    "fourier": estimate[k],
                    "monte_carlo": mean[j],
                    "standard_error": se[j],
                    "low95": mean[j] - 1.96 * se[j],
                    "high95": mean[j] + 1.96 * se[j],
                    "inside": abs(estimate[k] - mean[j]) <= 1.96 * se[j],
                }
            )
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "fit.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    pd.concat(errors).to_csv(out / "by_strike.csv", index=False, float_format="%.8f")
    pd.DataFrame(mc).to_csv(out / "monte_carlo.csv", index=False, float_format="%.8f")
    print(json.dumps(results, indent=2))
    print(pd.DataFrame(mc).round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, nargs="?", default=Path("inputs"))
    run(parser.parse_args().data)
