import unittest

import numpy as np
import pandas as pd
from scipy.special import ndtr

from heston import characteristic, prices, select
from spreads import nw_t, returns, summary, weights


class TestSpreads(unittest.TestCase):
    def test_balanced_tails_with_ties_and_sparse_days(self):
        x = pd.DataFrame(np.ones((2, 52)))
        x.iloc[1, :3] = np.nan
        w = weights(x)
        self.assertAlmostEqual(w.iloc[0].sum(), 0)
        self.assertAlmostEqual(w.iloc[0].abs().sum(), 2)
        self.assertEqual((w.iloc[0] > 0).sum(), 10)
        self.assertEqual(w.iloc[1].abs().sum(), 0)

    def test_lag_excludes_signal_day_return(self):
        p = pd.DataFrame([[1.0, 1], [10, 1], [11, 1], [22, 2]])
        target = pd.DataFrame([[1.0, -1]] * 4)
        r = returns(p, target, 1, 0)
        np.testing.assert_allclose(r.net, [0, 0.1, 0], atol=1e-12)
        with self.assertRaises(ValueError):
            returns(p, target, 0, 0)

    def test_costs_include_open_and_liquidation(self):
        p = pd.DataFrame([[1.0, 1]] * 3)
        target = pd.DataFrame([[1.0, -1]] * 3)
        r = returns(p, target, 1, 5)
        self.assertAlmostEqual(r.turnover.sum(), 4)
        self.assertAlmostEqual(r.net.sum(), -0.002)

    def test_hac_against_explicit_bartlett_matrix(self):
        x = np.array([0.01, 0.04, -0.02, 0.01, 0.07, 0.03])
        d = np.arange(len(x))
        w = np.maximum(1 - np.abs(d[:, None] - d) / 3, 0)
        z = x - x.mean()
        self.assertAlmostEqual(nw_t(x, 2), x.sum() / np.sqrt(z @ w @ z))

    def test_drawdown_includes_initial_capital(self):
        r = pd.DataFrame(
            {"net": [-0.1, 0.1], "gross": [-0.1, 0.1], "turnover": [0.0, 0.0]}
        )
        self.assertAlmostEqual(summary(r)["max_drawdown"], -0.1)


class TestPrices(unittest.TestCase):
    params = (0.09, 2.5, 0.07, 1.1, -0.7)

    def test_mass_and_martingale(self):
        np.testing.assert_allclose(
            characteristic(np.array([0, -1j]), 0.1, self.params), [1, 1]
        )

    def test_put_call_parity_and_monotonicity(self):
        k = np.array([90.0, 100.0, 110.0])
        c = prices(k, np.ones(3, bool), 100, 0.2, 0.03, self.params)
        p = prices(k, np.zeros(3, bool), 100, 0.2, 0.03, self.params)
        np.testing.assert_allclose(c - p, np.exp(-0.006) * (100 - k), atol=1e-10)
        self.assertTrue((np.diff(c) < 0).all() and (np.diff(p) > 0).all())
        self.assertTrue((c > 0).all() and (p > 0).all())

    def test_low_vol_of_vol_matches_black_forward_limit(self):
        k = np.array([90.0, 100.0, 110.0])
        vol_t = 0.2 * np.sqrt(0.5)
        d1 = np.log(100 / k) / vol_t + vol_t / 2
        expected = np.exp(-0.015) * (100 * ndtr(d1) - k * ndtr(d1 - vol_t))
        prices_cf = prices(
            k, np.ones(3, bool), 100, 0.5, 0.03, (0.04, 2, 0.04, 0.0001, 0.0)
        )
        np.testing.assert_allclose(prices_cf, expected, atol=2e-6, rtol=0)

    def test_otm_filter_and_expiry_split(self):
        raw = pd.DataFrame(
            {
                "strike": [98, 99, 100, 101, 102, 103, 104, 105],
                "call_put_flag": list("PPCCCCPP"),
                "root": "SPXW",
                "expr_date": "a",
                "bid": [3, 3, 3, 3, 3, 0, 3, 3],
                "ask": 3.2,
                "irate": 0.02,
                "forward_price": 100.0,
                "min_to_expire": 3600,
            }
        )
        q = select(raw)
        self.assertEqual(q.strike.tolist(), [98, 99, 100, 101, 102])
        self.assertEqual(q[q.held_out].strike.tolist(), [100])
