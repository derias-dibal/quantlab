"""
test_quantlab.py — Mathematical invariant and unit tests for QuantLab.
"""

import math
import unittest

from pricing import black_scholes_price, evaluate_option, norm_cdf, norm_pdf
from solvers import implied_volatility, solve_implied_volatility


class TestNormalDistribution(unittest.TestCase):
    def test_cdf_symmetry_and_key_values(self) -> None:
        self.assertAlmostEqual(norm_cdf(0.0), 0.5, places=15)
        self.assertAlmostEqual(norm_cdf(1.959963984540054), 0.975, places=12)
        for x in (-3.5, -1.0, 0.25, 2.75):
            self.assertAlmostEqual(norm_cdf(-x), 1.0 - norm_cdf(x), places=15)

    def test_pdf_is_derivative_of_cdf(self) -> None:
        h = 1e-6
        for x in (-2.0, -0.5, 0.0, 1.25, 3.0):
            numeric_pdf = (norm_cdf(x + h) - norm_cdf(x - h)) / (2.0 * h)
            self.assertAlmostEqual(norm_pdf(x), numeric_pdf, places=10)


class TestBlackScholesPricing(unittest.TestCase):
    def test_hull_textbook_benchmark(self) -> None:
        call = evaluate_option(42.0, 40.0, 0.5, 0.10, 0.20, "call")
        put = evaluate_option(42.0, 40.0, 0.5, 0.10, 0.20, "put")
        self.assertAlmostEqual(call.price, 4.759422392871532, places=12)
        self.assertAlmostEqual(put.price, 0.8085993729000922, places=12)

    def test_put_call_parity_across_regimes(self) -> None:
        cases = [
            (100.0, 100.0, 1.0, 0.05, 0.20, 0.00),
            (120.0, 100.0, 0.25, 0.04, 0.35, 0.02),
            (85.0, 100.0, 2.0, 0.07, 0.15, 0.03),
        ]
        for s, k, t, r, vol, q in cases:
            c = black_scholes_price(s, k, t, r, vol, "call", q)
            p = black_scholes_price(s, k, t, r, vol, "put", q)
            parity_rhs = s * math.exp(-q * t) - k * math.exp(-r * t)
            self.assertAlmostEqual(c - p, parity_rhs, places=12)

    def test_greeks_match_central_finite_differences(self) -> None:
        s, k, t, r, vol, q = 105.0, 100.0, 0.75, 0.05, 0.25, 0.015
        for opt in ("call", "put"):
            m = evaluate_option(s, k, t, r, vol, opt, q)

            ds = 1e-5
            num_delta = (
                black_scholes_price(s + ds, k, t, r, vol, opt, q)
                - black_scholes_price(s - ds, k, t, r, vol, opt, q)
            ) / (2.0 * ds)

            ds_gamma = 1e-3
            p_up = black_scholes_price(s + ds_gamma, k, t, r, vol, opt, q)
            p_dn = black_scholes_price(s - ds_gamma, k, t, r, vol, opt, q)
            num_gamma = (p_up - 2.0 * m.price + p_dn) / (ds_gamma * ds_gamma)

            dvol = 1e-6
            num_vega = (
                black_scholes_price(s, k, t, r, vol + dvol, opt, q)
                - black_scholes_price(s, k, t, r, vol - dvol, opt, q)
            ) / (2.0 * dvol)

            dt = 1e-6
            num_theta = -(
                black_scholes_price(s, k, t + dt, r, vol, opt, q)
                - black_scholes_price(s, k, t - dt, r, vol, opt, q)
            ) / (2.0 * dt)

            dr = 1e-6
            num_rho = (
                black_scholes_price(s, k, t, r + dr, vol, opt, q)
                - black_scholes_price(s, k, t, r - dr, vol, opt, q)
            ) / (2.0 * dr)

            self.assertAlmostEqual(m.delta, num_delta, places=8)
            self.assertAlmostEqual(m.gamma, num_gamma, places=6)
            self.assertAlmostEqual(m.vega, num_vega, places=7)
            self.assertAlmostEqual(m.theta, num_theta, places=7)
            self.assertAlmostEqual(m.rho, num_rho, places=7)

    def test_bsm_pde_residual_vanishes(self) -> None:
        s, k, t, r, vol, q = 98.0, 100.0, 0.4, 0.06, 0.30, 0.02
        for opt in ("call", "put"):
            m = evaluate_option(s, k, t, r, vol, opt, q)
            pde_residual = (
                m.theta
                + 0.5 * (vol ** 2) * (s ** 2) * m.gamma
                + (r - q) * s * m.delta
                - r * m.price
            )
            self.assertAlmostEqual(pde_residual, 0.0, places=11)

    def test_boundary_limits_and_validation(self) -> None:
        expired_itm = evaluate_option(110.0, 100.0, 0.0, 0.05, 0.20, "call")
        self.assertAlmostEqual(expired_itm.price, 10.0, places=12)
        self.assertAlmostEqual(expired_itm.delta, 1.0, places=12)
        self.assertAlmostEqual(expired_itm.gamma, 0.0, places=12)

        with self.assertRaises(ValueError):
            evaluate_option(-10.0, 100.0, 1.0, 0.05, 0.20, "call")
        with self.assertRaises(ValueError):
            evaluate_option(100.0, 100.0, 1.0, 0.05, -0.10, "call")
        with self.assertRaises(ValueError):
            evaluate_option(100.0, 100.0, 1.0, 0.05, 0.20, "straddle")


class TestImpliedVolatilitySolver(unittest.TestCase):
    def test_round_trip_recovery_across_strikes_and_vols(self) -> None:
        s, t, r, q = 100.0, 0.5, 0.05, 0.01
        for strike in (80.0, 100.0, 125.0):
            for true_vol in (0.08, 0.22, 0.55, 1.10):
                for opt in ("call", "put"):
                    mkt_price = black_scholes_price(s, strike, t, r, true_vol, opt, q)
                    res = solve_implied_volatility(mkt_price, s, strike, t, r, opt, q)
                    self.assertAlmostEqual(res.implied_vol, true_vol, places=9)
                    self.assertLess(res.residual, 1e-10)

    def test_deep_otm_bisection_safeguard(self) -> None:
        # Deep OTM call where initial Vega is near zero and pure Newton-Raphson fails
        s, k, t, r, true_vol = 100.0, 175.0, 0.15, 0.04, 0.30
        mkt_price = black_scholes_price(s, k, t, r, true_vol, "call")
        res = solve_implied_volatility(mkt_price, s, k, t, r, "call")
        self.assertAlmostEqual(res.implied_vol, true_vol, places=8)
        self.assertLess(res.residual, 1e-10)

    def test_put_call_parity_implies_identical_iv(self) -> None:
        s, k, t, r, q = 103.0, 100.0, 0.75, 0.05, 0.02
        call_price = 9.45
        put_price = call_price - s * math.exp(-q * t) + k * math.exp(-r * t)
        iv_call = implied_volatility(call_price, s, k, t, r, "call", q)
        iv_put = implied_volatility(put_price, s, k, t, r, "put", q)
        self.assertAlmostEqual(iv_call, iv_put, places=10)

    def test_no_arbitrage_bound_violations(self) -> None:
        # Call priced below intrinsic parity value (110 - 100*exp(-0.05) = 14.877)
        with self.assertRaises(ValueError):
            implied_volatility(10.0, 110.0, 100.0, 1.0, 0.05, "call")
        # Call priced above spot
        with self.assertRaises(ValueError):
            implied_volatility(112.0, 110.0, 100.0, 1.0, 0.05, "call")
        # Expired contract
        with self.assertRaises(ValueError):
            implied_volatility(5.0, 105.0, 100.0, 0.0, 0.05, "call")


if __name__ == "__main__":
    unittest.main()
