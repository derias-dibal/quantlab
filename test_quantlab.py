"""
test_quantlab.py — Mathematical invariant and unit tests for QuantLab.
"""

import math
import unittest

from pricing import black_scholes_price, evaluate_option, norm_cdf, norm_pdf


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


if __name__ == "__main__":
    unittest.main()
