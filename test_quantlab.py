"""
test_quantlab.py — Mathematical invariant and unit tests for QuantLab.
"""

import json
import math
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from app import create_server
from binomial import price_binomial_tree
from hedging import simulate_delta_hedge_mc
from montecarlo import price_asian_mc, price_european_mc, simulate_gbm_paths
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
        with self.assertRaises(ValueError):
            implied_volatility(10.0, 110.0, 100.0, 1.0, 0.05, "call")
        with self.assertRaises(ValueError):
            implied_volatility(112.0, 110.0, 100.0, 1.0, 0.05, "call")
        with self.assertRaises(ValueError):
            implied_volatility(5.0, 105.0, 100.0, 0.0, 0.05, "call")


class TestMonteCarloEngine(unittest.TestCase):
    def test_european_mc_converges_to_black_scholes(self) -> None:
        s, k, t, r, vol, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.01
        for opt in ("call", "put"):
            bs = black_scholes_price(s, k, t, r, vol, opt, q)
            mc = price_european_mc(
                s, k, t, r, vol, option_type=opt, dividend_yield=q, num_pairs=15_000, seed=42
            )
            self.assertLessEqual(mc.ci_lower, bs)
            self.assertGreaterEqual(mc.ci_upper, bs)

    def test_antithetic_variates_reduce_standard_error(self) -> None:
        anti = price_european_mc(100.0, 100.0, 1.0, 0.05, 0.25, "call", num_pairs=5_000, antithetic=True, seed=7)
        plain = price_european_mc(100.0, 100.0, 1.0, 0.05, 0.25, "call", num_pairs=10_000, antithetic=False, seed=7)
        self.assertEqual(anti.num_paths, plain.num_paths)
        self.assertLess(anti.std_error, 0.80 * plain.std_error)

    def test_asian_put_call_parity_and_volatility_dampening(self) -> None:
        s, k, t, r, vol, q, steps = 100.0, 100.0, 1.0, 0.04, 0.25, 0.04, 52
        call_mc = price_asian_mc(s, k, t, r, vol, "call", q, steps=steps, num_pairs=4_000, seed=99)
        put_mc = price_asian_mc(s, k, t, r, vol, "put", q, steps=steps, num_pairs=4_000, seed=99)

        dt = t / steps
        expected_avg_spot = sum(s * math.exp((r - q) * (m * dt)) for m in range(1, steps + 1)) / steps
        analytical_parity = math.exp(-r * t) * (expected_avg_spot - k)

        self.assertAlmostEqual(call_mc.price - put_mc.price, analytical_parity, delta=0.05)

        euro_call = black_scholes_price(s, k, t, r, vol, "call", q)
        self.assertLess(call_mc.price, euro_call)

    def test_gbm_path_fan_ordering(self) -> None:
        fan = simulate_gbm_paths(100.0, 1.0, 0.05, 0.20, steps=25, num_paths=200, display_paths=10, seed=11)
        self.assertEqual(len(fan.times), 26)
        self.assertEqual(len(fan.sample_paths), 10)
        for k in range(26):
            self.assertLessEqual(fan.p05[k], fan.p50[k])
            self.assertLessEqual(fan.p50[k], fan.p95[k])


class TestBinomialTree(unittest.TestCase):
    def test_crr_european_converges_to_black_scholes(self) -> None:
        s, k, t, r, vol, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.01
        bs_call = black_scholes_price(s, k, t, r, vol, "call", q)
        coarse = price_binomial_tree(s, k, t, r, vol, "call", "european", q, steps=40)
        fine = price_binomial_tree(s, k, t, r, vol, "call", "european", q, steps=250)

        err_coarse = abs(coarse.price - bs_call)
        err_fine = abs(fine.price - bs_call)
        self.assertLess(err_fine, err_coarse)
        self.assertLess(err_fine, 0.015)

    def test_merton_no_early_exercise_for_non_dividend_american_call(self) -> None:
        res = price_binomial_tree(110.0, 100.0, 1.0, 0.06, 0.25, "call", "american", dividend_yield=0.0, steps=120)
        self.assertAlmostEqual(res.price, res.european_price, places=12)
        self.assertAlmostEqual(res.early_exercise_premium, 0.0, places=12)
        self.assertEqual(res.early_exercise_nodes, 0)

    def test_american_put_early_exercise_premium(self) -> None:
        res = price_binomial_tree(80.0, 100.0, 1.0, 0.08, 0.20, "put", "american", dividend_yield=0.0, steps=150)
        self.assertGreaterEqual(res.price, 20.0)
        self.assertGreater(res.early_exercise_premium, 5.0)
        self.assertGreater(res.early_exercise_nodes, 0)

    def test_crr_greeks_match_black_scholes(self) -> None:
        s, k, t, r, vol, q = 100.0, 100.0, 1.0, 0.05, 0.25, 0.02
        bs = evaluate_option(s, k, t, r, vol, "call", q)
        tree = price_binomial_tree(s, k, t, r, vol, "call", "european", q, steps=300)
        self.assertAlmostEqual(tree.delta, bs.delta, delta=0.015)
        self.assertAlmostEqual(tree.gamma, bs.gamma, delta=0.005)
        self.assertAlmostEqual(tree.theta, bs.theta, delta=0.15)


class TestDeltaHedging(unittest.TestCase):
    def test_drift_invariance_and_zero_mean_replication(self) -> None:
        res = simulate_delta_hedge_mc(
            spot=100.0,
            strike=100.0,
            time_to_expiry=0.5,
            rate=0.05,
            implied_vol=0.20,
            realized_vol=0.20,
            physical_drift=0.25,
            option_type="call",
            steps=100,
            num_paths=600,
            tx_cost_rate=0.0,
            seed=42,
        )
        self.assertLess(abs(res.mean_pnl), 0.15)
        self.assertEqual(len(res.sample_path.times), 101)

    def test_hedging_error_shrinks_with_rebalancing_frequency(self) -> None:
        coarse = simulate_delta_hedge_mc(100.0, 100.0, 0.5, 0.05, 0.20, steps=12, num_paths=400, seed=19)
        fine = simulate_delta_hedge_mc(100.0, 100.0, 0.5, 0.05, 0.20, steps=108, num_paths=400, seed=19)
        self.assertLess(fine.std_pnl, 0.50 * coarse.std_pnl)

    def test_volatility_arbitrage_pnl_sign(self) -> None:
        res = simulate_delta_hedge_mc(
            spot=100.0,
            strike=100.0,
            time_to_expiry=1.0,
            rate=0.05,
            implied_vol=0.30,
            realized_vol=0.15,
            steps=100,
            num_paths=400,
            seed=7,
        )
        self.assertGreater(res.mean_pnl, 1.5)

    def test_transaction_costs_reduce_hedging_pnl(self) -> None:
        zero_cost = simulate_delta_hedge_mc(100.0, 100.0, 0.5, 0.05, 0.20, steps=50, num_paths=200, tx_cost_rate=0.0, seed=5)
        with_cost = simulate_delta_hedge_mc(100.0, 100.0, 0.5, 0.05, 0.20, steps=50, num_paths=200, tx_cost_rate=0.005, seed=5)
        self.assertGreater(with_cost.mean_tx_cost, 0.0)
        self.assertLess(with_cost.mean_pnl, zero_cost.mean_pnl)


class TestQuantLabHTTPAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server(host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_endpoints_and_dashboard_html(self) -> None:
        with urlopen(f"{self.base_url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("QuantLab", html)

        with urlopen(f"{self.base_url}/api/price?spot=100&strike=100&tte=1&rate=0.05&vol=0.2&div=0") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            self.assertLess(data["put_call_parity_error"], 1e-12)
            self.assertEqual(len(data["curve"]["spots"]), 61)

        with urlopen(f"{self.base_url}/api/mc?spot=100&strike=100&tte=1&rate=0.05&vol=0.2&pairs=500") as resp:
            mc = json.loads(resp.read().decode("utf-8"))
            self.assertIn("european", mc)
            self.assertIn("asian", mc)
            self.assertEqual(len(mc["fan"]["times"]), 51)

        with urlopen(f"{self.base_url}/api/smile?spot=100&tte=1&rate=0.05&vol=0.2&skew=-0.15&curvature=0.45") as resp:
            smile = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(smile["strikes"]), 11)
            self.assertGreater(smile["implied_vols"][0], smile["implied_vols"][5])

        with urlopen(f"{self.base_url}/api/binomial?spot=90&strike=100&tte=1&rate=0.06&vol=0.2&div=0&type=put&steps=80") as resp:
            binom = json.loads(resp.read().decode("utf-8"))
            self.assertGreater(binom["early_exercise_premium"], 0.0)
            self.assertEqual(len(binom["times"]), 80)

        with urlopen(f"{self.base_url}/api/hedge?spot=100&strike=100&tte=0.5&rate=0.05&vol=0.2&real_vol=0.2&tx_bps=5&steps=25") as resp:
            hedge = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(hedge["sample_path"]["times"]), 26)
            self.assertGreater(hedge["mean_tx_cost"], 0.0)

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{self.base_url}/api/price?spot=-50")
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
