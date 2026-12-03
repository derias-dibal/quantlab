"""
app.py — Zero-dependency HTTP JSON API and static dashboard server for QuantLab v2.0.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

from binomial import price_binomial_tree
from hedging import simulate_delta_hedge_mc
from montecarlo import price_asian_mc, price_european_mc, simulate_gbm_paths
from pricing import black_scholes_price, evaluate_option
from solvers import solve_implied_volatility

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _get_float(params: Dict[str, List[str]], key: str, default: float) -> float:
    raw = params.get(key, [str(default)])[0]
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"parameter '{key}' must be numeric, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"parameter '{key}' must be finite")
    return val


def _get_int(params: Dict[str, List[str]], key: str, default: int, min_val: int, max_val: int) -> int:
    raw = params.get(key, [str(default)])[0]
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"parameter '{key}' must be an integer, got {raw!r}") from exc
    if val < min_val or val > max_val:
        raise ValueError(f"parameter '{key}' must be between {min_val} and {max_val}, got {val}")
    return val


def _get_str(params: Dict[str, List[str]], key: str, default: str) -> str:
    return params.get(key, [default])[0].strip()


def build_pricing_payload(params: Dict[str, List[str]]) -> Dict[str, Any]:
    """Compute analytical metrics, put-call parity check, and spot P&L curve."""
    spot = _get_float(params, "spot", 100.0)
    strike = _get_float(params, "strike", 100.0)
    tte = _get_float(params, "tte", 1.0)
    rate = _get_float(params, "rate", 0.05)
    vol = _get_float(params, "vol", 0.20)
    div = _get_float(params, "div", 0.01)
    opt = _get_str(params, "type", "call")

    metrics = evaluate_option(spot, strike, tte, rate, vol, opt, div)
    call_price = black_scholes_price(spot, strike, tte, rate, vol, "call", div)
    put_price = black_scholes_price(spot, strike, tte, rate, vol, "put", div)
    parity_lhs = call_price - put_price
    parity_rhs = spot * math.exp(-div * tte) - strike * math.exp(-rate * tte)

    grid_min = 0.5 * strike
    grid_max = 1.5 * strike
    num_points = 61
    step = (grid_max - grid_min) / (num_points - 1)

    spots: List[float] = []
    expiry_pnl: List[float] = []
    current_pnl: List[float] = []

    for i in range(num_points):
        s_grid = grid_min + i * step
        intrinsic = max(s_grid - strike, 0.0) if metrics.option_type == "call" else max(strike - s_grid, 0.0)
        mtm = black_scholes_price(s_grid, strike, tte, rate, vol, metrics.option_type, div)
        spots.append(round(s_grid, 4))
        expiry_pnl.append(round(intrinsic - metrics.price, 6))
        current_pnl.append(round(mtm - metrics.price, 6))

    return {
        "option_type": metrics.option_type,
        "price": metrics.price,
        "delta": metrics.delta,
        "gamma": metrics.gamma,
        "vega": metrics.vega,
        "theta": metrics.theta,
        "rho": metrics.rho,
        "d1": metrics.d1,
        "d2": metrics.d2,
        "put_call_parity_error": abs(parity_lhs - parity_rhs),
        "curve": {
            "spots": spots,
            "expiry_pnl": expiry_pnl,
            "current_pnl": current_pnl,
        },
    }


def build_mc_payload(params: Dict[str, List[str]]) -> Dict[str, Any]:
    """Run risk-neutral European/Asian Monte Carlo pricing and GBM path cone simulation."""
    spot = _get_float(params, "spot", 100.0)
    strike = _get_float(params, "strike", 100.0)
    tte = _get_float(params, "tte", 1.0)
    rate = _get_float(params, "rate", 0.05)
    vol = _get_float(params, "vol", 0.20)
    div = _get_float(params, "div", 0.01)
    opt = _get_str(params, "type", "call")
    num_pairs = _get_int(params, "pairs", 4000, min_val=50, max_val=25000)
    seed = _get_int(params, "seed", 42, min_val=0, max_val=1_000_000)

    bs_ref = black_scholes_price(spot, strike, tte, rate, vol, opt, div)
    euro_mc = price_european_mc(
        spot, strike, tte, rate, vol, opt, div, num_pairs=num_pairs, antithetic=True, seed=seed
    )
    asian_mc = price_asian_mc(
        spot,
        strike,
        tte,
        rate,
        vol,
        opt,
        div,
        steps=50,
        num_pairs=max(50, num_pairs // 2),
        antithetic=True,
        seed=seed,
    )
    fan = simulate_gbm_paths(
        spot, tte, rate, vol, div, steps=50, num_paths=300, display_paths=18, seed=seed
    )

    return {
        "analytical_bs": bs_ref,
        "european": {
            "price": euro_mc.price,
            "std_error": euro_mc.std_error,
            "ci_lower": euro_mc.ci_lower,
            "ci_upper": euro_mc.ci_upper,
            "num_paths": euro_mc.num_paths,
        },
        "asian": {
            "price": asian_mc.price,
            "std_error": asian_mc.std_error,
            "ci_lower": asian_mc.ci_lower,
            "ci_upper": asian_mc.ci_upper,
            "num_paths": asian_mc.num_paths,
        },
        "fan": {
            "times": [round(t, 4) for t in fan.times],
            "sample_paths": [[round(v, 3) for v in path] for path in fan.sample_paths],
            "p05": [round(v, 3) for v in fan.p05],
            "p50": [round(v, 3) for v in fan.p50],
            "p95": [round(v, 3) for v in fan.p95],
            "mean_path": [round(v, 3) for v in fan.mean_path],
        },
    }


def build_smile_payload(params: Dict[str, List[str]]) -> Dict[str, Any]:
    """Generate synthetic market quotes across strikes and invert them via solvers.py."""
    spot = _get_float(params, "spot", 100.0)
    tte = _get_float(params, "tte", 1.0)
    rate = _get_float(params, "rate", 0.05)
    base_vol = _get_float(params, "vol", 0.20)
    div = _get_float(params, "div", 0.01)
    opt = _get_str(params, "type", "call")
    skew = _get_float(params, "skew", -0.15)
    curvature = _get_float(params, "curvature", 0.45)

    if tte <= 0.0:
        raise ValueError("tte must be positive to compute implied volatility smile")

    strikes: List[float] = []
    market_prices: List[float] = []
    recovered_ivs: List[float] = []
    iterations: List[int] = []
    methods: List[str] = []

    for i in range(11):
        moneyness_ratio = 0.75 + 0.05 * i
        k = round(spot * moneyness_ratio, 2)
        log_m = math.log(k / spot)
        synth_vol = max(0.03, base_vol + skew * log_m + curvature * (log_m ** 2))
        mkt_price = black_scholes_price(spot, k, tte, rate, synth_vol, opt, div)
        iv_res = solve_implied_volatility(mkt_price, spot, k, tte, rate, opt, div)

        strikes.append(k)
        market_prices.append(round(mkt_price, 6))
        recovered_ivs.append(round(iv_res.implied_vol, 8))
        iterations.append(iv_res.iterations)
        methods.append(iv_res.method)

    return {
        "strikes": strikes,
        "market_prices": market_prices,
        "implied_vols": recovered_ivs,
        "iterations": iterations,
        "methods": methods,
    }


def build_binomial_payload(params: Dict[str, List[str]]) -> Dict[str, Any]:
    """Value an American option on a CRR binomial lattice and return early-exercise boundary."""
    spot = _get_float(params, "spot", 100.0)
    strike = _get_float(params, "strike", 100.0)
    tte = _get_float(params, "tte", 1.0)
    rate = _get_float(params, "rate", 0.05)
    vol = _get_float(params, "vol", 0.20)
    div = _get_float(params, "div", 0.01)
    opt = _get_str(params, "type", "put")
    steps = _get_int(params, "steps", 120, min_val=10, max_val=500)

    res = price_binomial_tree(
        spot=spot,
        strike=strike,
        time_to_expiry=tte,
        rate=rate,
        volatility=vol,
        option_type=opt,
        exercise="american",
        dividend_yield=div,
        steps=steps,
    )
    dt = tte / steps if steps > 0 else 0.0
    times = [round(i * dt, 4) for i in range(len(res.exercise_boundary))]
    boundary = [round(b, 3) if b is not None else None for b in res.exercise_boundary]

    return {
        "option_type": res.option_type,
        "american_price": res.price,
        "european_price": res.european_price,
        "early_exercise_premium": res.early_exercise_premium,
        "delta": res.delta,
        "gamma": res.gamma,
        "theta": res.theta,
        "steps": res.steps,
        "early_exercise_nodes": res.early_exercise_nodes,
        "times": times,
        "exercise_boundary": boundary,
    }


def build_hedge_payload(params: Dict[str, List[str]]) -> Dict[str, Any]:
    """Run discrete-time dynamic Delta-hedging simulation across GBM paths."""
    spot = _get_float(params, "spot", 100.0)
    strike = _get_float(params, "strike", 100.0)
    tte = _get_float(params, "tte", 1.0)
    rate = _get_float(params, "rate", 0.05)
    implied_vol = _get_float(params, "vol", 0.20)
    realized_vol = _get_float(params, "real_vol", implied_vol)
    div = _get_float(params, "div", 0.01)
    opt = _get_str(params, "type", "call")
    steps = _get_int(params, "steps", 52, min_val=5, max_val=252)
    tx_bps = _get_float(params, "tx_bps", 5.0)
    seed = _get_int(params, "seed", 42, min_val=0, max_val=1_000_000)

    if tx_bps < 0.0:
        raise ValueError(f"tx_bps cannot be negative, got {tx_bps}")

    res = simulate_delta_hedge_mc(
        spot=spot,
        strike=strike,
        time_to_expiry=tte,
        rate=rate,
        implied_vol=implied_vol,
        realized_vol=realized_vol,
        option_type=opt,
        dividend_yield=div,
        steps=steps,
        num_paths=250,
        tx_cost_rate=tx_bps / 10_000.0,
        seed=seed,
    )
    sp = res.sample_path

    return {
        "option_type": res.option_type,
        "rebalance_steps": res.rebalance_steps,
        "mean_pnl": res.mean_pnl,
        "std_pnl": res.std_pnl,
        "p05_pnl": res.p05_pnl,
        "p50_pnl": res.p50_pnl,
        "p95_pnl": res.p95_pnl,
        "mean_tx_cost": res.mean_tx_cost,
        "sample_path": {
            "times": [round(t, 4) for t in sp.times],
            "spots": [round(v, 3) for v in sp.spots],
            "deltas": [round(v, 4) for v in sp.deltas],
            "option_values": [round(v, 4) for v in sp.option_values],
            "replication_values": [round(v, 4) for v in sp.replication_values],
            "cumulative_pnl": [round(v, 4) for v in sp.cumulative_pnl],
            "final_pnl": round(sp.final_pnl, 4),
            "total_tx_costs": round(sp.total_tx_costs, 4),
        },
    }


class QuantLabHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static assets and JSON valuation APIs."""

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_index(self) -> None:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            self._send_json(404, {"error": "static/index.html not found"})
            return
        content = index_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        try:
            if parsed.path in ("/", "/index.html"):
                self._serve_index()
            elif parsed.path == "/api/health":
                self._send_json(200, {"status": "ok", "version": "2.0", "service": "quantlab"})
            elif parsed.path == "/api/price":
                self._send_json(200, build_pricing_payload(params))
            elif parsed.path == "/api/mc":
                self._send_json(200, build_mc_payload(params))
            elif parsed.path == "/api/smile":
                self._send_json(200, build_smile_payload(params))
            elif parsed.path == "/api/binomial":
                self._send_json(200, build_binomial_payload(params))
            elif parsed.path == "/api/hedge":
                self._send_json(200, build_hedge_payload(params))
            else:
                self._send_json(404, {"error": f"unknown route: {parsed.path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._send_json(500, {"error": f"internal server error: {exc}"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return


def create_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Instantiate the QuantLab HTTP server."""
    return ThreadingHTTPServer((host, port), QuantLabHandler)


def main() -> None:
    host = "127.0.0.1"
    port = 8080
    server = create_server(host=host, port=port)
    print(f"QuantLab v2.0 running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down QuantLab server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
