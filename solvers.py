"""
solvers.py — Hybrid Newton-Raphson and bisection implied volatility solver.
"""

from dataclasses import dataclass
import math

from pricing import black_scholes_price, evaluate_option


@dataclass(frozen=True)
class ImpliedVolResult:
    """Container for implied volatility root-finding diagnostics."""

    implied_vol: float
    iterations: int
    residual: float
    method: str


def solve_implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    tol: float = 1e-11,
    max_iter: int = 100,
) -> ImpliedVolResult:
    """
    Invert the Black-Scholes-Merton formula to recover implied volatility.

    Uses a safeguarded hybrid Newton-Raphson / bisection algorithm initialized
    with the Manaster-Koehler inflection-point approximation.
    """
    if not math.isfinite(market_price) or market_price < 0.0:
        raise ValueError(f"market_price must be finite and non-negative, got {market_price}")
    if time_to_expiry <= 0.0:
        raise ValueError("implied volatility is undefined at or past expiration (time_to_expiry <= 0)")
    if tol <= 0.0:
        raise ValueError(f"tol must be positive, got {tol}")

    # Validate core contract parameters via pricing.evaluate_option
    probe = evaluate_option(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        volatility=0.2,
        option_type=option_type,
        dividend_yield=dividend_yield,
    )
    opt = probe.option_type

    low_bound_price = black_scholes_price(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        volatility=0.0,
        option_type=opt,
        dividend_yield=dividend_yield,
    )
    high_bound_price = (
        spot * math.exp(-dividend_yield * time_to_expiry)
        if opt == "call"
        else strike * math.exp(-rate * time_to_expiry)
    )

    if abs(market_price - low_bound_price) <= tol:
        return ImpliedVolResult(
            implied_vol=0.0,
            iterations=0,
            residual=abs(market_price - low_bound_price),
            method="boundary",
        )

    if market_price < low_bound_price or market_price >= high_bound_price:
        raise ValueError(
            f"market_price {market_price:.6f} violates no-arbitrage bounds "
            f"({low_bound_price:.6f}, {high_bound_price:.6f}) for {opt}"
        )

    sigma_low = 0.0
    sigma_high = 1.0
    f_high = (
        black_scholes_price(spot, strike, time_to_expiry, rate, sigma_high, opt, dividend_yield)
        - market_price
    )
    while f_high < 0.0 and sigma_high <= 20.0:
        sigma_low = sigma_high
        sigma_high *= 2.0
        f_high = (
            black_scholes_price(spot, strike, time_to_expiry, rate, sigma_high, opt, dividend_yield)
            - market_price
        )

    if f_high < 0.0:
        raise ValueError("market_price implies volatility above 2000% upper search limit")

    # Manaster-Koehler initial guess targeting maximum Vega region
    forward = spot * math.exp((rate - dividend_yield) * time_to_expiry)
    mk_guess = math.sqrt(2.0 * abs(math.log(forward / strike)) / time_to_expiry)
    if sigma_low < mk_guess < sigma_high and mk_guess > 1e-4:
        sigma = mk_guess
    else:
        sigma = 0.5 * (sigma_low + sigma_high)

    used_newton = False
    used_bisection = False

    for iteration in range(1, max_iter + 1):
        metrics = evaluate_option(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            rate=rate,
            volatility=sigma,
            option_type=opt,
            dividend_yield=dividend_yield,
        )
        diff = metrics.price - market_price

        if abs(diff) <= tol:
            method = (
                "hybrid"
                if (used_newton and used_bisection)
                else ("newton" if used_newton else "bisection")
            )
            return ImpliedVolResult(
                implied_vol=sigma,
                iterations=iteration,
                residual=abs(diff),
                method=method,
            )

        if diff < 0.0:
            sigma_low = sigma
        else:
            sigma_high = sigma

        if 0.5 * (sigma_high - sigma_low) <= tol:
            mid = 0.5 * (sigma_low + sigma_high)
            final_price = black_scholes_price(
                spot, strike, time_to_expiry, rate, mid, opt, dividend_yield
            )
            return ImpliedVolResult(
                implied_vol=mid,
                iterations=iteration,
                residual=abs(final_price - market_price),
                method="hybrid" if used_newton else "bisection",
            )

        if metrics.vega > 1e-12:
            candidate = sigma - diff / metrics.vega
            if sigma_low < candidate < sigma_high:
                sigma = candidate
                used_newton = True
                continue

        sigma = 0.5 * (sigma_low + sigma_high)
        used_bisection = True

    raise RuntimeError(
        f"implied volatility solver did not converge within {max_iter} iterations "
        f"(last residual={abs(diff):.3e})"
    )


def implied_volatility(
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Convenience wrapper returning only the scalar implied volatility."""
    return solve_implied_volatility(
        market_price=market_price,
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        option_type=option_type,
        dividend_yield=dividend_yield,
    ).implied_vol
