"""
pricing.py — Zero-dependency Black-Scholes-Merton analytical pricing and Greeks.
"""

from dataclasses import dataclass
import math
from typing import Literal

OptionType = Literal["call", "put"]

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


@dataclass(frozen=True)
class OptionMetrics:
    """Container for analytical European option price, d1/d2, and Greeks."""

    option_type: OptionType
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    d1: float
    d2: float


def norm_pdf(x: float) -> float:
    """Standard normal probability density function phi(x)."""
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution function Phi(x) via math.erf."""
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def _validate_inputs(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    dividend_yield: float,
    option_type: str,
) -> OptionType:
    if spot <= 0.0:
        raise ValueError(f"spot must be positive, got {spot}")
    if strike <= 0.0:
        raise ValueError(f"strike must be positive, got {strike}")
    if time_to_expiry < 0.0:
        raise ValueError(f"time_to_expiry cannot be negative, got {time_to_expiry}")
    if volatility < 0.0:
        raise ValueError(f"volatility cannot be negative, got {volatility}")
    if not all(math.isfinite(v) for v in (spot, strike, time_to_expiry, rate, volatility, dividend_yield)):
        raise ValueError("all numeric parameters must be finite")

    normalized = option_type.strip().lower()
    if normalized not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
    return normalized  # type: ignore[return-value]


def _boundary_metrics(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    dividend_yield: float,
    opt: OptionType,
) -> OptionMetrics:
    """Handle deterministic limits where T == 0 or volatility == 0."""
    disc_q = math.exp(-dividend_yield * time_to_expiry)
    disc_r = math.exp(-rate * time_to_expiry)
    fwd_spot = spot * disc_q
    pv_strike = strike * disc_r

    if opt == "call":
        in_the_money = fwd_spot > pv_strike
        price = max(fwd_spot - pv_strike, 0.0)
        delta = disc_q if in_the_money else 0.0
        rho = strike * time_to_expiry * disc_r if (in_the_money and time_to_expiry > 0.0) else 0.0
        theta = (
            (dividend_yield * fwd_spot - rate * pv_strike)
            if (in_the_money and time_to_expiry > 0.0)
            else 0.0
        )
    else:
        in_the_money = pv_strike > fwd_spot
        price = max(pv_strike - fwd_spot, 0.0)
        delta = -disc_q if in_the_money else 0.0
        rho = -strike * time_to_expiry * disc_r if (in_the_money and time_to_expiry > 0.0) else 0.0
        theta = (
            (rate * pv_strike - dividend_yield * fwd_spot)
            if (in_the_money and time_to_expiry > 0.0)
            else 0.0
        )

    inf_sign = math.inf if fwd_spot > pv_strike else (-math.inf if fwd_spot < pv_strike else 0.0)
    return OptionMetrics(
        option_type=opt,
        price=price,
        delta=delta,
        gamma=0.0,
        vega=0.0,
        theta=theta,
        rho=rho,
        d1=inf_sign,
        d2=inf_sign,
    )


def evaluate_option(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> OptionMetrics:
    """
    Compute Black-Scholes-Merton price and all five first/second-order Greeks.
    """
    opt = _validate_inputs(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield, option_type
    )

    if time_to_expiry == 0.0 or volatility == 0.0:
        return _boundary_metrics(spot, strike, time_to_expiry, rate, dividend_yield, opt)

    sqrt_t = math.sqrt(time_to_expiry)
    vol_sqrt_t = volatility * sqrt_t
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * volatility * volatility) * time_to_expiry
    ) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    disc_q = math.exp(-dividend_yield * time_to_expiry)
    disc_r = math.exp(-rate * time_to_expiry)
    pdf_d1 = norm_pdf(d1)

    gamma = (disc_q * pdf_d1) / (spot * vol_sqrt_t)
    vega = spot * disc_q * pdf_d1 * sqrt_t
    common_theta = -(spot * disc_q * pdf_d1 * volatility) / (2.0 * sqrt_t)

    if opt == "call":
        cdf_d1 = norm_cdf(d1)
        cdf_d2 = norm_cdf(d2)
        price = spot * disc_q * cdf_d1 - strike * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta = common_theta - rate * strike * disc_r * cdf_d2 + dividend_yield * spot * disc_q * cdf_d1
        rho = strike * time_to_expiry * disc_r * cdf_d2
    else:
        cdf_neg_d1 = norm_cdf(-d1)
        cdf_neg_d2 = norm_cdf(-d2)
        price = strike * disc_r * cdf_neg_d2 - spot * disc_q * cdf_neg_d1
        delta = -disc_q * cdf_neg_d1
        theta = common_theta + rate * strike * disc_r * cdf_neg_d2 - dividend_yield * spot * disc_q * cdf_neg_d1
        rho = -strike * time_to_expiry * disc_r * cdf_neg_d2

    return OptionMetrics(
        option_type=opt,
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
        d1=d1,
        d2=d2,
    )


def black_scholes_price(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
) -> float:
    """Convenience wrapper returning only the scalar option price."""
    return evaluate_option(
        spot=spot,
        strike=strike,
        time_to_expiry=time_to_expiry,
        rate=rate,
        volatility=volatility,
        option_type=option_type,
        dividend_yield=dividend_yield,
    ).price
