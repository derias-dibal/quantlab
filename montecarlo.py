"""
montecarlo.py — Risk-neutral Geometric Brownian Motion Monte Carlo engine
with antithetic variates, Asian option pricing, and trajectory quantile cones.
"""

from dataclasses import dataclass
import math
import random
from typing import List, Optional

from pricing import OptionType, _validate_inputs

_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class MonteCarloResult:
    """Container for Monte Carlo valuation, standard error, and 95% CI."""

    option_type: OptionType
    style: str
    price: float
    std_error: float
    ci_lower: float
    ci_upper: float
    num_paths: int
    antithetic: bool


@dataclass(frozen=True)
class PathFanResult:
    """Simulated GBM sample trajectories and empirical percentile cones."""

    times: List[float]
    sample_paths: List[List[float]]
    p05: List[float]
    p50: List[float]
    p95: List[float]
    mean_path: List[float]


def _quantile(sorted_vals: List[float], q: float) -> float:
    """Linear-interpolated empirical quantile on a pre-sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def price_european_mc(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    num_pairs: int = 10_000,
    antithetic: bool = True,
    seed: Optional[int] = None,
) -> MonteCarloResult:
    """
    Price a European option via exact single-step risk-neutral GBM simulation.
    """
    opt = _validate_inputs(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield, option_type
    )
    if num_pairs < 2:
        raise ValueError(f"num_pairs must be at least 2, got {num_pairs}")

    if time_to_expiry == 0.0:
        intrinsic = max(spot - strike, 0.0) if opt == "call" else max(strike - spot, 0.0)
        return MonteCarloResult(
            option_type=opt,
            style="european",
            price=intrinsic,
            std_error=0.0,
            ci_lower=intrinsic,
            ci_upper=intrinsic,
            num_paths=0,
            antithetic=antithetic,
        )

    rng = random.Random(seed)
    disc = math.exp(-rate * time_to_expiry)
    drift = (rate - dividend_yield - 0.5 * volatility * volatility) * time_to_expiry
    vol_sqrt_t = volatility * math.sqrt(time_to_expiry)

    mean = 0.0
    m2 = 0.0

    for i in range(1, num_pairs + 1):
        z = rng.gauss(0.0, 1.0)
        s_pos = spot * math.exp(drift + vol_sqrt_t * z)
        payoff_pos = max(s_pos - strike, 0.0) if opt == "call" else max(strike - s_pos, 0.0)

        if antithetic:
            s_neg = spot * math.exp(drift - vol_sqrt_t * z)
            payoff_neg = max(s_neg - strike, 0.0) if opt == "call" else max(strike - s_neg, 0.0)
            sample = 0.5 * disc * (payoff_pos + payoff_neg)
        else:
            sample = disc * payoff_pos

        # Welford's online algorithm for numerically stable mean and variance
        delta = sample - mean
        mean += delta / i
        m2 += delta * (sample - mean)

    variance = m2 / (num_pairs - 1)
    std_error = math.sqrt(variance / num_pairs)
    margin = _Z_95 * std_error
    total_paths = num_pairs * (2 if antithetic else 1)

    return MonteCarloResult(
        option_type=opt,
        style="european",
        price=mean,
        std_error=std_error,
        ci_lower=mean - margin,
        ci_upper=mean + margin,
        num_paths=total_paths,
        antithetic=antithetic,
    )


def price_asian_mc(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    steps: int = 50,
    num_pairs: int = 5_000,
    antithetic: bool = True,
    seed: Optional[int] = None,
) -> MonteCarloResult:
    """
    Price a discrete arithmetic average-price Asian option via multi-step GBM.
    """
    opt = _validate_inputs(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield, option_type
    )
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if num_pairs < 2:
        raise ValueError(f"num_pairs must be at least 2, got {num_pairs}")

    if time_to_expiry == 0.0:
        intrinsic = max(spot - strike, 0.0) if opt == "call" else max(strike - spot, 0.0)
        return MonteCarloResult(
            option_type=opt,
            style="asian",
            price=intrinsic,
            std_error=0.0,
            ci_lower=intrinsic,
            ci_upper=intrinsic,
            num_paths=0,
            antithetic=antithetic,
        )

    rng = random.Random(seed)
    dt = time_to_expiry / steps
    disc = math.exp(-rate * time_to_expiry)
    drift = (rate - dividend_yield - 0.5 * volatility * volatility) * dt
    vol_sqrt_dt = volatility * math.sqrt(dt)

    mean = 0.0
    m2 = 0.0

    for i in range(1, num_pairs + 1):
        s_pos = spot
        sum_pos = 0.0
        s_neg = spot
        sum_neg = 0.0

        for _ in range(steps):
            z = rng.gauss(0.0, 1.0)
            s_pos *= math.exp(drift + vol_sqrt_dt * z)
            sum_pos += s_pos
            if antithetic:
                s_neg *= math.exp(drift - vol_sqrt_dt * z)
                sum_neg += s_neg

        avg_pos = sum_pos / steps
        payoff_pos = max(avg_pos - strike, 0.0) if opt == "call" else max(strike - avg_pos, 0.0)

        if antithetic:
            avg_neg = sum_neg / steps
            payoff_neg = max(avg_neg - strike, 0.0) if opt == "call" else max(strike - avg_neg, 0.0)
            sample = 0.5 * disc * (payoff_pos + payoff_neg)
        else:
            sample = disc * payoff_pos

        delta = sample - mean
        mean += delta / i
        m2 += delta * (sample - mean)

    variance = m2 / (num_pairs - 1)
    std_error = math.sqrt(variance / num_pairs)
    margin = _Z_95 * std_error
    total_paths = num_pairs * (2 if antithetic else 1)

    return MonteCarloResult(
        option_type=opt,
        style="asian",
        price=mean,
        std_error=std_error,
        ci_lower=mean - margin,
        ci_upper=mean + margin,
        num_paths=total_paths,
        antithetic=antithetic,
    )


def simulate_gbm_paths(
    spot: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    steps: int = 50,
    num_paths: int = 400,
    display_paths: int = 20,
    seed: Optional[int] = None,
) -> PathFanResult:
    """
    Generate GBM trajectories and cross-sectional 5%/50%/95% percentile cones
    for interactive dashboard visualization.
    """
    _validate_inputs(spot, spot, time_to_expiry, rate, volatility, dividend_yield, "call")
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if num_paths < 10:
        raise ValueError(f"num_paths must be at least 10, got {num_paths}")
    if time_to_expiry <= 0.0:
        raise ValueError("time_to_expiry must be positive for path simulation")

    rng = random.Random(seed)
    dt = time_to_expiry / steps
    drift = (rate - dividend_yield - 0.5 * volatility * volatility) * dt
    vol_sqrt_dt = volatility * math.sqrt(dt)

    times = [k * dt for k in range(steps + 1)]
    columns: List[List[float]] = [[] for _ in range(steps + 1)]
    sample_paths: List[List[float]] = []

    pairs = (num_paths + 1) // 2
    generated = 0
    for _ in range(pairs):
        path_pos = [spot]
        path_neg = [spot]
        s_pos = spot
        s_neg = spot
        for _ in range(steps):
            z = rng.gauss(0.0, 1.0)
            s_pos *= math.exp(drift + vol_sqrt_dt * z)
            s_neg *= math.exp(drift - vol_sqrt_dt * z)
            path_pos.append(s_pos)
            path_neg.append(s_neg)

        for path in (path_pos, path_neg):
            if generated >= num_paths:
                break
            for k, val in enumerate(path):
                columns[k].append(val)
            if len(sample_paths) < display_paths:
                sample_paths.append(path)
            generated += 1

    p05: List[float] = []
    p50: List[float] = []
    p95: List[float] = []
    mean_path: List[float] = []

    for col in columns:
        col.sort()
        p05.append(_quantile(col, 0.05))
        p50.append(_quantile(col, 0.50))
        p95.append(_quantile(col, 0.95))
        mean_path.append(sum(col) / len(col))

    return PathFanResult(
        times=times,
        sample_paths=sample_paths,
        p05=p05,
        p50=p50,
        p95=p95,
        mean_path=mean_path,
    )
