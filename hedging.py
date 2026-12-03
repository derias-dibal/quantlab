"""
hedging.py — Discrete-time dynamic Delta-hedging simulator under real-world drift,
volatility spread (implied vs. realized), and proportional transaction costs.
"""

from dataclasses import dataclass
import math
import random
from typing import List, Optional

from montecarlo import _quantile
from pricing import OptionType, _validate_inputs, evaluate_option


@dataclass(frozen=True)
class HedgePathResult:
    """Detailed trajectory of a short option delta-hedging replication experiment."""

    option_type: OptionType
    times: List[float]
    spots: List[float]
    deltas: List[float]
    option_values: List[float]
    replication_values: List[float]
    cumulative_pnl: List[float]
    initial_option_price: float
    total_tx_costs: float
    final_pnl: float


@dataclass(frozen=True)
class HedgeMonteCarloResult:
    """Distribution of terminal delta-hedging replication P&L across many paths."""

    option_type: OptionType
    rebalance_steps: int
    num_paths: int
    mean_pnl: float
    std_pnl: float
    p05_pnl: float
    p50_pnl: float
    p95_pnl: float
    mean_tx_cost: float
    sample_path: HedgePathResult


def _simulate_single_hedge(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    implied_vol: float,
    realized_vol: float,
    physical_drift: float,
    opt: OptionType,
    dividend_yield: float,
    steps: int,
    tx_cost_rate: float,
    rng: random.Random,
    record_series: bool = False,
) -> HedgePathResult:
    dt = time_to_expiry / steps
    drift_step = (physical_drift - dividend_yield - 0.5 * realized_vol * realized_vol) * dt
    vol_sqrt_dt = realized_vol * math.sqrt(dt)
    r_accrual = math.exp(rate * dt)
    div_accrual = math.exp(dividend_yield * dt) - 1.0

    init_eval = evaluate_option(spot, strike, time_to_expiry, rate, implied_vol, opt, dividend_yield)
    v0 = init_eval.price
    delta = init_eval.delta

    # Short 1 option (+v0), buy delta shares (-delta * spot), pay initial tx fee
    tx_costs = tx_cost_rate * abs(delta) * spot
    cash = v0 - delta * spot - tx_costs

    times: List[float] = [0.0] if record_series else []
    spots: List[float] = [spot] if record_series else []
    deltas: List[float] = [delta] if record_series else []
    option_values: List[float] = [v0] if record_series else []
    replication_values: List[float] = [cash + delta * spot] if record_series else []
    cumulative_pnl: List[float] = [-tx_costs] if record_series else []

    s_curr = spot
    for k in range(1, steps + 1):
        z = rng.gauss(0.0, 1.0)
        s_curr *= math.exp(drift_step + vol_sqrt_dt * z)

        # Accrue risk-free interest on cash and continuous dividend yield on shares
        cash = cash * r_accrual + delta * s_curr * div_accrual
        tau = max(0.0, time_to_expiry - k * dt)

        if k < steps:
            step_eval = evaluate_option(s_curr, strike, tau, rate, implied_vol, opt, dividend_yield)
            new_delta = step_eval.delta
            trade_shares = new_delta - delta
            fee = tx_cost_rate * abs(trade_shares) * s_curr
            cash -= trade_shares * s_curr + fee
            tx_costs += fee
            delta = new_delta

            if record_series:
                rep_val = cash + delta * s_curr
                times.append(k * dt)
                spots.append(s_curr)
                deltas.append(delta)
                option_values.append(step_eval.price)
                replication_values.append(rep_val)
                cumulative_pnl.append(rep_val - step_eval.price)
        else:
            # At maturity: unwind share position and settle short option payoff
            unwind_fee = tx_cost_rate * abs(delta) * s_curr
            cash += delta * s_curr - unwind_fee
            tx_costs += unwind_fee
            payoff = max(s_curr - strike, 0.0) if opt == "call" else max(strike - s_curr, 0.0)
            final_pnl = cash - payoff

            if record_series:
                times.append(time_to_expiry)
                spots.append(s_curr)
                deltas.append(0.0)
                option_values.append(payoff)
                replication_values.append(cash)
                cumulative_pnl.append(final_pnl)

    return HedgePathResult(
        option_type=opt,
        times=times,
        spots=spots,
        deltas=deltas,
        option_values=option_values,
        replication_values=replication_values,
        cumulative_pnl=cumulative_pnl,
        initial_option_price=v0,
        total_tx_costs=tx_costs,
        final_pnl=cumulative_pnl[-1] if record_series else final_pnl,
    )


def simulate_delta_hedge_mc(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    implied_vol: float,
    realized_vol: Optional[float] = None,
    physical_drift: Optional[float] = None,
    option_type: str = "call",
    dividend_yield: float = 0.0,
    steps: int = 50,
    num_paths: int = 300,
    tx_cost_rate: float = 0.0,
    seed: Optional[int] = None,
) -> HedgeMonteCarloResult:
    """
    Simulate discrete-time dynamic delta hedging across many GBM paths.

    Parameters
    ----------
    implied_vol : float
        Volatility used to price the option and compute BSM hedge deltas.
    realized_vol : float, optional
        True underlying volatility driving spot paths (defaults to implied_vol).
    physical_drift : float, optional
        True underlying drift mu under P (defaults to rate).
    tx_cost_rate : float, default 0.0
        Proportional transaction fee per dollar traded (e.g., 0.001 = 10 bps).
    """
    opt = _validate_inputs(
        spot, strike, time_to_expiry, rate, implied_vol, dividend_yield, option_type
    )
    r_vol = implied_vol if realized_vol is None else realized_vol
    mu = rate if physical_drift is None else physical_drift

    if r_vol < 0.0 or not math.isfinite(r_vol):
        raise ValueError(f"realized_vol must be finite and non-negative, got {r_vol}")
    if not math.isfinite(mu):
        raise ValueError(f"physical_drift must be finite, got {mu}")
    if time_to_expiry <= 0.0:
        raise ValueError("time_to_expiry must be positive for delta-hedging simulation")
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if num_paths < 5:
        raise ValueError(f"num_paths must be at least 5, got {num_paths}")
    if tx_cost_rate < 0.0 or not math.isfinite(tx_cost_rate):
        raise ValueError(f"tx_cost_rate must be finite and non-negative, got {tx_cost_rate}")

    rng = random.Random(seed)
    pnls: List[float] = []
    tx_list: List[float] = []
    sample_path: Optional[HedgePathResult] = None

    for idx in range(num_paths):
        res = _simulate_single_hedge(
            spot=spot,
            strike=strike,
            time_to_expiry=time_to_expiry,
            rate=rate,
            implied_vol=implied_vol,
            realized_vol=r_vol,
            physical_drift=mu,
            opt=opt,
            dividend_yield=dividend_yield,
            steps=steps,
            tx_cost_rate=tx_cost_rate,
            rng=rng,
            record_series=(idx == 0),
        )
        if idx == 0:
            sample_path = res
        pnls.append(res.final_pnl)
        tx_list.append(res.total_tx_costs)

    pnls_sorted = sorted(pnls)
    mean_pnl = sum(pnls) / num_paths
    var_pnl = sum((x - mean_pnl) ** 2 for x in pnls) / (num_paths - 1)
    std_pnl = math.sqrt(var_pnl)

    assert sample_path is not None
    return HedgeMonteCarloResult(
        option_type=opt,
        rebalance_steps=steps,
        num_paths=num_paths,
        mean_pnl=mean_pnl,
        std_pnl=std_pnl,
        p05_pnl=_quantile(pnls_sorted, 0.05),
        p50_pnl=_quantile(pnls_sorted, 0.50),
        p95_pnl=_quantile(pnls_sorted, 0.95),
        mean_tx_cost=sum(tx_list) / num_paths,
        sample_path=sample_path,
    )
