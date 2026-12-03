"""
binomial.py — Cox-Ross-Rubinstein (CRR) recombining binomial tree for European
and American option pricing, early-exercise boundaries, and lattice Greeks.
"""

from dataclasses import dataclass
import math
from typing import List, Literal, Optional

from pricing import OptionType, _validate_inputs

ExerciseStyle = Literal["european", "american"]


@dataclass(frozen=True)
class BinomialResult:
    """Container for CRR binomial lattice valuation and sensitivities."""

    option_type: OptionType
    exercise: ExerciseStyle
    price: float
    european_price: float
    early_exercise_premium: float
    delta: float
    gamma: float
    theta: float
    steps: int
    early_exercise_nodes: int
    exercise_boundary: List[Optional[float]]


def _validate_exercise(exercise: str) -> ExerciseStyle:
    normalized = exercise.strip().lower()
    if normalized not in ("european", "american"):
        raise ValueError(f"exercise must be 'european' or 'american', got {exercise!r}")
    return normalized  # type: ignore[return-value]


def price_binomial_tree(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    volatility: float,
    option_type: str = "put",
    exercise: str = "american",
    dividend_yield: float = 0.0,
    steps: int = 200,
) -> BinomialResult:
    """
    Value a European or American option using a Cox-Ross-Rubinstein lattice.
    """
    opt = _validate_inputs(
        spot, strike, time_to_expiry, rate, volatility, dividend_yield, option_type
    )
    ex_style = _validate_exercise(exercise)
    if steps < 2:
        raise ValueError(f"steps must be at least 2, got {steps}")

    if time_to_expiry == 0.0 or volatility == 0.0:
        disc_q = math.exp(-dividend_yield * time_to_expiry)
        disc_r = math.exp(-rate * time_to_expiry)
        euro_val = (
            max(spot * disc_q - strike * disc_r, 0.0)
            if opt == "call"
            else max(strike * disc_r - spot * disc_q, 0.0)
        )
        intrinsic_now = max(spot - strike, 0.0) if opt == "call" else max(strike - spot, 0.0)
        val = max(euro_val, intrinsic_now) if ex_style == "american" else euro_val
        return BinomialResult(
            option_type=opt,
            exercise=ex_style,
            price=val,
            european_price=euro_val,
            early_exercise_premium=max(0.0, val - euro_val),
            delta=0.0,
            gamma=0.0,
            theta=0.0,
            steps=steps,
            early_exercise_nodes=0,
            exercise_boundary=[],
        )

    dt = time_to_expiry / steps
    u = math.exp(volatility * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((rate - dividend_yield) * dt)
    p = (growth - d) / (u - d)

    if not (0.0 < p < 1.0):
        raise ValueError(
            f"CRR lattice arbitrage condition violated (p={p:.4f}); increase steps"
        )

    disc = math.exp(-rate * dt)
    one_minus_p = 1.0 - p

    # Terminal payoffs at step N
    euro_vals: List[float] = []
    amer_vals: List[float] = []
    for j in range(steps + 1):
        s_t = spot * (u ** (2 * j - steps))
        payoff = max(s_t - strike, 0.0) if opt == "call" else max(strike - s_t, 0.0)
        euro_vals.append(payoff)
        amer_vals.append(payoff)

    early_nodes = 0
    boundary: List[Optional[float]] = [None] * steps

    v1_0 = v1_1 = 0.0
    v2_0 = v2_1 = v2_2 = 0.0

    for i in range(steps - 1, -1, -1):
        step_exercise_spots: List[float] = []
        for j in range(i + 1):
            euro_cont = disc * (p * euro_vals[j + 1] + one_minus_p * euro_vals[j])
            euro_vals[j] = euro_cont

            amer_cont = disc * (p * amer_vals[j + 1] + one_minus_p * amer_vals[j])
            if ex_style == "american":
                s_ij = spot * (u ** (2 * j - i))
                intrinsic = max(s_ij - strike, 0.0) if opt == "call" else max(strike - s_ij, 0.0)
                if intrinsic > amer_cont + 1e-12:
                    amer_vals[j] = intrinsic
                    early_nodes += 1
                    step_exercise_spots.append(s_ij)
                else:
                    amer_vals[j] = amer_cont
            else:
                amer_vals[j] = euro_cont

        if step_exercise_spots:
            # Critical spot boundary: highest exercised spot for puts, lowest for calls
            boundary[i] = (
                max(step_exercise_spots) if opt == "put" else min(step_exercise_spots)
            )

        if i == 2:
            v2_0, v2_1, v2_2 = amer_vals[0], amer_vals[1], amer_vals[2]
        elif i == 1:
            v1_0, v1_1 = amer_vals[0], amer_vals[1]

    v0 = amer_vals[0]
    euro_v0 = euro_vals[0]

    # Lattice Greeks from steps 1 and 2
    s_u = spot * u
    s_d = spot * d
    delta = (v1_1 - v1_0) / (s_u - s_d)

    s_uu = spot * u * u
    s_ud = spot
    s_dd = spot * d * d
    delta_u = (v2_2 - v2_1) / (s_uu - s_ud)
    delta_d = (v2_1 - v2_0) / (s_ud - s_dd)
    gamma = (delta_u - delta_d) / (0.5 * (s_uu - s_dd))
    theta = (v2_1 - v0) / (2.0 * dt)

    return BinomialResult(
        option_type=opt,
        exercise=ex_style,
        price=v0,
        european_price=euro_v0,
        early_exercise_premium=max(0.0, v0 - euro_v0),
        delta=delta,
        gamma=gamma,
        theta=theta,
        steps=steps,
        early_exercise_nodes=early_nodes,
        exercise_boundary=boundary,
    )
