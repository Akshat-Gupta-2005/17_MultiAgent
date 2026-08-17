"""
CAPITAL RISK — Capital Adequacy Ratio (CAR)

    CAR = (Tier 1 + Tier 2 Capital) / Risk-Weighted Assets

The idea in one line: capital is held against RISK, not against SIZE.

A $100m government bond and a $100m unsecured corporate loan are the same
size and nothing like the same risk, so they cannot demand the same capital.
Risk weights encode that: multiply each exposure by its weight, sum, and you
get risk-weighted assets. A bank whose book is all sovereign debt has an RWA
near zero; a bank of the same size lending to small businesses has RWA close
to its full balance sheet.

Basel III minimum is 8%, plus a 2.5% capital conservation buffer. Falling
into the buffer is not a breach in the legal sense, but it restricts
dividends and bonuses — which is precisely the point: it bites early, while
the bank still has options.

WHY TIER 1 AND TIER 2 ARE TRACKED SEPARATELY
---------------------------------------------
Tier 1 absorbs losses while the bank keeps trading (equity, retained
earnings). Tier 2 only absorbs losses in wind-down (subordinated debt). A
bank with all its capital in Tier 2 meets the headline ratio while having
nothing to absorb losses as a going concern, which is why Tier 1 carries
its own separate minimum.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd


# =============================================================================
# Pure formulas
# =============================================================================

def risk_weighted_assets(
    exposures: np.ndarray | list[float],
    risk_weights: np.ndarray | list[float],
) -> float:
    """RWA = sum(exposure x risk weight)."""
    exp_arr = np.asarray(exposures, dtype=float)
    weight_arr = np.asarray(risk_weights, dtype=float)

    if exp_arr.shape != weight_arr.shape:
        raise ValueError("Exposures and risk weights must have the same shape")
    if np.any(exp_arr < 0):
        raise ValueError("Exposures cannot be negative")
    if np.any(weight_arr < 0):
        raise ValueError("Risk weights cannot be negative")

    return float(np.sum(exp_arr * weight_arr))


def capital_adequacy_ratio(total_capital: float, rwa: float) -> float:
    """CAR = capital / RWA."""
    if rwa <= 0:
        raise ValueError("Risk-weighted assets must be positive")
    if total_capital < 0:
        raise ValueError("Capital cannot be negative")
    return float(total_capital / rwa)


def loss_absorption_capacity(total_capital: float, rwa: float, minimum_ratio: float) -> float:
    """
    How much capital can be lost before CAR falls to the regulatory minimum.

    This translates a ratio into a dollar figure, which is the form a board
    actually understands: not "we are at 14.45%" but "we can absorb $51m of
    losses before we are in breach".
    """
    return float(total_capital - minimum_ratio * rwa)


# =============================================================================
# Result container
# =============================================================================

@dataclass
class CapitalRiskResult:
    car: float
    tier1_ratio: float
    total_capital_musd: float
    tier1_capital_musd: float
    tier2_capital_musd: float
    rwa_musd: float
    total_exposure_musd: float
    rwa_density: float
    loss_absorption_musd: float
    buffer_headroom_musd: float
    rwa_by_asset_class: dict[str, float] = field(default_factory=dict)
    exposure_by_asset_class: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def headline(self) -> str:
        return f"CAR: {self.car:.2%} (Tier 1: {self.tier1_ratio:.2%})"


# =============================================================================
# Orchestration
# =============================================================================

def compute_capital_risk(data: dict, cfg: dict) -> CapitalRiskResult:
    """
    Compute CAR from the risk-weighted exposures produced by the SQL join.

    RWA density (RWA / total exposure) is worth watching: it summarises how
    risky the book is per dollar lent. A density of 0.5 says half the balance
    sheet effectively counts as full-risk exposure.
    """
    thresholds = cfg["thresholds"]

    rwa_table: pd.DataFrame = data["rwa_by_asset_class"]
    capital = data["capital_position"]

    tier1 = float(capital["tier1_capital"])
    tier2 = float(capital["tier2_capital"])
    total_capital = tier1 + tier2

    rwa = risk_weighted_assets(
        rwa_table["exposure"].to_numpy(), rwa_table["risk_weight"].to_numpy()
    )
    total_exposure = float(rwa_table["exposure"].sum())

    car = capital_adequacy_ratio(total_capital, rwa)

    return CapitalRiskResult(
        car=car,
        tier1_ratio=capital_adequacy_ratio(tier1, rwa),
        total_capital_musd=total_capital,
        tier1_capital_musd=tier1,
        tier2_capital_musd=tier2,
        rwa_musd=rwa,
        total_exposure_musd=total_exposure,
        rwa_density=rwa / total_exposure if total_exposure else 0.0,
        loss_absorption_musd=loss_absorption_capacity(
            total_capital, rwa, thresholds["car_min"]
        ),
        buffer_headroom_musd=loss_absorption_capacity(
            total_capital, rwa, thresholds["car_with_buffer"]
        ),
        rwa_by_asset_class={
            str(r.asset_class): float(r.rwa) for r in rwa_table.itertuples()
        },
        exposure_by_asset_class={
            str(r.asset_class): float(r.exposure) for r in rwa_table.itertuples()
        },
    )
