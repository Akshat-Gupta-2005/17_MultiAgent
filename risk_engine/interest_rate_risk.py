"""
INTEREST RATE RISK — Duration Gap and change in Economic Value of Equity

    DGAP  = D_assets - (Liabilities / Assets) x D_liabilities
    dEVE ~= -DGAP x Assets x d_rate

DURATION IN ONE LINE
--------------------
Duration is how much something's value moves when interest rates move. A
5-year duration means roughly a 5% loss in value per 1% rise in rates. It is
a sensitivity, not a maturity.

WHY BANKS HAVE THIS RISK AT ALL
--------------------------------
Banks borrow short and lend long: deposits repayable on demand fund
mortgages lasting decades. That mismatch is not a mistake, it is the
business model — the bank earns the spread between short and long rates for
carrying it. But it means a rate rise cuts the value of the assets by more
than the value of the liabilities, and the difference comes straight out of
equity. A positive duration gap says exactly that: the bank loses economic
value when rates rise.

The (Liabilities / Assets) term is the leverage adjustment. There are fewer
liability dollars than asset dollars, so a year of liability duration
offsets less than a year of asset duration.

TWO HONEST LIMITATIONS
-----------------------
1. NO CONVEXITY. Duration is a first-order approximation — it assumes the
   price/rate relationship is a straight line when it is really a curve.
   For a 100bp move the error is small; for a 500bp move it materially
   overstates losses. Flagged in config as `include_convexity: false`
   rather than quietly ignored.

2. PARALLEL SHOCKS ONLY. This assumes every rate on the curve moves by the
   same amount. Real curves twist and flatten, and a bank can be hedged
   against a parallel shift while badly exposed to a flattening.

dEVE is a VALUE measure — what the balance sheet is worth today. Regulators
also require dNII, an EARNINGS measure covering the next 12 months. A bank
can look fine on one and poor on the other; only dEVE is computed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import pandas as pd


# =============================================================================
# Pure formulas
# =============================================================================

def duration_gap(
    asset_duration: float,
    liability_duration: float,
    total_assets: float,
    total_liabilities: float,
) -> float:
    """
    Leverage-adjusted duration gap, in years.

    Positive: assets reprice more slowly than liabilities, so the bank loses
    economic value when rates RISE. Negative is the reverse. Zero means
    immunised against small parallel moves.
    """
    if total_assets <= 0:
        raise ValueError("Total assets must be positive")
    if total_liabilities < 0:
        raise ValueError("Total liabilities cannot be negative")
    if asset_duration < 0 or liability_duration < 0:
        raise ValueError("Durations cannot be negative")

    return float(asset_duration - (total_liabilities / total_assets) * liability_duration)


def delta_economic_value_of_equity(
    dgap: float,
    total_assets: float,
    rate_shock_bps: float,
) -> float:
    """
    Change in economic value of equity for a parallel rate shock.

    Returned SIGNED: negative is a loss of value. A positive duration gap
    with a positive (upward) rate shock produces a negative number.
    """
    if total_assets <= 0:
        raise ValueError("Total assets must be positive")
    return float(-dgap * total_assets * (rate_shock_bps / 10_000.0))


# =============================================================================
# Result container
# =============================================================================

@dataclass
class InterestRateRiskResult:
    duration_gap_years: float
    delta_eve_musd: float
    rate_shock_bps: float
    asset_duration_years: float
    liability_duration_years: float
    total_assets_musd: float
    total_liabilities_musd: float
    leverage_ratio: float
    delta_eve_by_scenario: dict[str, float] = field(default_factory=dict)
    duration_contribution: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def headline(self) -> str:
        return (
            f"Duration gap: {self.duration_gap_years:.3f} yrs, "
            f"dEVE @ +{self.rate_shock_bps:.0f}bps: ${self.delta_eve_musd:,.2f}m"
        )


# =============================================================================
# Orchestration
# =============================================================================

def compute_interest_rate_risk(data: dict, cfg: dict) -> InterestRateRiskResult:
    """
    Compute the duration gap and dEVE from SQL-aggregated durations.

    Several shock sizes are reported, not just the configured one. A single
    number invites the question "and if it were bigger?", and the answer is
    cheap to provide. The +/-200bps pair is the Basel IRRBB outlier test.
    """
    shock_bps = cfg["interest_rate_risk"]["rate_shock_bps"]

    durations: pd.DataFrame = data["duration_by_side"].set_index("side")
    items: pd.DataFrame = data["rate_sensitive_items"]

    assets = float(durations.loc["asset", "total_amount"])
    liabilities = float(durations.loc["liability", "total_amount"])
    d_assets = float(durations.loc["asset", "weighted_duration"])
    d_liabs = float(durations.loc["liability", "weighted_duration"])

    dgap = duration_gap(d_assets, d_liabs, assets, liabilities)

    scenarios = {}
    for bps in (-200, -100, 100, 200, 300):
        label = f"{bps:+d}bps"
        scenarios[label] = delta_economic_value_of_equity(dgap, assets, bps)

    # Which balance sheet items drive the gap. Duration-dollars (amount x
    # duration) is the right unit: a large short-duration item can matter
    # more than a small long-duration one.
    contribution = {
        str(r.item_name): float(r.duration_dollars) for r in items.itertuples()
    }

    return InterestRateRiskResult(
        duration_gap_years=dgap,
        delta_eve_musd=delta_economic_value_of_equity(dgap, assets, shock_bps),
        rate_shock_bps=float(shock_bps),
        asset_duration_years=d_assets,
        liability_duration_years=d_liabs,
        total_assets_musd=assets,
        total_liabilities_musd=liabilities,
        leverage_ratio=liabilities / assets,
        delta_eve_by_scenario=scenarios,
        duration_contribution=contribution,
    )
