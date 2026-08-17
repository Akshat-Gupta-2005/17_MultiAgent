"""
LIQUIDITY RISK — Liquidity Coverage Ratio (LCR)

    LCR = High-Quality Liquid Assets / Net cash outflows over 30 stressed days

The question: if funding dried up tomorrow, could the bank survive 30 days
on its own liquid assets — without a central bank facility and without
dumping loans at fire-sale prices? Minimum is 100%.

SOLVENCY IS NOT LIQUIDITY
--------------------------
This is the distinction that makes liquidity risk its own discipline. A bank
can be solvent — assets genuinely worth more than liabilities — and still
fail, because its assets are 30-year mortgages and its liabilities are
deposits withdrawable this afternoon. Silicon Valley Bank in 2023 is the
canonical example: it did not fail because its bonds were worthless, it
failed because it could not turn them into cash fast enough at a price that
did not destroy its capital.

THE STRESS ASSUMPTIONS ARE THE WHOLE MODEL
-------------------------------------------
LCR is arithmetic; the judgement is entirely in the runoff rates:

  * Retail deposits are sticky — insured, granular, held by people who do
    not watch bank balance sheets. Basel assumes 5% run for stable deposits.
    Config uses 10%, deliberately harsher: SVB lost a quarter of its
    deposits in a day, because a bank run is now a group chat and an app.

  * Wholesale funding is assumed to run 100%. Professional counterparties
    are informed, uninsured, and have no reason to be loyal.

  * HQLA takes haircuts. Government bonds are liquid, but forced selling
    into a stressed market does not clear at par.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict


# =============================================================================
# Pure formulas
# =============================================================================

def liquidity_coverage_ratio(hqla: float, net_outflows: float) -> float:
    """LCR = HQLA / net stressed outflows."""
    if net_outflows <= 0:
        raise ValueError("Net outflows must be positive")
    if hqla < 0:
        raise ValueError("HQLA cannot be negative")
    return float(hqla / net_outflows)


def haircut_value(amount: float, haircut: float) -> float:
    """Post-haircut value of a liquid asset."""
    if not 0.0 <= haircut <= 1.0:
        raise ValueError("Haircut must lie in [0, 1]")
    if amount < 0:
        raise ValueError("Amount cannot be negative")
    return float(amount * (1.0 - haircut))


def max_deposit_runoff_before_breach(
    hqla: float,
    retail_deposits: float,
    other_outflows: float,
    minimum_lcr: float,
) -> float:
    """
    The deposit runoff rate at which LCR falls exactly to its minimum.

    Solves  hqla / (runoff * deposits + other) = minimum_lcr  for runoff.

    A ratio tells you where you stand; this tells you how far you can be
    pushed. It is the same idea as reverse stress testing — instead of
    asking "what happens under this shock?", ask "what shock breaks us?"
    """
    if retail_deposits <= 0:
        raise ValueError("Retail deposits must be positive")
    if minimum_lcr <= 0:
        raise ValueError("Minimum LCR must be positive")

    breaking_outflows = hqla / minimum_lcr
    return float(max(0.0, (breaking_outflows - other_outflows) / retail_deposits))


# =============================================================================
# Result container
# =============================================================================

@dataclass
class LiquidityRiskResult:
    lcr: float
    hqla_musd: float
    net_outflows_musd: float
    surplus_musd: float
    retail_deposit_runoff_rate: float
    max_survivable_runoff_rate: float
    hqla_components: dict[str, float] = field(default_factory=dict)
    outflow_components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def headline(self) -> str:
        return f"LCR: {self.lcr:.2%} (HQLA ${self.hqla_musd:,.1f}m vs outflows ${self.net_outflows_musd:,.1f}m)"


# =============================================================================
# Orchestration
# =============================================================================

def compute_liquidity_risk(data: dict, cfg: dict) -> LiquidityRiskResult:
    """Compute LCR under the stress assumptions in config."""
    stress = cfg["liquidity_risk"]["stress"]
    minimum_lcr = cfg["thresholds"]["lcr_min"]

    liq = data["liquidity_position"]

    cash_after_haircut = haircut_value(
        float(liq["cash_and_equivalents"]), stress["cash_haircut"]
    )
    bonds_after_haircut = haircut_value(
        float(liq["govt_bonds_hqla"]), stress["govt_bond_haircut"]
    )
    hqla = cash_after_haircut + bonds_after_haircut

    deposit_outflow = float(liq["retail_deposits"]) * stress["retail_deposit_runoff"]
    wholesale_outflow = float(liq["wholesale_funding"]) * stress["wholesale_funding_runoff"]
    short_term_outflow = (
        float(liq["short_term_liabilities"]) * stress["short_term_liability_runoff"]
    )
    net_outflows = deposit_outflow + wholesale_outflow + short_term_outflow

    lcr = liquidity_coverage_ratio(hqla, net_outflows)

    return LiquidityRiskResult(
        lcr=lcr,
        hqla_musd=hqla,
        net_outflows_musd=net_outflows,
        surplus_musd=hqla - minimum_lcr * net_outflows,
        retail_deposit_runoff_rate=stress["retail_deposit_runoff"],
        max_survivable_runoff_rate=max_deposit_runoff_before_breach(
            hqla=hqla,
            retail_deposits=float(liq["retail_deposits"]),
            other_outflows=wholesale_outflow + short_term_outflow,
            minimum_lcr=minimum_lcr,
        ),
        hqla_components={
            "cash": cash_after_haircut,
            "govt_bonds": bonds_after_haircut,
        },
        outflow_components={
            "retail_deposits": deposit_outflow,
            "wholesale_funding": wholesale_outflow,
            "short_term_liabilities": short_term_outflow,
        },
    )
