"""
The risk calculation engine.

Five independent modules, one per risk type. None of them import each other:
that independence is what allows the LangGraph orchestration layer to run
all five in parallel, and it is why each can be tested in isolation.

Every module follows the same shape:
  * pure formula functions  — no database, no config, directly unit-testable
  * a `compute_*` function  — takes loaded data plus config, returns a result
  * a result dataclass      — with `.to_dict()` for passing through graph state
"""

from risk_engine.capital_risk import compute_capital_risk
from risk_engine.credit_risk import compute_credit_risk
from risk_engine.interest_rate_risk import compute_interest_rate_risk
from risk_engine.liquidity_risk import compute_liquidity_risk
from risk_engine.market_risk import compute_market_risk

__all__ = [
    "compute_market_risk",
    "compute_credit_risk",
    "compute_capital_risk",
    "compute_liquidity_risk",
    "compute_interest_rate_risk",
]
