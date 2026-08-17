"""
MARKET RISK — Value at Risk (VaR)

The question VaR answers: "On a bad day, how much could the trading book
lose?" Pick a confidence level and a horizon; VaR is the loss you expect to
exceed only (1 - confidence) of the time.

    VaR = z * sigma_daily * sqrt(holding_period)

where z is the normal quantile at the chosen confidence and sigma_daily is
the standard deviation of the portfolio's daily P&L.

WHAT THIS METHOD ASSUMES, AND WHERE IT FAILS
--------------------------------------------
Parametric VaR assumes daily P&L is normally distributed. It is not. Real
markets produce far more extreme days than a normal distribution allows —
fat tails — so parametric VaR systematically understates crisis losses.

Rather than bury that, `backtest_exceptions()` measures it: it counts how
often the actual daily loss exceeded the 1-day VaR. At 99% confidence you
expect roughly 1 exception per 100 days. Materially more means the normal
assumption is failing on this data. This is the Basel "traffic light"
backtest in miniature, and it is the honest way to present a VaR number.

VaR also says nothing about how bad losses are BEYOND the threshold. That is
Expected Shortfall, which regulators moved to under FRTB for exactly this
reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from scipy.stats import norm


# =============================================================================
# Pure formula — no database, no config, fully unit-testable
# =============================================================================

def parametric_var(
    pnl_volatility: float,
    confidence_level: float,
    holding_period_days: int,
) -> float:
    """
    Parametric (variance-covariance) VaR.

    Returned as a POSITIVE number representing a loss, which is the market
    convention: "VaR is 1.8m" means "we could lose 1.8m", not "-1.8m".

    The sqrt(time) scaling assumes returns are independent across days. If
    markets trend or mean-revert, that assumption breaks — another reason a
    10-day number is a modelling convenience, not a measurement.
    """
    if pnl_volatility < 0:
        raise ValueError("Volatility cannot be negative")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("Confidence level must be strictly between 0 and 1")
    if holding_period_days < 1:
        raise ValueError("Holding period must be at least 1 day")

    z_score = norm.ppf(confidence_level)
    return float(z_score * pnl_volatility * np.sqrt(holding_period_days))


def backtest_exceptions(
    daily_pnl: pd.Series,
    one_day_var: float,
) -> tuple[int, float]:
    """
    Count days where the realised loss exceeded the 1-day VaR.

    Returns (exception_count, exception_rate). Compare the rate against
    (1 - confidence): at 99% you expect ~1%. Substantially more means the
    model is understating risk.
    """
    losses = -daily_pnl.dropna()
    exceptions = int((losses > one_day_var).sum())
    return exceptions, float(exceptions / len(losses)) if len(losses) else 0.0


# =============================================================================
# Result container
# =============================================================================

@dataclass
class MarketRiskResult:
    var_musd: float
    confidence_level: float
    holding_period_days: int
    portfolio_value_musd: float
    daily_pnl_volatility_musd: float
    annualised_volatility_pct: float
    standalone_var_by_class: dict[str, float] = field(default_factory=dict)
    sum_standalone_var_musd: float = 0.0
    diversification_benefit_musd: float = 0.0
    diversification_benefit_pct: float = 0.0
    worst_actual_day_musd: float = 0.0
    backtest_exceptions: int = 0
    backtest_exception_rate: float = 0.0
    backtest_expected_rate: float = 0.0
    observations: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def headline(self) -> str:
        return (
            f"VaR ({self.confidence_level:.0%}, {self.holding_period_days}-day): "
            f"${self.var_musd:,.2f}m"
        )


# =============================================================================
# Orchestration
# =============================================================================

def compute_market_risk(data: dict, cfg: dict) -> MarketRiskResult:
    """
    Compute portfolio VaR from the daily P&L series produced by the SQL layer.

    A note on diversification: the portfolio VaR here is computed from the
    AGGREGATED daily P&L series, which automatically captures correlation
    between asset classes. Summing each asset class's standalone VaR would
    implicitly assume they all move together, and overstate risk. The gap
    between the two is the diversification benefit — a real economic effect
    and the reason banks do not hold one asset.
    """
    mr_cfg = cfg["market_risk"]
    confidence = mr_cfg["confidence_level"]
    holding_days = mr_cfg["holding_period_days"]
    trading_days = mr_cfg["trading_days_per_year"]

    pnl_long = data["pnl_by_asset_class"]
    book = data["trading_book_value"]
    portfolio_value = float(book["market_value"].sum())

    # Wide format: one column per asset class, one row per date.
    pnl_wide = pnl_long.pivot(index="trade_date", columns="asset_class", values="pnl").fillna(0.0)
    portfolio_pnl = pnl_wide.sum(axis=1)

    # ddof=1 (sample standard deviation): these 499 days are a SAMPLE of
    # possible market outcomes, not the entire population of them.
    portfolio_vol = float(portfolio_pnl.std(ddof=1))
    portfolio_var = parametric_var(portfolio_vol, confidence, holding_days)

    standalone = {
        str(cls): parametric_var(float(pnl_wide[cls].std(ddof=1)), confidence, holding_days)
        for cls in pnl_wide.columns
    }
    sum_standalone = float(sum(standalone.values()))
    benefit = sum_standalone - portfolio_var

    one_day_var = parametric_var(portfolio_vol, confidence, 1)
    exceptions, exception_rate = backtest_exceptions(portfolio_pnl, one_day_var)

    annualised_vol_pct = (
        portfolio_vol * np.sqrt(trading_days) / portfolio_value if portfolio_value else 0.0
    )

    return MarketRiskResult(
        var_musd=portfolio_var,
        confidence_level=confidence,
        holding_period_days=holding_days,
        portfolio_value_musd=portfolio_value,
        daily_pnl_volatility_musd=portfolio_vol,
        annualised_volatility_pct=float(annualised_vol_pct),
        standalone_var_by_class=standalone,
        sum_standalone_var_musd=sum_standalone,
        diversification_benefit_musd=float(benefit),
        diversification_benefit_pct=float(benefit / sum_standalone) if sum_standalone else 0.0,
        worst_actual_day_musd=float(portfolio_pnl.min()),
        backtest_exceptions=exceptions,
        backtest_exception_rate=exception_rate,
        backtest_expected_rate=1.0 - confidence,
        observations=int(len(portfolio_pnl)),
    )
