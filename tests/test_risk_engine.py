"""
Unit tests for the risk engine.

METHODOLOGY — WHY THESE NUMBERS
--------------------------------
Every expected value below was computed BY HAND before the code was run.
That direction matters. Running the code and pasting whatever it printed
would produce tests that pass forever while proving nothing: they would
lock in a bug just as happily as they lock in correct behaviour.

Each golden test therefore shows its arithmetic in the docstring, so the
expected value can be checked without trusting the implementation.

Three kinds of test here:
  1. GOLDEN VALUE — exact hand-computed arithmetic
  2. PROPERTY     — relationships that must hold for any inputs
                    (more volatility must mean more VaR, always)
  3. GUARD        — invalid inputs must raise, not silently return nonsense
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from risk_engine.capital_risk import (
    capital_adequacy_ratio,
    loss_absorption_capacity,
    risk_weighted_assets,
)
from risk_engine.credit_risk import expected_loss, gini_from_auc, ks_statistic
from risk_engine.interest_rate_risk import (
    delta_economic_value_of_equity,
    duration_gap,
)
from risk_engine.liquidity_risk import (
    haircut_value,
    liquidity_coverage_ratio,
    max_deposit_runoff_before_breach,
)
from risk_engine.market_risk import backtest_exceptions, parametric_var


# =============================================================================
# MARKET RISK
# =============================================================================

class TestMarketRisk:

    def test_var_at_95_one_day_equals_z_score(self):
        """
        With volatility = 1.0 and a 1-day horizon, VaR collapses to the
        z-score itself:  VaR = 1.6449 x 1.0 x sqrt(1) = 1.6449

        1.6449 is the standard normal 95th percentile from statistical
        tables — a value independent of this codebase.
        """
        assert parametric_var(1.0, 0.95, 1) == pytest.approx(1.644854, abs=1e-6)

    def test_var_at_99_one_day_equals_z_score(self):
        """VaR = 2.3263 x 1.0 x sqrt(1) = 2.3263 (99th percentile)."""
        assert parametric_var(1.0, 0.99, 1) == pytest.approx(2.326348, abs=1e-6)

    def test_var_golden_value(self):
        """
        Worked example:
            sigma = $2.0m daily, 99% confidence, 10-day holding period
            VaR = 2.326348 x 2.0 x sqrt(10)
                = 2.326348 x 2.0 x 3.162278
                = $14.7131m
        """
        assert parametric_var(2.0, 0.99, 10) == pytest.approx(14.7131, abs=1e-4)

    def test_square_root_of_time_scaling(self):
        """
        The 10-day VaR must be exactly sqrt(10) times the 1-day VaR.
        This is the scaling rule, and it is worth testing explicitly
        because it is the assumption most often applied without thought.
        """
        one_day = parametric_var(3.0, 0.99, 1)
        ten_day = parametric_var(3.0, 0.99, 10)
        assert ten_day == pytest.approx(one_day * math.sqrt(10))

    def test_var_rises_with_volatility(self):
        """PROPERTY: more volatile book, more risk. Must hold universally."""
        assert parametric_var(5.0, 0.99, 10) > parametric_var(2.0, 0.99, 10)

    def test_var_rises_with_confidence(self):
        """PROPERTY: a more extreme quantile must give a larger loss."""
        assert parametric_var(2.0, 0.99, 10) > parametric_var(2.0, 0.95, 10)

    def test_zero_volatility_gives_zero_var(self):
        """A book that never moves cannot lose money."""
        assert parametric_var(0.0, 0.99, 10) == 0.0

    def test_backtest_counts_exceptions(self):
        """
        Losses of 1, 2, 3, 10, 20 against a VaR of 5.
        Only 10 and 20 exceed it, so 2 exceptions out of 5 days = 40%.
        (P&L is negated: a loss of 10 is a P&L of -10.)
        """
        pnl = pd.Series([-1.0, -2.0, -3.0, -10.0, -20.0])
        count, rate = backtest_exceptions(pnl, one_day_var=5.0)
        assert count == 2
        assert rate == pytest.approx(0.4)

    @pytest.mark.parametrize(
        "vol,conf,days",
        [(-1.0, 0.99, 10), (1.0, 0.0, 10), (1.0, 1.0, 10), (1.0, 0.99, 0)],
    )
    def test_invalid_inputs_raise(self, vol, conf, days):
        """GUARD: bad inputs must fail loudly, not return a plausible number."""
        with pytest.raises(ValueError):
            parametric_var(vol, conf, days)


# =============================================================================
# CREDIT RISK
# =============================================================================

class TestCreditRisk:

    def test_expected_loss_golden_value(self):
        """
        Two loans:
            A: PD 2%,  LGD 45%, EAD $1,000,000 -> 0.02 x 0.45 x 1,000,000 = $9,000
            B: PD 10%, LGD 45%, EAD $500,000   -> 0.10 x 0.45 x   500,000 = $22,500
            Total expected loss                                           = $31,500
        """
        result = expected_loss([0.02, 0.10], 0.45, [1_000_000, 500_000])
        assert result == pytest.approx(31_500.0)

    def test_expected_loss_single_exposure(self):
        """PD 5% x LGD 40% x EAD $200,000 = $4,000."""
        assert expected_loss(0.05, 0.40, 200_000) == pytest.approx(4_000.0)

    def test_zero_pd_gives_zero_loss(self):
        """A borrower who never defaults produces no expected loss."""
        assert expected_loss([0.0, 0.0], 0.45, [1e6, 1e6]) == 0.0

    def test_full_loss_when_pd_and_lgd_are_one(self):
        """PD 100% and LGD 100% means the entire exposure is lost."""
        assert expected_loss(1.0, 1.0, 750_000) == pytest.approx(750_000.0)

    def test_expected_loss_scales_linearly_with_lgd(self):
        """
        PROPERTY: doubling LGD doubles expected loss. Linearity is the whole
        reason a supervisory LGD assumption is usable — its effect on the
        answer is transparent.
        """
        base = expected_loss([0.03], 0.30, [1e6])
        double = expected_loss([0.03], 0.60, [1e6])
        assert double == pytest.approx(2 * base)

    def test_gini_conversion(self):
        """
        Gini = 2 x AUC - 1.
            AUC 0.50 (no skill)  -> 0.0
            AUC 0.75             -> 0.5
            AUC 1.00 (perfect)   -> 1.0
        """
        assert gini_from_auc(0.50) == pytest.approx(0.0)
        assert gini_from_auc(0.75) == pytest.approx(0.5)
        assert gini_from_auc(1.00) == pytest.approx(1.0)

    def test_ks_is_one_for_perfect_separation(self):
        """A score that separates the classes completely has KS = 1."""
        y_true = np.array([0, 0, 1, 1])
        y_score = np.array([0.1, 0.2, 0.8, 0.9])
        assert ks_statistic(y_true, y_score) == pytest.approx(1.0)

    def test_ks_is_zero_for_useless_score(self):
        """A constant score cannot separate anything, so KS = 0."""
        y_true = np.array([0, 1, 0, 1])
        y_score = np.array([0.5, 0.5, 0.5, 0.5])
        assert ks_statistic(y_true, y_score) == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "pd_val,lgd,ead",
        [(1.5, 0.45, 1e6), (-0.1, 0.45, 1e6), (0.05, 1.5, 1e6), (0.05, 0.45, -1e6)],
    )
    def test_invalid_inputs_raise(self, pd_val, lgd, ead):
        """GUARD: probabilities outside [0,1] and negative exposures."""
        with pytest.raises(ValueError):
            expected_loss(pd_val, lgd, ead)


# =============================================================================
# CAPITAL RISK
# =============================================================================

class TestCapitalRisk:

    def test_rwa_golden_value(self):
        """
        Three exposures under simplified Basel weights:
            govt bond      $100m x 0%   = $  0m
            mortgage       $200m x 50%  = $100m
            corporate loan $300m x 100% = $300m
            RWA                          = $400m

        Note $600m of exposure becomes $400m of RWA. That gap is the entire
        point of risk weighting.
        """
        assert risk_weighted_assets([100, 200, 300], [0.0, 0.5, 1.0]) == pytest.approx(400.0)

    def test_car_golden_value(self):
        """$40m capital / $400m RWA = 10.00%."""
        assert capital_adequacy_ratio(40.0, 400.0) == pytest.approx(0.10)

    def test_car_at_regulatory_minimum(self):
        """$32m / $400m = 8.00%, exactly the Basel III minimum."""
        assert capital_adequacy_ratio(32.0, 400.0) == pytest.approx(0.08)

    def test_zero_risk_weight_assets_add_no_rwa(self):
        """
        A bank holding only government bonds has zero RWA regardless of
        size — the reason a sovereign-only balance sheet needs no capital
        under this framework, and a well-known criticism of it.
        """
        assert risk_weighted_assets([1000, 5000], [0.0, 0.0]) == 0.0

    def test_loss_absorption_golden_value(self):
        """
        Capital $40m, RWA $400m, minimum 8%.
        Required capital = 0.08 x 400 = $32m
        Absorbable loss  = 40 - 32    = $8m
        """
        assert loss_absorption_capacity(40.0, 400.0, 0.08) == pytest.approx(8.0)

    def test_loss_absorption_negative_when_already_breached(self):
        """
        Capital $30m against $400m RWA is 7.5% — already below the 8%
        minimum. The shortfall must come back negative ($30m - $32m),
        signalling a capital raise is needed rather than reporting zero.
        """
        assert loss_absorption_capacity(30.0, 400.0, 0.08) == pytest.approx(-2.0)

    def test_car_falls_as_rwa_rises(self):
        """PROPERTY: same capital against a riskier book means a lower ratio."""
        assert capital_adequacy_ratio(40.0, 500.0) < capital_adequacy_ratio(40.0, 400.0)

    def test_invalid_inputs_raise(self):
        """GUARD: zero RWA would divide by zero; mismatched arrays are a bug."""
        with pytest.raises(ValueError):
            capital_adequacy_ratio(40.0, 0.0)
        with pytest.raises(ValueError):
            risk_weighted_assets([100, 200], [0.5])
        with pytest.raises(ValueError):
            risk_weighted_assets([-100], [0.5])


# =============================================================================
# LIQUIDITY RISK
# =============================================================================

class TestLiquidityRisk:

    def test_lcr_golden_value(self):
        """$325m HQLA / $260m outflows = 125.00%."""
        assert liquidity_coverage_ratio(325.0, 260.0) == pytest.approx(1.25)

    def test_lcr_at_regulatory_minimum(self):
        """Equal HQLA and outflows is exactly 100% — the minimum."""
        assert liquidity_coverage_ratio(300.0, 300.0) == pytest.approx(1.0)

    def test_haircut_golden_value(self):
        """$250m of government bonds at a 2% haircut is worth $245m."""
        assert haircut_value(250.0, 0.02) == pytest.approx(245.0)

    def test_zero_haircut_preserves_value(self):
        """Cash takes no haircut — it is already cash."""
        assert haircut_value(80.0, 0.0) == pytest.approx(80.0)

    def test_baseline_lcr_from_config_assumptions(self):
        """
        The full baseline calculation, by hand:

          HQLA:      cash          $80m x (1 - 0.00) = $ 80m
                     govt bonds   $250m x (1 - 0.02) = $245m
                                                       -------
                                                       $325m
          Outflows:  retail deposits $1080m x 10%    = $108m
                     wholesale        $120m x 100%   = $120m
                     short-term        $40m x 100%   = $ 40m
                                                       -------
                                                       $268m
          LCR = 325 / 268 = 121.27%
        """
        hqla = haircut_value(80.0, 0.0) + haircut_value(250.0, 0.02)
        outflows = 1080.0 * 0.10 + 120.0 * 1.00 + 40.0 * 1.00
        assert hqla == pytest.approx(325.0)
        assert outflows == pytest.approx(268.0)
        assert liquidity_coverage_ratio(hqla, outflows) == pytest.approx(1.2127, abs=1e-4)

    def test_max_runoff_before_breach_golden_value(self):
        """
        At what deposit runoff does LCR hit exactly 100%?

          Breaking outflows = HQLA / 1.0 = $325m
          Non-deposit outflows              = $160m
          Deposit outflow available         = $165m
          As a rate of $1080m of deposits   = 15.28%

        So the bank survives a 15% run and fails somewhere past that.
        """
        rate = max_deposit_runoff_before_breach(
            hqla=325.0, retail_deposits=1080.0, other_outflows=160.0, minimum_lcr=1.0
        )
        assert rate == pytest.approx(0.152778, abs=1e-6)

    def test_max_runoff_is_zero_when_already_breached(self):
        """
        If non-deposit outflows alone already exceed HQLA, no runoff rate
        saves the bank. Must clamp at zero rather than return a negative.
        """
        rate = max_deposit_runoff_before_breach(
            hqla=100.0, retail_deposits=1000.0, other_outflows=200.0, minimum_lcr=1.0
        )
        assert rate == 0.0

    def test_lcr_falls_as_outflows_rise(self):
        """PROPERTY: a harsher stress must produce a weaker ratio."""
        assert liquidity_coverage_ratio(325.0, 400.0) < liquidity_coverage_ratio(325.0, 268.0)

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            liquidity_coverage_ratio(325.0, 0.0)
        with pytest.raises(ValueError):
            haircut_value(250.0, 1.5)


# =============================================================================
# INTEREST RATE RISK
# =============================================================================

class TestInterestRateRisk:

    def test_duration_gap_golden_value(self):
        """
        Assets $1000m at duration 4.0 years
        Liabilities $900m at duration 2.0 years

            DGAP = 4.0 - (900/1000) x 2.0
                 = 4.0 - 0.9 x 2.0
                 = 4.0 - 1.8
                 = 2.2 years
        """
        assert duration_gap(4.0, 2.0, 1000.0, 900.0) == pytest.approx(2.2)

    def test_delta_eve_golden_value(self):
        """
        DGAP 2.2 years, assets $1000m, +100bps:
            dEVE = -2.2 x 1000 x 0.01 = -$22.0m
        Negative: a positive gap loses value when rates rise.
        """
        assert delta_economic_value_of_equity(2.2, 1000.0, 100) == pytest.approx(-22.0)

    def test_falling_rates_gain_value_with_positive_gap(self):
        """The mirror image: -100bps with the same gap gains $22.0m."""
        assert delta_economic_value_of_equity(2.2, 1000.0, -100) == pytest.approx(22.0)

    def test_zero_gap_is_immunised(self):
        """
        A bank with a zero duration gap is immunised against small parallel
        moves — no value change in either direction.
        """
        assert delta_economic_value_of_equity(0.0, 1000.0, 200) == pytest.approx(0.0)

    def test_negative_gap_gains_when_rates_rise(self):
        """
        Liability-sensitive bank (liabilities reprice more slowly).
            DGAP = 1.0 - (900/1000) x 3.0 = 1.0 - 2.7 = -1.7 years
            dEVE = -(-1.7) x 1000 x 0.01  = +$17.0m
        """
        dgap = duration_gap(1.0, 3.0, 1000.0, 900.0)
        assert dgap == pytest.approx(-1.7)
        assert delta_economic_value_of_equity(dgap, 1000.0, 100) == pytest.approx(17.0)

    def test_leverage_adjustment_matters(self):
        """
        Without the leverage term the gap would be 4.0 - 2.0 = 2.0.
        With liabilities at 90% of assets it is 2.2. Ignoring leverage
        UNDERSTATES the gap, so the test pins the adjusted value.
        """
        assert duration_gap(4.0, 2.0, 1000.0, 900.0) > 4.0 - 2.0

    def test_delta_eve_scales_linearly_with_shock(self):
        """PROPERTY: doubling the shock doubles the value change."""
        small = delta_economic_value_of_equity(2.0, 1000.0, 100)
        large = delta_economic_value_of_equity(2.0, 1000.0, 200)
        assert large == pytest.approx(2 * small)

    def test_invalid_inputs_raise(self):
        with pytest.raises(ValueError):
            duration_gap(4.0, 2.0, 0.0, 900.0)
        with pytest.raises(ValueError):
            duration_gap(-4.0, 2.0, 1000.0, 900.0)
        with pytest.raises(ValueError):
            delta_economic_value_of_equity(2.0, 0.0, 100)
