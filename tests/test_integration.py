"""
Integration tests — the whole engine against the real generated database.

The unit tests prove each formula is arithmetically right. These prove the
formulas are wired to the right data, and that the results mean what the
README claims they mean.

The most important test in this file is `test_auc_is_honest`. It asserts the
credit model is NOT too good, which looks backwards until you remember how
the labels were generated. An AUC above ~0.90 would mean the latent factor
had stopped doing its job and the model was recovering its own generating
process. That is a silent failure — everything would still run, the number
would just be a lie. So it is asserted against.
"""

from __future__ import annotations

import json

import pytest

from core.config import load_config
from core.db import DatabaseMissingError
from data.queries import load_all
from risk_engine import (
    compute_capital_risk,
    compute_credit_risk,
    compute_interest_rate_risk,
    compute_liquidity_risk,
    compute_market_risk,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def data():
    try:
        return load_all()
    except DatabaseMissingError:
        pytest.skip("bank.db not generated — run: python data/generate_data.py")


@pytest.fixture(scope="module")
def results(data, cfg):
    return {
        "market": compute_market_risk(data, cfg),
        "credit": compute_credit_risk(data, cfg),
        "capital": compute_capital_risk(data, cfg),
        "liquidity": compute_liquidity_risk(data, cfg),
        "rates": compute_interest_rate_risk(data, cfg),
    }


# =============================================================================
# The balance sheet must hold together
# =============================================================================

class TestBalanceSheetIntegrity:

    def test_assets_and_liabilities_tie_out(self, results):
        """Assets $1,510m, liabilities $1,385m, equity $125m — by construction."""
        rates = results["rates"]
        assert rates.total_assets_musd == pytest.approx(1510.0, abs=0.01)
        assert rates.total_liabilities_musd == pytest.approx(1385.0, abs=0.01)
        assert rates.total_assets_musd - rates.total_liabilities_musd == pytest.approx(125.0, abs=0.01)

    def test_loan_book_totals_one_billion(self, results):
        assert results["credit"].loan_book_musd == pytest.approx(1000.0, abs=0.01)

    def test_trading_book_totals_target(self, results):
        assert results["market"].portfolio_value_musd == pytest.approx(120.0, abs=0.01)

    def test_rwa_is_less_than_exposure(self, results):
        """
        RWA must sit below total exposure, because no weight exceeds 100%
        and several are zero. If RWA ever exceeded exposure, a weight would
        have been mis-entered.
        """
        capital = results["capital"]
        assert 0 < capital.rwa_musd < capital.total_exposure_musd


# =============================================================================
# Every result must survive the trip into graph state and the audit log
# =============================================================================

class TestSerialisability:

    @pytest.mark.parametrize(
        "key", ["market", "credit", "capital", "liquidity", "rates"]
    )
    def test_results_are_json_serialisable(self, results, key):
        """
        LangGraph state and the JSONL audit log both require plain JSON.
        numpy scalars pass silently through arithmetic and then fail here —
        so this test exists to catch them at the boundary rather than at
        3am in the report agent.
        """
        payload = json.dumps(results[key].to_dict())
        assert json.loads(payload)

    @pytest.mark.parametrize(
        "key", ["market", "credit", "capital", "liquidity", "rates"]
    )
    def test_every_result_has_a_headline(self, results, key):
        assert results[key].headline


# =============================================================================
# Credit model: honest, calibrated, and directionally sane
# =============================================================================

class TestCreditModelQuality:

    def test_auc_is_honest(self, results, cfg):
        """
        The load-bearing test of the whole project.

        Lower bound: the model must actually discriminate. Below the
        configured floor it has found no signal and something is broken.

        Upper bound: the model must NOT discriminate too well. The labels
        were generated from these very features, so an AUC near 1.0 means
        the unobserved latent factor has stopped masking the generating
        process — and the reported metric becomes meaningless.
        """
        auc = results["credit"].auc
        assert auc >= cfg["credit_risk"]["min_acceptable_auc"], "model found no signal"
        assert auc <= 0.90, (
            f"AUC {auc:.3f} is implausibly high — the latent factor is not "
            "masking the data-generating process, so this metric is not honest"
        )

    def test_model_is_calibrated(self, results):
        """
        Mean predicted PD must match the observed default rate within 10%.
        Calibration is what makes the expected-loss figure a dollar amount
        rather than a ranking, and it is what class_weight='balanced' would
        have destroyed.
        """
        assert results["credit"].calibration_ratio == pytest.approx(1.0, abs=0.10)

    def test_gini_matches_auc(self, results):
        credit = results["credit"]
        assert credit.gini == pytest.approx(2 * credit.auc - 1)

    def test_coefficient_signs_are_economically_sensible(self, results):
        """
        A model control, not a statistical one. These signs are not
        negotiable: if better credit scores predicted MORE default, the
        model would be fitting a bug, and no amount of AUC would redeem it.
        """
        coef = results["credit"].feature_coefficients
        assert coef["credit_score"] < 0, "higher credit score must lower default risk"
        assert coef["debt_to_income"] > 0, "more debt burden must raise default risk"
        assert coef["employment_years"] < 0, "longer tenure must lower default risk"
        assert coef["log_income"] < 0, "higher income must lower default risk"

    def test_corporate_loans_are_riskiest_segment(self, results):
        """
        Unsecured business credit must carry a higher average PD than
        secured mortgages — the ordering the data generator built in, and a
        check that segment information survives into the model.
        """
        pds = results["credit"].average_pd_by_segment
        assert pds["corporate_loan"] > pds["retail_loan"] > pds["mortgage"]


# =============================================================================
# Market risk: diversification and backtest sanity
# =============================================================================

class TestMarketRiskBehaviour:

    def test_diversification_benefit_is_positive(self, results):
        """
        Portfolio VaR must be below the sum of standalone VaRs. Equal values
        would mean the asset classes move in perfect lockstep, which no real
        portfolio does. A negative benefit would be arithmetically impossible.
        """
        market = results["market"]
        assert market.var_musd < market.sum_standalone_var_musd
        assert market.diversification_benefit_musd > 0

    def test_backtest_exception_rate_is_plausible(self, results):
        """
        At 99% confidence, roughly 1% of days should breach the 1-day VaR.
        Allowing up to 3x that: the prices are simulated from a normal
        process, so a wildly higher rate would indicate a wiring bug rather
        than fat tails.
        """
        market = results["market"]
        assert market.backtest_exception_rate <= 3 * market.backtest_expected_rate

    def test_equity_is_the_largest_standalone_risk(self, results):
        """
        Equity carries the highest volatility assumption, so it must produce
        the largest standalone VaR. Confirms asset classes are not crossed.
        """
        standalone = results["market"].standalone_var_by_class
        assert max(standalone, key=standalone.get) == "equity"


# =============================================================================
# Baseline must pass every threshold — with headroom
# =============================================================================

class TestBaselineThresholds:

    def test_capital_passes_with_buffer(self, results, cfg):
        capital = results["capital"]
        assert capital.car >= cfg["thresholds"]["car_with_buffer"]
        assert capital.tier1_ratio >= cfg["thresholds"]["tier1_min"]
        assert capital.loss_absorption_musd > 0

    def test_liquidity_passes(self, results, cfg):
        liquidity = results["liquidity"]
        assert liquidity.lcr >= cfg["thresholds"]["lcr_min"]
        assert liquidity.surplus_musd > 0

    def test_liquidity_can_survive_worse_than_assumed(self, results):
        """
        The runoff rate that breaks the bank must exceed the runoff rate
        assumed. If it did not, the baseline would already be failing.
        """
        liquidity = results["liquidity"]
        assert liquidity.max_survivable_runoff_rate > liquidity.retail_deposit_runoff_rate

    def test_market_risk_within_limit(self, results, cfg):
        var = results["market"].var_musd
        tier1 = results["capital"].tier1_capital_musd
        assert var / tier1 <= cfg["thresholds"]["var_limit_pct_of_tier1"]

    def test_expected_loss_within_limit(self, results, cfg):
        credit = results["credit"]
        limit = cfg["thresholds"]["expected_loss_limit_pct_of_loan_book"]
        assert credit.expected_loss_pct_of_book <= limit

    def test_rate_risk_within_limit(self, results, cfg):
        rates = results["rates"]
        tier1 = results["capital"].tier1_capital_musd
        limit = cfg["thresholds"]["eve_sensitivity_limit_pct_of_tier1"]
        assert abs(rates.delta_eve_musd) / tier1 <= limit

    def test_headroom_exists_for_stress_testing(self, results, cfg):
        """
        Every metric passing is not enough — the baseline must also have
        somewhere to fall. If the bank were so overcapitalised that no
        plausible shock could breach anything, the stress testing feature
        would have nothing to demonstrate.
        """
        rates = results["rates"]
        tier1 = results["capital"].tier1_capital_musd
        severe = abs(rates.delta_eve_by_scenario["+300bps"]) / tier1
        assert severe > cfg["thresholds"]["eve_sensitivity_limit_pct_of_tier1"], (
            "a +300bps shock should breach the EVE limit, otherwise the "
            "balance sheet is too insensitive to stress to be interesting"
        )


# =============================================================================
# Interest rate risk: directional correctness
# =============================================================================

class TestInterestRateBehaviour:

    def test_bank_is_asset_sensitive(self, results):
        """
        Assets have longer duration than liabilities — the classic
        maturity-transformation profile. Positive gap means value is lost
        when rates rise.
        """
        rates = results["rates"]
        assert rates.duration_gap_years > 0
        assert rates.asset_duration_years > rates.liability_duration_years

    def test_rate_scenarios_are_symmetric_and_ordered(self, results):
        """
        Duration is linear, so +100 and -100 must be equal and opposite,
        and larger shocks must produce larger losses. Any asymmetry would
        mean convexity had crept in — which this model explicitly excludes.
        """
        scenarios = results["rates"].delta_eve_by_scenario
        assert scenarios["+100bps"] == pytest.approx(-scenarios["-100bps"])
        assert scenarios["+200bps"] == pytest.approx(2 * scenarios["+100bps"])
        assert scenarios["+300bps"] < scenarios["+200bps"] < scenarios["+100bps"] < 0
