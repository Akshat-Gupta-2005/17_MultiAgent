"""
Seed-robustness tests — do the results survive a completely different dataset?

WHY THIS FILE EXISTS
--------------------
Every number in this project was developed against one dataset (seed 42).
That creates a subtle risk: thresholds, tolerances, and assumptions can end
up quietly tuned to one lucky sample. The pipeline would still pass all its
tests, and the first genuinely new dataset would break it.

So these tests regenerate the entire balance sheet under different seeds and
re-assert every invariant. What must hold is not the exact numbers — those
should move — but the RELATIONSHIPS and the threshold headroom.

An 8-seed sweep informed the tolerances used here:

    metric              range across seeds       verdict
    default rate        3.28%  - 3.80%           stable
    AUC                 0.722  - 0.753           stable, mid-band
    calibration ratio   0.998  - 1.000           very stable
    EL % of book        1.45%  - 1.83%           widest spread; drove the
                                                 2.0% -> 2.5% limit change
    VaR % of Tier 1     1.79%  - 1.99%           stable
    diversification     35.7%  - 39.3%           stable
    CAR / LCR / dEVE    no variation at all      config-driven, not random

That last row is worth understanding: capital, liquidity and interest rate
risk derive from configured amounts, so changing the SEED does not change
them. Only the loan book and price paths are stochastic. A new seed
genuinely re-tests market and credit risk; re-testing the other three
requires changing the CONFIG, which is a different exercise.

These tests are marked `slow` — each seed regenerates 20,000 price rows and
cross-validates a 5,000-loan model. Run the fast suite with:
    pytest -m "not slow"
"""

from __future__ import annotations

import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from core.config import load_config
from data.generate_data import build_all_tables, write_database
from data.queries import load_all
from risk_engine import (
    compute_capital_risk,
    compute_credit_risk,
    compute_interest_rate_risk,
    compute_liquidity_risk,
    compute_market_risk,
)

# Deliberately unrelated to the development seed (42).
ALTERNATIVE_SEEDS = [7, 2024, 31337]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module", params=ALTERNATIVE_SEEDS, ids=lambda s: f"seed{s}")
def alt_results(request, cfg):
    """Generate a fresh balance sheet under a new seed and run the full engine."""
    seed = request.param
    alt_cfg = deepcopy(cfg)
    alt_cfg["seed"] = seed

    rng = np.random.default_rng(seed)
    tables = build_all_tables(alt_cfg, rng)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / f"bank_seed{seed}.db"
        write_database(db_path, tables)
        data = load_all(db_path)

        yield {
            "seed": seed,
            "market": compute_market_risk(data, alt_cfg),
            "credit": compute_credit_risk(data, alt_cfg),
            "capital": compute_capital_risk(data, alt_cfg),
            "liquidity": compute_liquidity_risk(data, alt_cfg),
            "rates": compute_interest_rate_risk(data, alt_cfg),
        }


# =============================================================================
# Structure must be identical regardless of seed
# =============================================================================

class TestStructureIsSeedIndependent:

    def test_balance_sheet_still_ties_out(self, alt_results):
        """
        Totals come from config, not from random draws, so they must be
        identical under any seed. If they move, the generator has picked up
        an unintended dependency on the RNG.
        """
        rates = alt_results["rates"]
        assert rates.total_assets_musd == pytest.approx(1510.0, abs=0.01)
        assert rates.total_liabilities_musd == pytest.approx(1385.0, abs=0.01)

    def test_loan_book_and_trading_book_hit_targets(self, alt_results):
        """Segment rescaling must land on the configured totals every time."""
        assert alt_results["credit"].loan_book_musd == pytest.approx(1000.0, abs=0.01)
        assert alt_results["market"].portfolio_value_musd == pytest.approx(120.0, abs=0.01)

    def test_config_driven_metrics_are_unchanged(self, alt_results):
        """
        CAR, LCR and the duration gap must be bit-identical to the baseline,
        because no random draw feeds them. This test documents that fact as
        much as it checks it — it is the reason a seed swap is not a full
        re-test of all five risk types.
        """
        assert alt_results["capital"].car == pytest.approx(0.14447, abs=1e-5)
        assert alt_results["liquidity"].lcr == pytest.approx(1.21269, abs=1e-5)
        assert alt_results["rates"].duration_gap_years == pytest.approx(0.80199, abs=1e-5)


# =============================================================================
# Stochastic results must stay in a defensible range
# =============================================================================

class TestStochasticResultsAreStable:

    def test_default_rate_near_target(self, alt_results, cfg):
        """
        Bisection calibration must hit the configured target on any seed,
        within sampling noise on 5,000 Bernoulli draws.
        """
        target = cfg["data"]["loan_book"]["default_model"]["target_default_rate"]
        assert alt_results["credit"].observed_default_rate == pytest.approx(target, abs=0.006)

    def test_auc_stays_honest(self, alt_results, cfg):
        """The honesty band must hold on data the model has never seen."""
        auc = alt_results["credit"].auc
        assert cfg["credit_risk"]["min_acceptable_auc"] <= auc <= 0.90

    def test_calibration_holds(self, alt_results):
        """
        Calibration is the property most likely to be an accident of one
        dataset, so it gets the tightest tolerance: within 5% on every seed.
        """
        assert alt_results["credit"].calibration_ratio == pytest.approx(1.0, abs=0.05)

    def test_diversification_benefit_persists(self, alt_results):
        """
        Diversification is a structural feature of holding four asset
        classes, not an artefact of one set of price paths.
        """
        market = alt_results["market"]
        assert market.diversification_benefit_pct > 0.20

    def test_segment_risk_ordering_holds(self, alt_results):
        """
        Corporate riskier than retail riskier than mortgage. Built into the
        generator via logit offsets, so the model must recover it every time.
        """
        pds = alt_results["credit"].average_pd_by_segment
        assert pds["corporate_loan"] > pds["retail_loan"] > pds["mortgage"]

    def test_coefficient_signs_hold(self, alt_results):
        """Economic sanity cannot be seed-dependent."""
        coef = alt_results["credit"].feature_coefficients
        assert coef["credit_score"] < 0
        assert coef["debt_to_income"] > 0
        assert coef["log_income"] < 0
        assert coef["employment_years"] < 0


# =============================================================================
# The baseline must remain healthy on ANY dataset
# =============================================================================

class TestBaselineHealthySeedIndependently:
    """
    The demo depends on a baseline that passes everything. If a different
    seed produced a spurious breach, the whole narrative would break — this
    is exactly the failure the 8-seed sweep caught for expected loss.
    """

    def test_expected_loss_within_limit(self, alt_results, cfg):
        """
        The test that justified moving the limit from 2.0% to 2.5%: seed 7
        reaches 1.83% of the book, which left only 8% headroom before.
        """
        credit = alt_results["credit"]
        limit = cfg["thresholds"]["expected_loss_limit_pct_of_loan_book"]
        assert credit.expected_loss_pct_of_book <= limit

    def test_market_risk_within_limit(self, alt_results, cfg):
        var = alt_results["market"].var_musd
        tier1 = alt_results["capital"].tier1_capital_musd
        assert var / tier1 <= cfg["thresholds"]["var_limit_pct_of_tier1"]

    def test_capital_and_liquidity_pass(self, alt_results, cfg):
        assert alt_results["capital"].car >= cfg["thresholds"]["car_with_buffer"]
        assert alt_results["liquidity"].lcr >= cfg["thresholds"]["lcr_min"]

    def test_all_metrics_retain_headroom(self, alt_results, cfg):
        """
        Passing is not enough — every metric must pass with at least 10%
        margin. A baseline that only just scrapes through is one unlucky
        dataset away from an embarrassing demo.
        """
        th = cfg["thresholds"]
        credit = alt_results["credit"]
        capital = alt_results["capital"]
        liquidity = alt_results["liquidity"]

        assert credit.expected_loss_pct_of_book <= 0.90 * th["expected_loss_limit_pct_of_loan_book"]
        assert capital.car >= 1.10 * th["car_with_buffer"]
        assert liquidity.lcr >= 1.10 * th["lcr_min"]
