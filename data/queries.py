"""
The SQL layer. Every risk calculation sources its data through here.

Design principle: the database does the aggregation, not pandas. Returning
`SELECT *` and grouping in Python would make SQLite an expensive CSV reader.
Where a query below computes a weighted average, a lagged difference, or a
grouped sum, that work happens in SQL because that is what a database is for
— and because in a real bank the data would be far too large to pull into
memory first.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from core.db import connect


# =============================================================================
# MARKET RISK
# =============================================================================

# Daily P&L per asset class, using a window function to pair each price with
# the previous trading day's price for the same position.
#
# Note the position quantities are CURRENT quantities applied to HISTORICAL
# price moves. That is deliberate and standard: VaR asks "what could today's
# portfolio lose?", not "what did past portfolios lose?".
PNL_BY_ASSET_CLASS = """
    WITH lagged AS (
        SELECT
            position_id,
            trade_date,
            price,
            LAG(price) OVER (
                PARTITION BY position_id
                ORDER BY trade_date
            ) AS prev_price
        FROM price_history
    )
    SELECT
        l.trade_date,
        tb.asset_class,
        SUM(tb.quantity * (l.price - l.prev_price)) AS pnl
    FROM lagged l
    JOIN trading_book tb ON tb.position_id = l.position_id
    WHERE l.prev_price IS NOT NULL
    GROUP BY l.trade_date, tb.asset_class
    ORDER BY l.trade_date
"""

# Current market value per asset class, and the position count behind it.
TRADING_BOOK_VALUE = """
    SELECT
        asset_class,
        COUNT(*)                      AS n_positions,
        SUM(quantity * price)         AS market_value
    FROM trading_book
    GROUP BY asset_class
    ORDER BY market_value DESC
"""


def load_pnl_by_asset_class(conn: sqlite3.Connection) -> pd.DataFrame:
    """Long-format daily P&L: one row per (trade_date, asset_class)."""
    return pd.read_sql(PNL_BY_ASSET_CLASS, conn)


def load_trading_book_value(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(TRADING_BOOK_VALUE, conn)


# =============================================================================
# CREDIT RISK
# =============================================================================

# Debt-to-income is computed in SQL rather than pandas. It is a derived
# feature the model depends on, and deriving it at the source means every
# consumer sees the same definition.
LOAN_BOOK = """
    SELECT
        loan_id,
        loan_type,
        borrower_income,
        credit_score,
        loan_amount,
        employment_years,
        existing_debt,
        existing_debt / borrower_income AS debt_to_income,
        defaulted
    FROM loan_book
    ORDER BY loan_id
"""

# Portfolio shape by product. Used for reporting and as a sanity check that
# the segments carry genuinely different risk.
LOAN_BOOK_BY_SEGMENT = """
    SELECT
        loan_type,
        COUNT(*)                          AS n_loans,
        SUM(loan_amount) / 1e6            AS exposure_musd,
        AVG(credit_score)                 AS avg_credit_score,
        AVG(defaulted)                    AS observed_default_rate
    FROM loan_book
    GROUP BY loan_type
    ORDER BY observed_default_rate DESC
"""


def load_loan_book(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(LOAN_BOOK, conn)


def load_loan_book_by_segment(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(LOAN_BOOK_BY_SEGMENT, conn)


# =============================================================================
# CAPITAL RISK
# =============================================================================

# RWA by asset class: the join that turns raw exposures into risk-weighted
# ones. Risk weights live in their own table precisely so this is a join
# rather than a hardcoded CASE expression.
RWA_BY_ASSET_CLASS = """
    SELECT
        e.asset_class,
        rw.risk_weight,
        rw.rationale,
        SUM(e.exposure_amount)                      AS exposure,
        SUM(e.exposure_amount * rw.risk_weight)     AS rwa
    FROM exposures e
    JOIN risk_weights rw ON e.asset_class = rw.asset_class
    GROUP BY e.asset_class, rw.risk_weight, rw.rationale
    ORDER BY rwa DESC, exposure DESC
"""

CAPITAL_POSITION = """
    SELECT
        as_of_date,
        tier1_capital,
        tier2_capital,
        tier1_capital + tier2_capital AS total_capital
    FROM capital
    ORDER BY as_of_date DESC
    LIMIT 1
"""


def load_rwa_by_asset_class(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(RWA_BY_ASSET_CLASS, conn)


def load_capital_position(conn: sqlite3.Connection) -> pd.Series:
    return pd.read_sql(CAPITAL_POSITION, conn).iloc[0]


# =============================================================================
# LIQUIDITY RISK
# =============================================================================

LIQUIDITY_POSITION = """
    SELECT
        as_of_date,
        cash_and_equivalents,
        govt_bonds_hqla,
        retail_deposits,
        wholesale_funding,
        short_term_liabilities,
        term_debt
    FROM liquidity
    ORDER BY as_of_date DESC
    LIMIT 1
"""


def load_liquidity_position(conn: sqlite3.Connection) -> pd.Series:
    return pd.read_sql(LIQUIDITY_POSITION, conn).iloc[0]


# =============================================================================
# INTEREST RATE RISK
# =============================================================================

# Weighted-average duration per side, computed by SQL aggregation.
# The duration gap is a DERIVED fact about the balance sheet — it is never
# stored, so it cannot go stale.
DURATION_BY_SIDE = """
    SELECT
        side,
        SUM(amount)                                     AS total_amount,
        SUM(amount * duration_years) / SUM(amount)      AS weighted_duration
    FROM rate_sensitive
    GROUP BY side
    ORDER BY side
"""

RATE_SENSITIVE_ITEMS = """
    SELECT
        item_name,
        side,
        amount,
        duration_years,
        duration_basis,
        amount * duration_years AS duration_dollars
    FROM rate_sensitive
    ORDER BY side, amount DESC
"""


def load_duration_by_side(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(DURATION_BY_SIDE, conn)


def load_rate_sensitive_items(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(RATE_SENSITIVE_ITEMS, conn)


# =============================================================================
# Convenience: load everything the risk engine needs in one pass
# =============================================================================

def load_all(db_path: Path | None = None) -> dict[str, object]:
    """
    Single database pass returning every dataset the five risk modules need.

    The LangGraph `fetch_data` node calls this once, then fans the results out
    to five risk nodes running in parallel. One connection, one pass — the
    alternative is five modules each opening their own connection and
    re-reading overlapping data.
    """
    with connect(db_path) as conn:
        return {
            "pnl_by_asset_class": load_pnl_by_asset_class(conn),
            "trading_book_value": load_trading_book_value(conn),
            "loan_book": load_loan_book(conn),
            "loan_book_by_segment": load_loan_book_by_segment(conn),
            "rwa_by_asset_class": load_rwa_by_asset_class(conn),
            "capital_position": load_capital_position(conn),
            "liquidity_position": load_liquidity_position(conn),
            "duration_by_side": load_duration_by_side(conn),
            "rate_sensitive_items": load_rate_sensitive_items(conn),
        }
