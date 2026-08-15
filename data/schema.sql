-- =============================================================================
-- Bank Balance Sheet Risk Simulator — SQLite schema
-- =============================================================================
-- Design notes worth knowing:
--
--  * price_history is a separate table, not a list stuffed into a column on
--    trading_book. Normalising it is what makes window functions and
--    return calculations possible in SQL rather than in pandas.
--
--  * risk_weights is a reference table joined to exposures, rather than a
--    risk_weight column duplicated on every exposure row. Regulatory weights
--    change; storing them once means a Basel revision is a one-row update,
--    not a table-wide rewrite.
--
--  * rate_sensitive holds one row per balance sheet item, so aggregate
--    durations are COMPUTED by SQL aggregation rather than asserted as
--    scalars. The duration gap is a derived fact, not an input.
-- =============================================================================

DROP TABLE IF EXISTS price_history;
DROP TABLE IF EXISTS trading_book;
DROP TABLE IF EXISTS loan_book;
DROP TABLE IF EXISTS capital;
DROP TABLE IF EXISTS exposures;
DROP TABLE IF EXISTS risk_weights;
DROP TABLE IF EXISTS liquidity;
DROP TABLE IF EXISTS rate_sensitive;


-- -----------------------------------------------------------------------------
-- MARKET RISK
-- -----------------------------------------------------------------------------

-- Current trading positions. Market value is quantity * price and is
-- deliberately NOT stored — derived values in a table drift out of sync.
CREATE TABLE trading_book (
    position_id   INTEGER PRIMARY KEY,
    asset_class   TEXT    NOT NULL,
    quantity      REAL    NOT NULL CHECK (quantity > 0),
    price         REAL    NOT NULL CHECK (price > 0),
    currency      TEXT    NOT NULL DEFAULT 'USD'
);

-- Daily price series per position. daily_return is stored alongside price
-- because it is the input to the volatility estimate; it could be derived
-- with a LAG() window function instead, and the SQL layer demonstrates both.
CREATE TABLE price_history (
    position_id   INTEGER NOT NULL,
    trade_date    TEXT    NOT NULL,          -- ISO-8601 'YYYY-MM-DD'
    price         REAL    NOT NULL CHECK (price > 0),
    daily_return  REAL,                      -- NULL on the first observation
    PRIMARY KEY (position_id, trade_date),
    FOREIGN KEY (position_id) REFERENCES trading_book(position_id)
);

CREATE INDEX idx_price_history_position ON price_history(position_id);
CREATE INDEX idx_price_history_date     ON price_history(trade_date);


-- -----------------------------------------------------------------------------
-- CREDIT RISK
-- -----------------------------------------------------------------------------

-- One row per loan. `defaulted` is the training label for the PD model.
-- The features here are exactly what a lender can observe at origination —
-- the data generator also uses an unobserved latent factor that is
-- deliberately NOT stored, so no model can achieve perfect separation.
CREATE TABLE loan_book (
    loan_id           INTEGER PRIMARY KEY,
    loan_type         TEXT    NOT NULL,      -- mortgage | retail_loan | corporate_loan
    borrower_income   REAL    NOT NULL CHECK (borrower_income > 0),
    credit_score      INTEGER NOT NULL CHECK (credit_score BETWEEN 300 AND 850),
    loan_amount       REAL    NOT NULL CHECK (loan_amount > 0),
    employment_years  REAL    NOT NULL CHECK (employment_years >= 0),
    existing_debt     REAL    NOT NULL CHECK (existing_debt >= 0),
    defaulted         INTEGER NOT NULL CHECK (defaulted IN (0, 1))
);

CREATE INDEX idx_loan_book_type ON loan_book(loan_type);


-- -----------------------------------------------------------------------------
-- CAPITAL RISK
-- -----------------------------------------------------------------------------

-- Point-in-time regulatory capital. Kept as a dated snapshot table rather
-- than two constants, so a time series is possible without a schema change.
CREATE TABLE capital (
    as_of_date     TEXT PRIMARY KEY,         -- ISO-8601
    tier1_capital  REAL NOT NULL CHECK (tier1_capital >= 0),
    tier2_capital  REAL NOT NULL CHECK (tier2_capital >= 0)
);

-- Basel standardised-approach risk weights, one row per asset class.
-- Joined to exposures at query time — see the design note at the top.
CREATE TABLE risk_weights (
    asset_class  TEXT PRIMARY KEY,
    risk_weight  REAL NOT NULL CHECK (risk_weight >= 0),
    rationale    TEXT                        -- why this weight, in one line
);

-- Every on-balance-sheet exposure, tagged with the asset class that
-- determines its risk weight. Aggregated against risk_weights to produce RWA.
CREATE TABLE exposures (
    exposure_id      INTEGER PRIMARY KEY,
    exposure_type    TEXT NOT NULL,          -- loan_book | trading_book | treasury
    asset_class      TEXT NOT NULL,
    exposure_amount  REAL NOT NULL CHECK (exposure_amount >= 0),
    FOREIGN KEY (asset_class) REFERENCES risk_weights(asset_class)
);

CREATE INDEX idx_exposures_asset_class ON exposures(asset_class);


-- -----------------------------------------------------------------------------
-- LIQUIDITY RISK
-- -----------------------------------------------------------------------------

-- Funding and liquid-asset snapshot. Deposits are split from wholesale
-- funding because the two behave completely differently under stress:
-- insured retail deposits are sticky, wholesale funding is not.
CREATE TABLE liquidity (
    as_of_date              TEXT PRIMARY KEY,
    cash_and_equivalents    REAL NOT NULL CHECK (cash_and_equivalents >= 0),
    govt_bonds_hqla         REAL NOT NULL CHECK (govt_bonds_hqla >= 0),
    retail_deposits         REAL NOT NULL CHECK (retail_deposits >= 0),
    wholesale_funding       REAL NOT NULL CHECK (wholesale_funding >= 0),
    short_term_liabilities  REAL NOT NULL CHECK (short_term_liabilities >= 0),
    term_debt               REAL NOT NULL CHECK (term_debt >= 0)
);


-- -----------------------------------------------------------------------------
-- INTEREST RATE RISK
-- -----------------------------------------------------------------------------

-- One row per rate-sensitive balance sheet item. Aggregate durations are
-- computed from these rows by SQL, never hardcoded.
CREATE TABLE rate_sensitive (
    item_id         INTEGER PRIMARY KEY,
    item_name       TEXT NOT NULL,
    side            TEXT NOT NULL CHECK (side IN ('asset', 'liability')),
    amount          REAL NOT NULL CHECK (amount >= 0),
    duration_years  REAL NOT NULL CHECK (duration_years >= 0),
    duration_basis  TEXT                     -- 'contractual' or 'behavioural'
);

CREATE INDEX idx_rate_sensitive_side ON rate_sensitive(side);
