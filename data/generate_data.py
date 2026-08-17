"""
Generate the simulated bank balance sheet and populate bank.db.

Everything here is driven by config.yaml — no magic numbers in this file.
Every random draw derives from the single seed in that config, so a fresh
clone reproduces the exact figures quoted in the README.

Run directly:
    python data/generate_data.py
"""

from __future__ import annotations

import argparse
import sqlite3
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

AS_OF_DATE = "2026-08-15"


# =============================================================================
# Config
# =============================================================================

def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# =============================================================================
# Market risk data: trading book + price history
# =============================================================================

def generate_trading_book(cfg: dict, rng: np.random.Generator):
    """
    Simulate `n_positions` positions across asset classes via geometric
    Brownian motion, then scale quantities so the book's total market value
    matches the configured target exactly.

    GBM is the standard first model for asset prices: log-returns are normal,
    prices stay positive, volatility scales with sqrt(time). It is not
    realistic about fat tails — real returns have far more extreme days than
    a normal distribution allows — and that limitation is exactly why
    parametric VaR understates tail risk. Documented, not hidden.
    """
    tb_cfg = cfg["data"]["trading_book"]
    n_positions = tb_cfg["n_positions"]
    n_days = tb_cfg["history_days"]
    total_mv = tb_cfg["total_market_value"]
    classes = tb_cfg["asset_classes"]
    trading_days = cfg["market_risk"]["trading_days_per_year"]

    # Allocate positions to asset classes proportionally to their weight.
    class_names = list(classes.keys())
    weights = np.array([classes[c]["weight"] for c in class_names])
    counts = np.maximum(1, np.round(weights * n_positions).astype(int))
    # Force the counts to sum to exactly n_positions.
    while counts.sum() > n_positions:
        counts[int(np.argmax(counts))] -= 1
    while counts.sum() < n_positions:
        counts[int(np.argmax(weights))] += 1

    dates = pd.bdate_range(end=AS_OF_DATE, periods=n_days).strftime("%Y-%m-%d")

    positions, history = [], []
    position_id = 1

    for cls, count in zip(class_names, counts):
        annual_vol = classes[cls]["annual_vol"]
        annual_drift = classes[cls]["annual_drift"]
        daily_vol = annual_vol / np.sqrt(trading_days)
        daily_drift = annual_drift / trading_days

        for _ in range(count):
            start_price = float(rng.uniform(40, 160))
            # Log-returns -> price path. The -0.5*sigma^2 term is the Ito
            # correction: without it the drift of the *price* would exceed
            # the intended drift because exp() of a normal is skewed.
            log_returns = rng.normal(
                loc=daily_drift - 0.5 * daily_vol**2,
                scale=daily_vol,
                size=n_days - 1,
            )
            path = start_price * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))
            simple_returns = np.concatenate([[np.nan], path[1:] / path[:-1] - 1.0])

            positions.append(
                {
                    "position_id": position_id,
                    "asset_class": cls,
                    "price": float(path[-1]),
                    "_class_weight": classes[cls]["weight"],
                    "_class_count": count,
                }
            )
            for d, p, r in zip(dates, path, simple_returns):
                history.append(
                    {
                        "position_id": position_id,
                        "trade_date": d,
                        "price": float(p),
                        "daily_return": None if np.isnan(r) else float(r),
                    }
                )
            position_id += 1

    positions_df = pd.DataFrame(positions)

    # Quantity is set so each asset class hits its target market value and
    # the book totals exactly `total_mv`. Positions within a class are
    # given deliberately uneven sizes — a book of 40 identical positions
    # would make the concentration question uninteresting.
    quantities = []
    for _, row in positions_df.iterrows():
        class_target = total_mv * row["_class_weight"]
        per_position = class_target / row["_class_count"]
        quantities.append(per_position / row["price"])
    positions_df["quantity"] = quantities

    size_jitter = rng.uniform(0.75, 1.25, size=len(positions_df))
    positions_df["quantity"] *= size_jitter
    # Renormalise per class so the jitter changes the mix, not the total.
    for cls in class_names:
        mask = positions_df["asset_class"] == cls
        current = (positions_df.loc[mask, "quantity"] * positions_df.loc[mask, "price"]).sum()
        target = total_mv * classes[cls]["weight"]
        positions_df.loc[mask, "quantity"] *= target / current

    positions_df["currency"] = "USD"
    positions_df = positions_df[["position_id", "asset_class", "quantity", "price", "currency"]]

    return positions_df, pd.DataFrame(history)


# =============================================================================
# Credit risk data: loan book
# =============================================================================

def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_loan_book(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """
    Simulate borrowers and their default outcomes.

    THE IMPORTANT PART — `latent_factor_std`:

    Default is drawn from a logistic function of the borrower features. If
    that were the whole story, a LogisticRegression trained on those same
    features would simply recover the generating process and report an AUC
    near 0.99 — a number that says nothing about modelling skill and would
    be an immediate red flag to anyone who has built a real scorecard.

    The latent factor is an unobserved driver of default that is never
    written to the database: job security, health, a business the lender
    cannot see. It puts a genuine ceiling on achievable discrimination,
    which is what makes the reported AUC meaningful. Real credit models
    land around 0.70-0.80 for exactly this reason — the future is only
    partly knowable from an application form.
    """
    lb_cfg = cfg["data"]["loan_book"]
    dm = lb_cfg["default_model"]

    cs_cfg = lb_cfg["credit_score"]
    inc_cfg = lb_cfg["income"]
    emp_cfg = lb_cfg["employment_years"]
    dti_cfg = lb_cfg["existing_debt_to_income"]

    frames = []
    loan_id = 1

    for segment, seg_cfg in lb_cfg["segments"].items():
        n = seg_cfg["n_loans"]

        credit_score = np.clip(
            rng.normal(cs_cfg["mean"], cs_cfg["std"], n), cs_cfg["min"], cs_cfg["max"]
        ).round().astype(int)

        income = rng.lognormal(inc_cfg["log_mean"], inc_cfg["log_std"], n)

        employment_years = np.clip(
            rng.normal(emp_cfg["mean"], emp_cfg["std"], n), emp_cfg["min"], None
        ).round(1)

        dti = np.clip(rng.normal(dti_cfg["mean"], dti_cfg["std"], n), dti_cfg["min"], 1.5)
        existing_debt = dti * income

        # Loan sizes: lognormal spread around the segment average, then
        # rescaled so the segment total is exactly n * avg. Without the
        # rescale the balance sheet would not tie out to the configured
        # totals, and every downstream ratio would drift.
        raw = rng.lognormal(0.0, lb_cfg["loan_amount_log_std"], n)
        loan_amount = raw / raw.mean() * seg_cfg["avg_loan_amount"]

        frames.append(
            pd.DataFrame(
                {
                    "loan_id": np.arange(loan_id, loan_id + n),
                    "loan_type": segment,
                    "borrower_income": income,
                    "credit_score": credit_score,
                    "loan_amount": loan_amount,
                    "employment_years": employment_years,
                    "existing_debt": existing_debt,
                    "_dti": dti,
                    "_logit_offset": seg_cfg["logit_offset"],
                }
            )
        )
        loan_id += n

    loans = pd.concat(frames, ignore_index=True)

    # Features are CENTRED before entering the linear predictor, so the
    # intercept is interpretable as the log-odds for an average borrower
    # rather than an arbitrary number miles from the data.
    linear = (
        dm["coef_credit_score"] * (loans["credit_score"] - cs_cfg["mean"])
        + dm["coef_dti"] * (loans["_dti"] - dti_cfg["mean"])
        + dm["coef_employment_years"] * (loans["employment_years"] - emp_cfg["mean"])
        + dm["coef_log_income"] * (np.log(loans["borrower_income"]) - inc_cfg["log_mean"])
        + loans["_logit_offset"]
    ).to_numpy()

    latent = rng.normal(0.0, dm["latent_factor_std"], len(loans))

    # Calibrate the intercept by bisection so the realised default rate hits
    # the configured target. Calibration and discrimination are different
    # things: this fixes the LEVEL of default without touching the RANKING
    # of borrowers, which is the distinction that matters in credit risk.
    target = dm["target_default_rate"]
    lo, hi = -12.0, 6.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if _logistic(linear + latent + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    intercept = (lo + hi) / 2.0

    pd_true = _logistic(linear + latent + intercept)
    loans["defaulted"] = rng.binomial(1, pd_true)

    # The latent factor and true PD are intentionally NOT persisted. A model
    # trained later must work with only what a lender could actually observe.
    return loans[
        [
            "loan_id",
            "loan_type",
            "borrower_income",
            "credit_score",
            "loan_amount",
            "employment_years",
            "existing_debt",
            "defaulted",
        ]
    ]


# =============================================================================
# Capital, liquidity, and rate-sensitivity data
# =============================================================================

def build_static_tables(cfg: dict, trading_book: pd.DataFrame, loans: pd.DataFrame):
    """
    Build capital, risk weights, exposures, liquidity, and rate-sensitive
    tables. Exposures and durations are derived FROM the generated trading
    book and loan book rather than restated as constants, so the balance
    sheet is internally consistent by construction.
    """
    data_cfg = cfg["data"]
    other = data_cfg["other_assets"]
    liq = data_cfg["liquidity"]
    durations = data_cfg["durations"]
    weights = cfg["capital_risk"]["risk_weights"]

    capital_df = pd.DataFrame(
        [
            {
                "as_of_date": AS_OF_DATE,
                "tier1_capital": data_cfg["capital"]["tier1_capital"],
                "tier2_capital": data_cfg["capital"]["tier2_capital"],
            }
        ]
    )

    rationales = {
        "cash": "No credit risk - cannot default",
        "govt_bond": "Domestic sovereign, treated as risk-free under Basel",
        "interbank": "Short-dated bank exposure, implicit systemic support",
        "mortgage": "Secured by property; collateral reduces loss severity",
        "retail_loan": "Granular and diversified; Basel grants relief",
        "corporate_loan": "Unsecured business credit - the baseline weight",
        "corporate_bond": "Same obligor risk as a corporate loan",
        "equity": "Full weight; no seniority, no collateral",
        "fx": "Counterparty plus market exposure, uncollateralised",
    }
    risk_weights_df = pd.DataFrame(
        [
            {"asset_class": k, "risk_weight": v, "rationale": rationales.get(k, "")}
            for k, v in weights.items()
        ]
    )

    # --- Exposures, derived from the actual books (amounts in $m) ---
    rows = []
    loan_totals = loans.groupby("loan_type")["loan_amount"].sum() / 1e6
    for loan_type, amount in loan_totals.items():
        rows.append(
            {"exposure_type": "loan_book", "asset_class": loan_type,
             "exposure_amount": float(amount)}
        )

    trading_book = trading_book.copy()
    trading_book["market_value"] = trading_book["quantity"] * trading_book["price"]
    for asset_class, amount in trading_book.groupby("asset_class")["market_value"].sum().items():
        rows.append(
            {"exposure_type": "trading_book", "asset_class": asset_class,
             "exposure_amount": float(amount)}
        )

    rows.extend(
        [
            {"exposure_type": "treasury", "asset_class": "cash",
             "exposure_amount": other["cash_and_equivalents"]},
            {"exposure_type": "treasury", "asset_class": "govt_bond",
             "exposure_amount": other["govt_bonds_hqla"]},
            {"exposure_type": "treasury", "asset_class": "interbank",
             "exposure_amount": other["interbank_placements"]},
        ]
    )
    exposures_df = pd.DataFrame(rows)
    exposures_df.insert(0, "exposure_id", np.arange(1, len(exposures_df) + 1))

    liquidity_df = pd.DataFrame(
        [
            {
                "as_of_date": AS_OF_DATE,
                "cash_and_equivalents": other["cash_and_equivalents"],
                "govt_bonds_hqla": other["govt_bonds_hqla"],
                "retail_deposits": liq["retail_deposits"],
                "wholesale_funding": liq["wholesale_funding"],
                "short_term_liabilities": liq["short_term_liabilities"],
                "term_debt": liq["term_debt"],
            }
        ]
    )

    # --- Rate-sensitive items, amounts tied to the generated books ---
    trading_mv = float(trading_book["market_value"].sum())
    rate_rows = [
        ("Cash and equivalents", "asset", other["cash_and_equivalents"], durations["cash"], "contractual"),
        ("Interbank placements", "asset", other["interbank_placements"], durations["interbank"], "contractual"),
        ("Government bonds", "asset", other["govt_bonds_hqla"], durations["govt_bond"], "contractual"),
        ("Trading book", "asset", trading_mv, durations["trading_book"], "contractual"),
        ("Mortgages", "asset", float(loan_totals.get("mortgage", 0.0)), durations["mortgage"], "contractual"),
        ("Retail loans", "asset", float(loan_totals.get("retail_loan", 0.0)), durations["retail_loan"], "contractual"),
        ("Corporate loans", "asset", float(loan_totals.get("corporate_loan", 0.0)), durations["corporate_loan"], "contractual"),
        ("Retail deposits", "liability", liq["retail_deposits"], durations["retail_deposits"], "behavioural"),
        ("Wholesale funding", "liability", liq["wholesale_funding"], durations["wholesale_funding"], "contractual"),
        ("Short-term liabilities", "liability", liq["short_term_liabilities"], durations["short_term_liabilities"], "contractual"),
        ("Term debt", "liability", liq["term_debt"], durations["term_debt"], "contractual"),
    ]
    rate_sensitive_df = pd.DataFrame(
        rate_rows, columns=["item_name", "side", "amount", "duration_years", "duration_basis"]
    )
    rate_sensitive_df.insert(0, "item_id", np.arange(1, len(rate_sensitive_df) + 1))

    return capital_df, risk_weights_df, exposures_df, liquidity_df, rate_sensitive_df


# =============================================================================
# Persistence
# =============================================================================

def write_database(db_path: Path, tables: dict[str, pd.DataFrame]) -> None:
    """
    Write every table to a fresh SQLite database.

    Note the explicit `close()` in a finally block rather than
    `with sqlite3.connect(...)`. A sqlite3 connection used as a context
    manager commits or rolls back the transaction — it does NOT close the
    connection. The leaked handle is invisible when a script exits straight
    afterwards, but it holds a lock on the file, which breaks any caller that
    wants to delete or reopen it (temp directories in tests, most obviously).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(schema_sql)
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


# =============================================================================
# Sanity summary
# =============================================================================

def print_summary(cfg: dict, tables: dict[str, pd.DataFrame]) -> None:
    """
    Print the crude baseline metrics straight after generation.

    These are back-of-envelope versions of what the risk engine will compute
    properly later. Their job is to catch a mis-sized balance sheet on day
    one, rather than after five risk modules have been written against it.
    """
    tb = tables["trading_book"].copy()
    tb["market_value"] = tb["quantity"] * tb["price"]
    loans = tables["loan_book"]
    cap = tables["capital"].iloc[0]
    liq = tables["liquidity"].iloc[0]
    rs = tables["rate_sensitive"]
    exp = tables["exposures"].merge(tables["risk_weights"], on="asset_class")

    total_capital = cap["tier1_capital"] + cap["tier2_capital"]
    rwa = (exp["exposure_amount"] * exp["risk_weight"]).sum()
    car = total_capital / rwa
    tier1_ratio = cap["tier1_capital"] / rwa

    assets = rs.loc[rs["side"] == "asset", "amount"].sum()
    liabilities = rs.loc[rs["side"] == "liability", "amount"].sum()
    d_assets = (
        rs.loc[rs["side"] == "asset", "amount"] * rs.loc[rs["side"] == "asset", "duration_years"]
    ).sum() / assets
    d_liabs = (
        rs.loc[rs["side"] == "liability", "amount"]
        * rs.loc[rs["side"] == "liability", "duration_years"]
    ).sum() / liabilities
    dgap = d_assets - (liabilities / assets) * d_liabs
    shock = cfg["interest_rate_risk"]["rate_shock_bps"] / 10000.0
    delta_eve = -dgap * assets * shock

    stress = cfg["liquidity_risk"]["stress"]
    hqla = liq["cash_and_equivalents"] * (1 - stress["cash_haircut"]) + liq[
        "govt_bonds_hqla"
    ] * (1 - stress["govt_bond_haircut"])
    outflows = (
        liq["retail_deposits"] * stress["retail_deposit_runoff"]
        + liq["wholesale_funding"] * stress["wholesale_funding_runoff"]
        + liq["short_term_liabilities"] * stress["short_term_liability_runoff"]
    )
    lcr = hqla / outflows

    hist = tables["price_history"].merge(tb[["position_id", "quantity"]], on="position_id")
    hist["pnl"] = hist["daily_return"] * hist["price"] * hist["quantity"]
    daily_pnl = hist.groupby("trade_date")["pnl"].sum()
    from scipy.stats import norm

    z = norm.ppf(cfg["market_risk"]["confidence_level"])
    var = z * daily_pnl.std() * np.sqrt(cfg["market_risk"]["holding_period_days"])

    loan_book_total = loans["loan_amount"].sum() / 1e6
    el = loans["defaulted"].mean() * cfg["credit_risk"]["lgd"] * loan_book_total

    th = cfg["thresholds"]
    t1 = cap["tier1_capital"]

    def flag(ok: bool) -> str:
        return "PASS" if ok else "BREACH"

    print("\n" + "=" * 72)
    print("BASELINE BALANCE SHEET  (USD millions, as of %s)" % AS_OF_DATE)
    print("=" * 72)
    print(f"  Total assets                {assets:>12,.1f}")
    print(f"  Total liabilities           {liabilities:>12,.1f}")
    print(f"  Book equity                 {assets - liabilities:>12,.1f}")
    print(f"  Regulatory capital (T1+T2)  {total_capital:>12,.1f}")
    print(f"  Risk-weighted assets        {rwa:>12,.1f}")
    print(f"  Trading book market value   {tb['market_value'].sum():>12,.1f}")
    print(f"  Loan book                   {loans['loan_amount'].sum() / 1e6:>12,.1f}")
    print(f"  Realised default rate       {loans['defaulted'].mean():>11.2%}")

    print("\n" + "-" * 72)
    print("CRUDE BASELINE METRICS  (the risk engine computes these properly)")
    print("-" * 72)
    print(f"  CAR                     {car:>10.2%}   min {th['car_min']:.2%}    {flag(car >= th['car_min'])}")
    print(f"    with buffer                        min {th['car_with_buffer']:.2%}    {flag(car >= th['car_with_buffer'])}")
    print(f"  Tier 1 ratio            {tier1_ratio:>10.2%}   min {th['tier1_min']:.2%}    {flag(tier1_ratio >= th['tier1_min'])}")
    print(f"  LCR                     {lcr:>10.2%}   min {th['lcr_min']:.2%}   {flag(lcr >= th['lcr_min'])}")
    print(f"  VaR (99%, 10d)          {var:>10.2f}   {var / t1:>6.1%} of T1  limit {th['var_limit_pct_of_tier1']:.0%}   {flag(var / t1 <= th['var_limit_pct_of_tier1'])}")
    print(f"  Duration gap            {dgap:>10.3f}  yrs")
    print(f"  dEVE @ +{cfg['interest_rate_risk']['rate_shock_bps']}bps       {delta_eve:>10.2f}   {abs(delta_eve) / t1:>6.1%} of T1  limit {th['eve_sensitivity_limit_pct_of_tier1']:.0%}   {flag(abs(delta_eve) / t1 <= th['eve_sensitivity_limit_pct_of_tier1'])}")
    el_pct = el / loan_book_total
    print(f"  Expected loss (crude)   {el:>10.2f}   {el_pct:>6.2%} of book  limit {th['expected_loss_limit_pct_of_loan_book']:.0%}   {flag(el_pct <= th['expected_loss_limit_pct_of_loan_book'])}")
    print("=" * 72 + "\n")


# =============================================================================
# Entry point
# =============================================================================

def build_all_tables(cfg: dict, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    """
    Build every table for a given config and RNG, without writing anything.

    Separated from `main()` so tests can generate alternative balance sheets
    under different seeds without touching the project's own bank.db.
    """
    trading_book, price_history = generate_trading_book(cfg, rng)
    loans = generate_loan_book(cfg, rng)
    capital, risk_weights, exposures, liquidity, rate_sensitive = build_static_tables(
        cfg, trading_book, loans
    )
    return {
        "trading_book": trading_book,
        "price_history": price_history,
        "loan_book": loans,
        "capital": capital,
        "risk_weights": risk_weights,
        "exposures": exposures,
        "liquidity": liquidity,
        "rate_sensitive": rate_sensitive,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate the simulated bank balance sheet into bank.db."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the seed in config.yaml. Produces a different but "
             "structurally identical balance sheet — useful for confirming "
             "results are not tuned to one dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write to a different database path instead of the configured one.",
    )
    args = parser.parse_args(argv)

    cfg = deepcopy(load_config())
    if args.seed is not None:
        cfg["seed"] = args.seed
        print(f"Seed overridden: {args.seed} (config default: {load_config()['seed']})")

    rng = np.random.default_rng(cfg["seed"])
    tables = build_all_tables(cfg, rng)

    db_path = args.output or (PROJECT_ROOT / cfg["output"]["database_path"])
    write_database(db_path, tables)

    print(f"\nWrote {db_path}")
    for name, df in tables.items():
        print(f"  {name:<20} {len(df):>8,} rows")

    print_summary(cfg, tables)


if __name__ == "__main__":
    main()
