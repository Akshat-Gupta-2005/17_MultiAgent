"""
CREDIT RISK — Probability of Default and Expected Loss

    Expected Loss = PD x LGD x EAD

  PD  Probability of Default   — will they stop paying?   (modelled here)
  LGD Loss Given Default       — how much is unrecoverable? (assumption, 45%)
  EAD Exposure at Default      — how much is owed?         (loan balance)

Only PD is modelled. LGD comes from config as the Basel Foundation-IRB
supervisory value, used because we have no recovery history of our own.

TWO IDEAS THAT MATTER MORE THAN THE MODEL
------------------------------------------
1. DISCRIMINATION vs CALIBRATION. Discrimination is whether the model ranks
   borrowers correctly (measured by AUC). Calibration is whether the
   predicted probabilities are numerically right — if it says 3%, do 3% of
   them default? A model can rank perfectly and still be badly calibrated.
   Pricing a loan needs calibration; approving one needs discrimination.
   Both are reported below.

2. WHY class_weight='balanced' IS NOT USED. Defaults are ~3.5% of the book,
   and the standard reflex for imbalanced data is to reweight the classes.
   That would be wrong here: reweighting inflates predicted probabilities
   far above the true default rate, destroying calibration, and PD feeds
   directly into an expected-loss figure in dollars. Better a well-
   calibrated model on imbalanced data than a balanced model that lies
   about the level.

EXPECTED vs UNEXPECTED LOSS
---------------------------
Expected loss is a cost of doing business — it is priced into the interest
rate and covered by provisions. Capital exists to absorb UNEXPECTED loss,
the deviation from that average. That is why the expected-loss limit in
config is expressed against the loan book rather than against Tier 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "credit_score",
    "log_income",
    "employment_years",
    "debt_to_income",
]


# =============================================================================
# Pure formulas — no model, no database, fully unit-testable
# =============================================================================

def expected_loss(
    probability_of_default: np.ndarray | float,
    loss_given_default: float,
    exposure_at_default: np.ndarray | float,
) -> float:
    """
    Expected Loss = PD x LGD x EAD, summed across exposures.

    Works elementwise on arrays or on scalars.
    """
    pd_arr = np.asarray(probability_of_default, dtype=float)
    ead_arr = np.asarray(exposure_at_default, dtype=float)

    if np.any((pd_arr < 0) | (pd_arr > 1)):
        raise ValueError("Probability of default must lie in [0, 1]")
    if not 0.0 <= loss_given_default <= 1.0:
        raise ValueError("Loss given default must lie in [0, 1]")
    if np.any(ead_arr < 0):
        raise ValueError("Exposure at default cannot be negative")

    return float(np.sum(pd_arr * loss_given_default * ead_arr))


def gini_from_auc(auc: float) -> float:
    """
    Gini = 2 * AUC - 1. Credit risk teams quote Gini; ML teams quote AUC.
    They are the same information on different scales: AUC 0.5 (no skill)
    is Gini 0, AUC 1.0 (perfect) is Gini 1.
    """
    return 2.0 * auc - 1.0


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Kolmogorov-Smirnov statistic: the largest gap between the cumulative
    distributions of defaulters and non-defaulters. It answers "at the best
    possible cut-off, how cleanly does the score separate the two groups?"
    Still standard in scorecard development alongside AUC.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def build_features(loans: pd.DataFrame) -> pd.DataFrame:
    """
    Assemble the model matrix.

    Income enters as a LOG. Income is heavily right-skewed, and the effect of
    an extra $10k differs enormously between a $30k and a $300k borrower —
    a log transform makes the relationship roughly linear, which is what a
    linear model needs.

    Loan type is one-hot encoded with drop_first: with three products, two
    indicators carry all the information and the third would be perfectly
    collinear with the intercept.
    """
    features = pd.DataFrame(index=loans.index)
    features["credit_score"] = loans["credit_score"].astype(float)
    features["log_income"] = np.log(loans["borrower_income"])
    features["employment_years"] = loans["employment_years"].astype(float)
    features["debt_to_income"] = loans["debt_to_income"].astype(float)

    segment_dummies = pd.get_dummies(loans["loan_type"], prefix="type", drop_first=True)
    return pd.concat([features, segment_dummies.astype(float)], axis=1)


# =============================================================================
# Result container
# =============================================================================

@dataclass
class CreditRiskResult:
    expected_loss_musd: float
    loan_book_musd: float
    expected_loss_pct_of_book: float
    average_pd: float
    observed_default_rate: float
    loss_given_default: float
    auc: float
    gini: float
    ks: float
    brier_score: float
    calibration_ratio: float
    n_loans: int
    n_defaults: int
    expected_loss_by_segment: dict[str, float] = field(default_factory=dict)
    average_pd_by_segment: dict[str, float] = field(default_factory=dict)
    feature_coefficients: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def headline(self) -> str:
        return (
            f"Expected loss: ${self.expected_loss_musd:,.2f}m "
            f"({self.expected_loss_pct_of_book:.2%} of book), AUC {self.auc:.3f}"
        )


# =============================================================================
# Orchestration
# =============================================================================

def compute_credit_risk(data: dict, cfg: dict) -> CreditRiskResult:
    """
    Train the PD model and compute expected loss.

    Probabilities come from `cross_val_predict`: every loan is scored by a
    model fitted on folds that excluded it. Scoring loans with a model that
    was trained on them would inflate every metric here — the model has
    already seen the answer. Cross-validation gives an out-of-sample PD for
    all 5,000 loans rather than only a held-out quarter, which makes the
    metrics both honest and less noisy.
    """
    cr_cfg = cfg["credit_risk"]
    lgd = cr_cfg["lgd"]

    loans = data["loan_book"]
    X = build_features(loans)
    y = loans["defaulted"].to_numpy()

    # Scaling matters for two reasons: LogisticRegression's default L2
    # penalty shrinks large-scale coefficients unfairly (credit_score runs
    # to 850, debt_to_income to ~1), and the solver converges faster.
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ]
    )

    cv = StratifiedKFold(
        n_splits=cr_cfg["cv_folds"], shuffle=True, random_state=cfg["seed"]
    )
    pd_estimates = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    auc = float(roc_auc_score(y, pd_estimates))
    brier = float(brier_score_loss(y, pd_estimates))
    observed_rate = float(y.mean())
    average_pd = float(pd_estimates.mean())

    # Fit once on all data to expose interpretable coefficients. Sign checks
    # are a genuine model control: a positive coefficient on credit_score
    # would mean better borrowers default MORE, which would indicate a bug.
    model.fit(X, y)
    # Cast to native float, not np.float64: these results are serialised to
    # JSON for the audit log, and json.dumps cannot encode numpy scalars.
    coefficients = {
        str(name): float(coef)
        for name, coef in zip(X.columns, model.named_steps["logit"].coef_[0])
    }

    ead = loans["loan_amount"].to_numpy()
    total_el = expected_loss(pd_estimates, lgd, ead) / 1e6
    loan_book_musd = float(ead.sum() / 1e6)

    el_by_segment, pd_by_segment = {}, {}
    for segment in sorted(loans["loan_type"].unique()):
        mask = (loans["loan_type"] == segment).to_numpy()
        el_by_segment[str(segment)] = expected_loss(pd_estimates[mask], lgd, ead[mask]) / 1e6
        pd_by_segment[str(segment)] = float(pd_estimates[mask].mean())

    return CreditRiskResult(
        expected_loss_musd=total_el,
        loan_book_musd=loan_book_musd,
        expected_loss_pct_of_book=total_el / loan_book_musd if loan_book_musd else 0.0,
        average_pd=average_pd,
        observed_default_rate=observed_rate,
        loss_given_default=lgd,
        auc=auc,
        gini=gini_from_auc(auc),
        ks=ks_statistic(y, pd_estimates),
        brier_score=brier,
        # Calibration ratio: mean predicted PD / actual default rate.
        # 1.0 is perfect. Below 1 understates risk, above 1 overstates it.
        calibration_ratio=average_pd / observed_rate if observed_rate else float("nan"),
        n_loans=int(len(loans)),
        n_defaults=int(y.sum()),
        expected_loss_by_segment=el_by_segment,
        average_pd_by_segment=pd_by_segment,
        feature_coefficients=coefficients,
    )
