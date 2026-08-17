# Graph Report - 17_MultiAgent  (2026-08-17)

## Corpus Check
- 22 files · ~20,097 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 361 nodes · 555 edges · 22 communities (19 shown, 3 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 27 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Build Plan & Architecture
- Credit & Capital Risk Engine
- Capital Adequacy Module
- Liquidity Risk Module
- Credit Risk Statistics & Tests
- Market Risk & VaR Backtesting
- Data Generation Pipeline
- Interest Rate Risk Module
- Database Query Layer
- Config & Core Infrastructure
- Robustness Test Design
- Credit Model Quality Tests
- Baseline Threshold Tests
- Seed Independence Tests
- Market Risk Behaviour Tests
- Balance Sheet Integrity Tests
- Structure Stability Tests
- Serialisation & Output Tests
- Interest Rate Behaviour Tests
- Test Configuration
- Core Package Init
- Data Package Init

## God Nodes (most connected - your core abstractions)
1. `load_all()` - 17 edges
2. `config.yaml — Single Source of Assumptions` - 15 edges
3. `compute_credit_risk()` - 12 edges
4. `parametric_var()` - 12 edges
5. `compute_capital_risk()` - 11 edges
6. `expected_loss()` - 11 edges
7. `compute_liquidity_risk()` - 11 edges
8. `alt_results()` - 11 edges
9. `delta_economic_value_of_equity()` - 10 edges
10. `compute_interest_rate_risk()` - 10 edges

## Surprising Connections (you probably didn't know these)
- `Risk Formulas — VaR, EL, CAR, LCR, Duration Gap` --semantically_similar_to--> `Risk Engine (Five Metrics)`  [INFERRED] [semantically similar]
  bank-risk-simulator-build-plan.md → FEATURES.md
- `Report Agent — LLM Narrative Synthesis Node` --semantically_similar_to--> `LLM Abstraction Layer — Provider-Agnostic Interface`  [INFERRED] [semantically similar]
  bank-risk-simulator-build-plan.md → FEATURES.md
- `Agent Architecture — LangGraph fetch_data → 5 parallel agents → aggregate → report` --semantically_similar_to--> `Agent Orchestration — LangGraph StateGraph`  [INFERRED] [semantically similar]
  bank-risk-simulator-build-plan.md → FEATURES.md
- `data()` --uses--> `DatabaseMissingError`  [INFERRED]
  tests/test_integration.py → core/db.py
- `Credit Risk Params — LGD 45%, 5-fold CV, min AUC 0.65` --shares_data_with--> `Credit Risk — PD via LogisticRegression & Expected Loss`  [INFERRED]
  config.yaml → FEATURES.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Five Risk Agents — Parallel Fan-Out / Fan-In Pattern** — features_marketrisk, features_creditrisk, features_capitalrisk, features_liquidityrisk, features_interestraterisk [EXTRACTED 0.95]
- **Config-Driven Deterministic Risk Evaluation Pipeline** — config_singlesourceofassumptions, config_thresholds, features_deterministiccore [EXTRACTED 0.95]
- **LLM Tiered Provider Stack — Ollama → Gemini → Deterministic Floor** — config_llmconfig, requirements_langchain_ollama, requirements_langchain_google_genai [INFERRED 0.85]

## Communities (22 total, 3 thin omitted)

### Community 0 - "Build Plan & Architecture"
Cohesion: 0.05
Nodes (57): Agent Architecture — LangGraph fetch_data → 5 parallel agents → aggregate → report, Bank Balance Sheet Risk Simulator — Build Plan, Data Design — Simulated Balance Sheet in SQLite, Phased Implementation Plan (6 Phases, ~2 Weeks), Report Agent — LLM Narrative Synthesis Node, Risk Formulas — VaR, EL, CAR, LCR, Duration Gap, Tech Stack — Python, pandas, sklearn, SQLite, LangGraph, LangChain, Audit Config — JSONL per-run logging (+49 more)

### Community 1 - "Credit & Capital Risk Engine"
Cohesion: 0.08
Nodes (32): compute_capital_risk(), Compute CAR from the risk-weighted exposures produced by the SQL join. RWA…, build_features(), compute_credit_risk(), CreditRiskResult, gini_from_auc(), DataFrame, CREDIT RISK — Probability of Default and Expected Loss Expected Loss = PD x LGD… (+24 more)

### Community 2 - "Capital Adequacy Module"
Cohesion: 0.09
Nodes (18): capital_adequacy_ratio(), CapitalRiskResult, loss_absorption_capacity(), ndarray, CAPITAL RISK — Capital Adequacy Ratio (CAR) CAR = (Tier 1 + Tier 2 Capital) /…, RWA = sum(exposure x risk weight)., How much capital can be lost before CAR falls to the regulatory minimum. This…, risk_weighted_assets() (+10 more)

### Community 3 - "Liquidity Risk Module"
Cohesion: 0.09
Nodes (17): haircut_value(), liquidity_coverage_ratio(), LiquidityRiskResult, max_deposit_runoff_before_breach(), LIQUIDITY RISK — Liquidity Coverage Ratio (LCR) LCR = High-Quality Liquid…, LCR = HQLA / net stressed outflows., Post-haircut value of a liquid asset., The deposit runoff rate at which LCR falls exactly to its minimum. Solves hqla… (+9 more)

### Community 4 - "Credit Risk Statistics & Tests"
Cohesion: 0.10
Nodes (16): expected_loss(), ks_statistic(), ndarray, Expected Loss = PD x LGD x EAD, summed across exposures. Works elementwise on…, Kolmogorov-Smirnov statistic: the largest gap between the cumulative…, parametrize, Two loans: A: PD 2%, LGD 45%, EAD $1,000,000 -> 0.02 x 0.45 x 1,000,000 =…, PD 5% x LGD 40% x EAD $200,000 = $4,000. (+8 more)

### Community 5 - "Market Risk & VaR Backtesting"
Cohesion: 0.11
Nodes (15): backtest_exceptions(), parametric_var(), Series, Parametric (variance-covariance) VaR. Returned as a POSITIVE number…, Count days where the realised loss exceeded the 1-day VaR. Returns…, Losses of 1, 2, 3, 10, 20 against a VaR of 5. Only 10 and 20 exceed it, so 2…, GUARD: bad inputs must fail loudly, not return a plausible number., With volatility = 1.0 and a 1-day horizon, VaR collapses to the z-score itself:… (+7 more)

### Community 6 - "Data Generation Pipeline"
Cohesion: 0.17
Nodes (19): build_all_tables(), build_static_tables(), generate_loan_book(), generate_trading_book(), load_config(), _logistic(), main(), print_summary() (+11 more)

### Community 7 - "Interest Rate Risk Module"
Cohesion: 0.14
Nodes (12): delta_economic_value_of_equity(), duration_gap(), Leverage-adjusted duration gap, in years. Positive: assets reprice more slowly…, Change in economic value of equity for a parallel rate shock. Returned SIGNED:…, Assets $1000m at duration 4.0 years Liabilities $900m at duration 2.0 years…, DGAP 2.2 years, assets $1000m, +100bps: dEVE = -2.2 x 1000 x 0.01 = -$22.0m…, The mirror image: -100bps with the same gap gains $22.0m., A bank with a zero duration gap is immunised against small parallel moves — no… (+4 more)

### Community 8 - "Database Query Layer"
Cohesion: 0.27
Nodes (17): load_all(), load_capital_position(), load_duration_by_side(), load_liquidity_position(), load_loan_book(), load_loan_book_by_segment(), load_pnl_by_asset_class(), load_rate_sensitive_items() (+9 more)

### Community 9 - "Config & Core Infrastructure"
Cohesion: 0.17
Nodes (14): Any, database_path(), load_config(), Path, Config loading. Single source of truth for every assumption in the project.…, Load and cache config.yaml. Cached so repeated calls are free., connect(), DatabaseMissingError (+6 more)

### Community 10 - "Robustness Test Design"
Cohesion: 0.15
Nodes (7): Bisection calibration must hit the configured target on any seed, within…, The honesty band must hold on data the model has never seen., Calibration is the property most likely to be an accident of one dataset, so it…, Diversification is a structural feature of holding four asset classes, not an…, Corporate riskier than retail riskier than mortgage. Built into the generator…, Economic sanity cannot be seed-dependent., TestStochasticResultsAreStable

### Community 11 - "Credit Model Quality Tests"
Cohesion: 0.20
Nodes (5): The load-bearing test of the whole project. Lower bound: the model must…, Mean predicted PD must match the observed default rate within 10%. Calibration…, A model control, not a statistical one. These signs are not negotiable: if…, Unsecured business credit must carry a higher average PD than secured mortgages…, TestCreditModelQuality

### Community 12 - "Baseline Threshold Tests"
Cohesion: 0.20
Nodes (3): The runoff rate that breaks the bank must exceed the runoff rate assumed. If it…, Every metric passing is not enough — the baseline must also have somewhere to…, TestBaselineThresholds

### Community 13 - "Seed Independence Tests"
Cohesion: 0.25
Nodes (4): The demo depends on a baseline that passes everything. If a different seed…, The test that justified moving the limit from 2.0% to 2.5%: seed 7 reaches…, Passing is not enough — every metric must pass with at least 10% margin. A…, TestBaselineHealthySeedIndependently

### Community 14 - "Market Risk Behaviour Tests"
Cohesion: 0.29
Nodes (4): Portfolio VaR must be below the sum of standalone VaRs. Equal values would mean…, At 99% confidence, roughly 1% of days should breach the 1-day VaR. Allowing up…, Equity carries the highest volatility assumption, so it must produce the…, TestMarketRiskBehaviour

### Community 15 - "Balance Sheet Integrity Tests"
Cohesion: 0.29
Nodes (3): Assets $1,510m, liabilities $1,385m, equity $125m — by construction., RWA must sit below total exposure, because no weight exceeds 100% and several…, TestBalanceSheetIntegrity

### Community 16 - "Structure Stability Tests"
Cohesion: 0.29
Nodes (4): Totals come from config, not from random draws, so they must be identical under…, Segment rescaling must land on the configured totals every time., CAR, LCR and the duration gap must be bit-identical to the baseline, because no…, TestStructureIsSeedIndependent

### Community 17 - "Serialisation & Output Tests"
Cohesion: 0.50
Nodes (3): parametrize, LangGraph state and the JSONL audit log both require plain JSON. numpy scalars…, TestSerialisability

### Community 18 - "Interest Rate Behaviour Tests"
Cohesion: 0.40
Nodes (3): Assets have longer duration than liabilities — the classic maturity-…, Duration is linear, so +100 and -100 must be equal and opposite, and larger…, TestInterestRateBehaviour

## Knowledge Gaps
- **8 isolated node(s):** `Supervisor Agent — LLM Tool Selection`, `Tech Stack — Python, pandas, sklearn, SQLite, LangGraph, LangChain`, `Phased Implementation Plan (6 Phases, ~2 Weeks)`, `Trading Book Config — 40 positions, 4 asset classes, GBM`, `Capital Config — Tier 1 $90m, Tier 2 $25m` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **3 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `compute_credit_risk()` connect `Credit & Capital Risk Engine` to `Credit Risk Statistics & Tests`?**
  _High betweenness centrality (0.090) - this node is a cross-community bridge._
- **Why does `compute_market_risk()` connect `Credit & Capital Risk Engine` to `Market Risk & VaR Backtesting`?**
  _High betweenness centrality (0.077) - this node is a cross-community bridge._
- **Why does `compute_liquidity_risk()` connect `Credit & Capital Risk Engine` to `Liquidity Risk Module`?**
  _High betweenness centrality (0.077) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `config.yaml — Single Source of Assumptions` (e.g. with `Bank Balance Sheet Risk Simulator — FEATURES` and `pyyaml>=6.0`) actually correct?**
  _`config.yaml — Single Source of Assumptions` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Supervisor Agent — LLM Tool Selection`, `Tech Stack — Python, pandas, sklearn, SQLite, LangGraph, LangChain`, `Phased Implementation Plan (6 Phases, ~2 Weeks)` to the rest of the system?**
  _8 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Build Plan & Architecture` be split into smaller, more focused modules?**
  _Cohesion score 0.05012531328320802 - nodes in this community are weakly interconnected._
- **Should `Credit & Capital Risk Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.07610993657505286 - nodes in this community are weakly interconnected._