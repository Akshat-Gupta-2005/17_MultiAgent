# Bank Balance Sheet Risk Simulator — Build Plan

A multi-agent LangGraph system that simulates a small bank's balance sheet and runs five specialist agents — Market, Credit, Capital, Liquidity, and Interest Rate Risk — each producing a real metric, aggregated into a plain-English risk report by an LLM agent. Built to directly answer JPMC's CTC Risk JD, which asks for exactly this set of risk types plus GenAI/LangChain/LangGraph familiarity.

---

## 1. Tech Stack

| Layer | Tool | Why |
|---|---|---|
| Language | Python 3.11+ | your primary language |
| Data manipulation | pandas, NumPy | already on your resume |
| ML (Credit Risk) | scikit-learn (LogisticRegression) | already on your resume |
| Storage | SQLite (via `sqlite3`, no server needed) | gives you a genuine SQL bullet — your resume currently claims SQL with no project evidence |
| Agent orchestration | LangGraph | named explicitly in the JD |
| LLM calls / tool wrapping | LangChain | named explicitly in the JD |
| LLM backend | Google Gemini (free API tier) or Ollama (fully local, free) | you have no Anthropic API/Platform key on file, and you've already used both Gemini and Ollama in your n8n projects — no new tool to learn |
| Visualization | Matplotlib / Seaborn | already on your resume |
| Optional UI | Streamlit | quick dashboard, not required for the core project |
| Testing | pytest | optional but makes each risk formula independently verifiable |

**On the LLM backend specifically:** LangChain needs *some* model to call for the report-writing agent. Since you don't have a paid API key, two zero-cost options:
- **Google AI Studio → Gemini API free tier** (`langchain-google-genai`) — generous free quota, works over the internet.
- **Ollama** running a small local model (e.g. `llama3.1:8b`) — completely free, no rate limits, no internet dependency, but needs a reasonably capable machine.

Either is fine; pick whichever matches what you used in your n8n workflows so you're not learning a new integration mid-project.

---

## 2. Data Design — the Simulated Balance Sheet

Generate synthetic but internally-consistent data with NumPy, store it in SQLite so your agents genuinely query SQL rather than just reading a CSV in pandas.

**Tables:**
- `trading_book(position_id, asset_class, quantity, price, daily_return_history)` — for Market Risk
- `loan_book(loan_id, borrower_income, credit_score, loan_amount, employment_years, existing_debt, defaulted)` — for Credit Risk (the `defaulted` column simulated via a logistic function + noise, used to train the classifier)
- `capital(tier1_capital, tier2_capital)` and `risk_weighted_exposures(exposure_id, asset_class, exposure_amount, risk_weight)` — for Capital Risk
- `liquidity(cash_and_equivalents, govt_bonds_hqla, short_term_liabilities, wholesale_funding)` — for Liquidity Risk
- `rate_sensitive(asset_or_liability, amount, duration)` — for Interest Rate Risk

A single `generate_data.py` script using `numpy.random` (normal/lognormal for prices, Bernoulli for defaults) populates all five tables into `bank.db`.

---

## 3. Risk Formulas (kept deliberately simple — no exotic finance math)

- **Market Risk (VaR):** Parametric VaR = `position_value × z_score(confidence) × daily_volatility × sqrt(holding_period)`. Compute daily volatility from the simulated return history with NumPy.
- **Credit Risk (PD / Expected Loss):** Train `sklearn.LogisticRegression` on loan features → Probability of Default (PD) per loan. Then `Expected Loss = PD × LGD × EAD` (use a standard assumption like LGD = 45%, EAD = outstanding loan amount).
- **Capital Risk (CAR):** `CAR = (Tier1 + Tier2 Capital) / Risk-Weighted Assets`, where RWA = Σ(exposure × risk_weight) using simplified Basel-style weights (0% govt bonds, 20% interbank, 50% mortgages, 100% corporate loans).
- **Liquidity Risk (LCR):** `LCR = HQLA / Net Cash Outflows (30-day stressed)`. HQLA = cash + govt bonds. Net outflows = a stressed percentage of deposits + 100% of wholesale funding (pick reasonable stress assumptions, document them).
- **Interest Rate Risk (Duration Gap):** `DGAP = D_assets − (Liabilities/Assets) × D_liabilities`, then `ΔEconomic Value of Equity ≈ −DGAP × Assets × Δrate` for a chosen rate shock (e.g. +100bps).

Each formula is a self-contained pandas/NumPy function you can unit-test independently before touching any agent code.

---

## 4. Agent Architecture (LangGraph)

```
                ┌─────────────────┐
                │   fetch_data     │  (SQL queries against bank.db)
                └────────┬─────────┘
                         │
        ┌────────┬───────┼───────┬────────┐
        ▼        ▼       ▼       ▼        ▼
   [Market]  [Credit] [Capital][Liquidity][Interest Rate]
   Risk Agent Risk Agent Agent   Agent      Risk Agent
        │        │       │       │        │
        └────────┴───────┼───────┴────────┘
                         ▼
                ┌─────────────────┐
                │  aggregate_node  │  (collects all 5 outputs into shared state)
                └────────┬─────────┘
                         ▼
                ┌─────────────────┐
                │  report_agent    │  (LLM call → plain-English Enterprise
                │  (LangChain)     │   Risk Summary + flags any breach)
                └─────────────────┘
```

- **State:** a `TypedDict` (e.g. `market_risk`, `credit_risk`, `capital_ratio`, `liquidity_ratio`, `duration_gap`, `report`) passed through the graph — this is standard LangGraph practice.
- **The five specialist "agents"** don't need to be full LLM agents individually — they can be plain Python functions wrapping your risk formulas, registered as LangGraph nodes (or as LangChain `Tool`s if you want an LLM to decide when to call them). Either is defensible as "multi-agent"; wrapping them as callable tools is the more resume-accurate framing since it shows you understand tool-calling, not just function chaining.
- Since the five risk calculations are independent of each other in this version, they can run in **parallel** in the graph (LangGraph supports fan-out/fan-in), which is a nice, honest technical detail to mention in an interview.
- **Report agent** is the only node that actually calls an LLM — it takes the five computed numbers and writes a short narrative summary, flagging anything that breaches a threshold you define (e.g. CAR < 8%, LCR < 100%).

---

## 5. Phase-Wise Implementation Plan

**Phase 1 — Environment & Data (Day 1–2)**
- Set up repo, virtual environment, install dependencies.
- Write `generate_data.py`, create and populate `bank.db` (SQLite).
- Deliverable: five populated tables you can query with plain SQL.

**Phase 2 — Risk Calculation Engine (Day 3–5)**
- Write each risk formula as an isolated, testable function in `risk_engine/` (one file per risk type).
- Sanity-check each output manually against hand-calculated expected ranges.
- Deliverable: five working, independently-callable risk functions — no agents yet.

**Phase 3 — SQL Integration (Day 6–7)**
- Replace any pandas-only data loading with actual SQL queries (`SELECT` statements with joins/aggregations where relevant) against `bank.db`.
- Deliverable: your genuine SQL evidence for the resume — a project where SQL queries feed real risk calculations.

**Phase 4 — LangGraph Multi-Agent Orchestration (Day 8–10)**
- Wrap each risk function as a LangChain `Tool` (or LangGraph node).
- Build the `StateGraph`: `fetch_data → [5 parallel risk nodes] → aggregate → report_agent`.
- Deliverable: running the graph end-to-end prints/returns five risk numbers.

**Phase 5 — Report Generation & Visualization (Day 11–12)**
- Wire the report agent to your chosen LLM (Gemini or Ollama) with a prompt template that takes the five metrics and produces a short narrative + flags breaches.
- Add Matplotlib/Seaborn charts (e.g. a simple risk-dashboard PNG or a bar chart of the five metrics against thresholds).
- Deliverable: running `main.py` produces a text report and a chart from a single balance sheet snapshot.

**Phase 6 — Optional Stretch (Day 13–14, skip if short on time)**
- Add a "scenario/stress" node before the risk agents (e.g. "rates +100bps" or "defaults +20%") that perturbs the data and re-runs the graph, so the risk agents actually respond to a shock instead of a static snapshot.
- Wrap in a minimal Streamlit UI so it's demoable, not just a script.

Total estimate: **~2 weeks part-time**, skippable Phase 6 if the deadline is tight.

---

## 6. Suggested Repo Structure

```
bank-risk-simulator/
├── data/
│   ├── generate_data.py
│   └── bank.db
├── risk_engine/
│   ├── market_risk.py
│   ├── credit_risk.py
│   ├── capital_risk.py
│   ├── liquidity_risk.py
│   └── interest_rate_risk.py
├── agents/
│   ├── tools.py        # wraps risk_engine functions as LangChain tools
│   ├── graph.py         # LangGraph StateGraph definition
│   └── report_agent.py
├── tests/
│   └── test_risk_engine.py
├── main.py               # entrypoint — runs the graph, prints/saves the report
├── requirements.txt
└── README.md
```

---

## 7. Resume Bullet (once built)

Something like:

> **Bank Balance Sheet Risk Simulator** — Multi-agent LangGraph pipeline computing Market (VaR), Credit (PD/Expected Loss via sklearn), Capital (CAR), Liquidity (LCR), and Interest Rate (duration gap) risk off a simulated balance sheet stored in SQLite; LLM report agent synthesizes results into a plain-English Enterprise Risk Summary flagging threshold breaches.
> Tech Stack: Python · LangGraph · LangChain · scikit-learn · pandas · NumPy · SQLite · Matplotlib

This single bullet touches every keyword in the JD's required-skills section.

---

## 8. Definition of Done

You can call this resume-ready once: all five risk numbers compute correctly on your synthetic data, the LangGraph pipeline runs end-to-end without manual intervention, the report agent produces a coherent summary, and you have a README explaining the formulas and assumptions (this last part matters — being able to explain *why* CAR uses those risk weights, or why LCR uses those stress assumptions, is what turns this from "keyword project" into something you can actually defend in an interview).
