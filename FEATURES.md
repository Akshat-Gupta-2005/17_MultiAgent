# FEATURES — Bank Balance Sheet Risk Simulator

Living document. Updated at the end of every working session, as part of the work.

**Last updated:** 2026-08-15 — **Day 2 complete.** Risk engine and SQL layer are
`Done`. All five metrics compute off real SQL queries; **80 tests pass**. Credit model
lands at **AUC 0.753** with a **0.999 calibration ratio** — honest, not suspicious.

---

## Status legend

| Status | Meaning |
|---|---|
| `Planned` | Agreed, not started |
| `Building` | In progress right now |
| `Done` | Implemented and tested |
| `Cut` | Deliberately dropped — see Decisions Log for why |

⭐ = **interview bonus point.** These are the items that generate a question worth answering well. Explained in full in [Interview Talking Points](#interview-talking-points).

---

## 1. Foundation

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| Python 3.12 venv | `Done` | 3.12.13 via `uv`. Deliberately *not* the system 3.14 — all 30+ deps installed clean, zero wheel builds | `.venv/`, `requirements.txt` | |
| `config.yaml` | `Done` | Single home for every assumption: LGD, stress %, risk weights, thresholds, VaR confidence, durations, seed. Every number carries an inline justification | `config.yaml` | ⭐ |
| Fixed random seed | `Done` | Seed 42 drives every draw; regeneration is bit-identical | `config.yaml`, `generate_data.py` | ⭐ |
| Secrets hygiene | `Done` | `.env` gitignored, `.env.example` committed. Verified: `git add --dry-run` tracks 8 files, no `.env`, no `.db`, no `.venv` | `.env.example`, `.gitignore` | |
| Git repository | `Done` | Initialised on `main`. **First commit not yet made** — awaiting your go-ahead | `.git/` | |
| Auto-generating DB | `Planned` | `main.py` detects missing `bank.db` and builds it — clone and run one command, no setup | `main.py` | ⭐ |

---

## 2. Data Layer

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| `schema.sql` | `Done` | 8 tables with CHECK constraints, foreign keys, and indexes | `data/schema.sql` | ⭐ |
| `generate_data.py` | `Done` | Balance sheet ties out exactly: assets 1510, liabs 1385, equity 125, loans 1000.0, trading 120.0 | `data/generate_data.py` | |
| `trading_book` table | `Done` | 40 positions across 4 asset classes, GBM price paths | `bank.db` | |
| `price_history` table | `Done` | **Split out of the original plan's list-in-a-column design** — 20,000 rows, one per position per day. `LAG()` reproduces stored returns exactly | `bank.db` | ⭐ |
| `loan_book` table | `Done` | 5,000 loans across mortgage / retail / corporate segments | `bank.db` | |
| Noise in `defaulted` | `Done` | Latent unobserved factor (σ=1.1), never persisted. Default rate falls 8.70% → 0.51% across score bands: real signal, capped ceiling | `data/generate_data.py` | ⭐⭐ |
| Default rate calibration | `Done` | Intercept solved by bisection to hit the 3.5% target exactly (realised 3.46%). Fixes the *level* without touching the *ranking* | `data/generate_data.py` | ⭐⭐ |
| `capital` + `exposures` | `Done` | Exposures **derived from the generated books**, not restated as constants — the balance sheet cannot drift out of sync | `bank.db` | ⭐ |
| `risk_weights` reference table | `Done` | Weights joined at query time rather than duplicated per exposure row | `bank.db` | ⭐ |
| `liquidity` table | `Done` | Cash, HQLA, **retail deposits** (missing from the original plan), wholesale funding, short-term liabilities, term debt | `bank.db` | |
| `rate_sensitive` table | `Done` | 11 items, one row each. Aggregate durations **computed by SQL**, never asserted | `bank.db` | ⭐ |
| Baseline sanity summary | `Done` | Generator prints all crude metrics vs thresholds on every run — catches a mis-sized balance sheet on day one, not after five risk modules | `data/generate_data.py` | ⭐ |
| Data dictionary | `Planned` | Every table and column documented | `README.md` | |

---

## 3. Risk Engine (deliberately simple math)

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| Market Risk — Parametric VaR | `Done` | $1.79m (99%, 10-day) = 2.0% of Tier 1 | `risk_engine/market_risk.py` | |
| VaR backtesting | `Done` | Counts days where realised loss exceeded 1-day VaR: **6 in 499 = 1.20% vs 1.00% expected**. Basel traffic-light test in miniature — measures the normality assumption instead of asserting it | `risk_engine/market_risk.py` | ⭐⭐⭐ |
| Diversification benefit | `Done` | Portfolio VaR $1.79m vs $2.79m sum-of-standalone = **35.7% benefit**. Free, because portfolio P&L is aggregated before the volatility estimate — no covariance matrix needed | `risk_engine/market_risk.py` | ⭐⭐ |
| Credit Risk — PD via LogisticRegression | `Done` | Scaled pipeline, 5-fold cross-validated out-of-sample PDs for all 5,000 loans | `risk_engine/credit_risk.py` | |
| Credit Risk — Expected Loss | `Done` | $15.92m = 1.59% of book | `risk_engine/credit_risk.py` | |
| Honest model evaluation | `Done` | **AUC 0.753, Gini 0.507, KS 0.392, Brier 0.032** — squarely in the real-world 0.70–0.80 band | `risk_engine/credit_risk.py` | ⭐⭐ |
| PD calibration | `Done` | Mean predicted PD 3.457% vs observed 3.460% — **calibration ratio 0.999**. `class_weight='balanced'` deliberately NOT used: it would have destroyed this | `risk_engine/credit_risk.py` | ⭐⭐⭐ |
| Coefficient sign checks | `Done` | Asserted as tests: better score → less default, more debt → more default. A model control, not a statistical one | `tests/test_integration.py` | ⭐⭐ |
| Capital Risk — CAR | `Done` | 14.45% (Tier 1 11.31%), RWA $796m, density 0.527 | `risk_engine/capital_risk.py` | |
| Loss absorption capacity | `Done` | Translates the ratio into dollars: **$51.3m of losses absorbable** before an 8% breach. The form a board actually understands | `risk_engine/capital_risk.py` | ⭐⭐ |
| Liquidity Risk — LCR | `Done` | 121.27% — HQLA $325m vs $268m stressed outflows | `risk_engine/liquidity_risk.py` | |
| Max survivable runoff | `Done` | Solves for the deposit run that breaks LCR: **15.28%** vs the 10% assumed. Reverse stress testing, already working | `risk_engine/liquidity_risk.py` | ⭐⭐⭐ |
| Interest Rate Risk — Duration Gap + ΔEVE | `Done` | Gap 0.802 yrs, ΔEVE −$12.11m @ +100bps (13.5% of Tier 1) | `risk_engine/interest_rate_risk.py` | |
| Multi-scenario rate shocks | `Done` | −200/−100/+100/+200/+300bps computed every run. +300bps breaches the EVE limit at 40% of Tier 1 | `risk_engine/interest_rate_risk.py` | ⭐ |
| Golden-value unit tests | `Done` | **49 tests**, every expected value hand-computed *before* running the code, arithmetic shown in each docstring | `tests/test_risk_engine.py` | ⭐⭐ |
| Integration tests | `Done` | **31 tests** against the real database — balance-sheet integrity, JSON-serialisability, model quality, threshold headroom | `tests/test_integration.py` | ⭐⭐ |
| Seed-robustness tests | `Done` | **39 tests** regenerating the entire balance sheet under 3 unrelated seeds and re-asserting every invariant. Proves results are not tuned to one lucky dataset | `tests/test_robustness.py` | ⭐⭐⭐ |
| `--seed` / `--output` CLI | `Done` | Regenerate an alternative balance sheet in one command without touching the project database | `data/generate_data.py` | ⭐ |
| Anti-overfitting guard test | `Done` | Asserts AUC ≤ 0.90 — fails the build if the latent factor stops masking the generating process. Guards against a *silent* failure that would still produce numbers | `tests/test_integration.py` | ⭐⭐⭐ |

---

## 4. SQL Layer

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| Real SQL, not `SELECT *` | `Done` | `LAG()` window function for daily P&L, join to `risk_weights` for RWA, SQL-computed weighted-average durations, grouped aggregations throughout | `data/queries.py` | ⭐⭐ |
| SQL feeds the risk math | `Done` | Every one of the five modules sources its data through `queries.py`. No pandas-only loading anywhere | `risk_engine/*` | ⭐ |
| Read-only DB connections | `Done` | Enforced via SQLite URI mode, not convention. The risk engine cannot write to the balance sheet even by accident | `core/db.py` | ⭐ |
| Single-pass data loading | `Done` | `load_all()` opens one connection for all five modules — matches the graph's `fetch_data` → fan-out shape | `data/queries.py` | ⭐ |
| Clear error on missing DB | `Done` | SQLite silently creates a blank file on connect; this raises with the fix command instead | `core/db.py` | |

---

## 5. LLM Abstraction Layer

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| Provider-agnostic interface | `Planned` | One interface, swappable backends | `llm/provider.py` | |
| Ollama primary | `Planned` | `qwen2.5:7b-instruct` local — free, offline, no rate limits | `llm/ollama_provider.py` | |
| Gemini fallback | `Planned` | Free tier, triggers when Ollama is down **or returns unparseable output** | `llm/gemini_provider.py` | ⭐ |
| Deterministic floor | `Planned` | If no LLM produces valid output: baseline scenario + templated report. Pipeline never fails to produce numbers | `llm/fallback.py` | ⭐⭐⭐ |
| Model bake-off note | `Planned` | llama3.2:3b vs qwen2.5:7b on tool-call reliability — model chosen on evidence | `README.md`, `FEATURES.md` | ⭐ |

---

## 6. Agent Orchestration (LangGraph)

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| `StateGraph` + TypedDict state | `Planned` | Shared state threaded through all nodes | `agents/graph.py` | |
| Risk functions as LangChain tools | `Planned` | Five callable tools the supervisor can select | `agents/tools.py` | |
| Supervisor node | `Planned` | LLM decides which tools to invoke from the user's question | `agents/supervisor.py` | ⭐⭐ |
| Parallel fan-out / fan-in | `Planned` | Five independent risk tools run concurrently | `agents/graph.py` | ⭐ |
| `aggregate` node | `Planned` | Collects outputs; **breach detection computed in Python, never by the LLM** | `agents/aggregate.py` | ⭐⭐⭐ |
| `report_agent` node | `Planned` | LLM writes narrative prose from pre-computed facts only | `agents/report_agent.py` | |

---

## 7. Natural-Language Scenarios ⭐ *headline feature*

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| NL scenario input | `Planned` | `python main.py "what if rates rise 200bps and defaults jump 20%?"` | `main.py` | ⭐⭐⭐ |
| `ScenarioSpec` (Pydantic) | `Planned` | Structured output schema the LLM must conform to | `agents/scenario.py` | ⭐⭐ |
| `parse_scenario` node | `Planned` | NL → validated `ScenarioSpec`; falls back to baseline if unparseable | `agents/scenario.py` | |
| `apply_shock` node | `Planned` | Pure Python — perturbs the data per the spec. No LLM involvement | `agents/shock.py` | ⭐ |
| Baseline vs stressed diff | `Planned` | Falls out free: every run computes both, reported side by side with breaches flagged | `agents/aggregate.py` | ⭐ |

---

## 8. Auditability ⭐

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| JSONL run log | `Planned` | Every node/tool call: inputs, outputs, latency, timestamp, which LLM served it | `audit/logger.py`, `runs/*.jsonl` | ⭐⭐⭐ |
| Fallback events logged | `Planned` | Records when and why a provider fell through to the next tier | `audit/logger.py` | ⭐⭐ |
| Run replay from log | `Planned` | Any past run reconstructable from its JSONL | `audit/replay.py` | ⭐ |

---

## 9. Output & Presentation

| Feature | Status | What it does | Lives in | ⭐ |
|---|---|---|---|---|
| Plain-English risk report | `Planned` | Narrative summary + explicit breach flags | stdout + `output/report.md` | |
| Matplotlib dashboard | `Planned` | Five metrics against their thresholds, one PNG | `output/dashboard.png` | |
| README with real output up top | `Planned` | Actual report text and chart in the first screenful | `README.md` | ⭐⭐ |
| Formula + assumptions doc | `Planned` | *Why* CAR uses those weights, *why* those stress percentages | `README.md` | ⭐⭐⭐ |

---

## 10. Deferred / Not Selected

| Feature | Status | Note |
|---|---|---|
| Reverse stress testing | `Planned` *(stretch)* | Binary-search the shock that breaches each threshold — "CAR breaks at +237bps." Not originally selected; added on Day 8 **if on schedule**. Cheapest impact-per-hour item remaining, since `apply_shock` already exists by then. ⭐⭐⭐ |
| GitHub Actions CI | `Cut` | Not selected. 20 min of work for a green pytest badge — reconsider at polish stage |
| Streamlit UI | `Cut` | Not selected. CLI + README output is sufficient for a portfolio repo |
| Portfolio VaR (covariance matrix) | `Cut` | Depth over breadth was declined — math stays simple by choice |
| Expected Shortfall | `Cut` | Same reason. Worth *mentioning* in README as known-next-step |
| PD-driven RWA (IRB-style) | `Cut` | Would link credit → capital risk. Adds real dependency but also real complexity |
| HQLA Level 1/2A/2B tiering | `Cut` | Same reason |
| ΔNII alongside ΔEVE | `Cut` | Same reason |

---

## Interview Talking Points

The features above marked ⭐ exist because they generate good questions. Here's what to say when they come up.

### ⭐⭐⭐ "LLM at the edges, deterministic core"
The single strongest idea in this project. The model translates human language into a spec on the way in, and numbers into English on the way out. It **never does arithmetic and never decides whether a threshold was breached** — that's Python, against thresholds in `config.yaml`. Most GenAI portfolio projects let the model do the math; a bank's first question is "what stops it hallucinating a number?" and this is a real architectural answer, not a promise.

### ⭐⭐⭐ Three-tier fallback (Ollama → Gemini → deterministic)
The fallback triggers on *unparseable output*, not just a dead server — which is the failure mode people forget. Beneath both LLMs is a deterministic floor: baseline scenario, templated report. **A model having a bad day is never an outage.** This is availability engineering around a nondeterministic component, which is exactly the concern banks have about deploying GenAI.

### ⭐⭐⭐ Full audit trail
Every tool call, its inputs, outputs, latency, and which provider served it, in a replayable JSONL. In a regulated function, "the agent's decisions are fully auditable and reproducible" is worth more than any model sophistication. Costs about two hours.

### ⭐⭐⭐ Natural-language scenario input
The demo moment — and the only part of the system a plain script couldn't do. Note the honest framing: it isn't impressive because it uses an LLM, it's impressive because the LLM's output is **constrained to a validated Pydantic schema** and rejected if it doesn't conform.

### ⭐⭐⭐ Documented assumptions
"Why 45% LGD? Why 8% CAR? Why those stress percentages?" Every one of those numbers lives in `config.yaml`, and the README says why. Pointing at one file beats reciting from memory, and it means the assumptions can be varied and re-run — which is the actual point of a risk model.

### ⭐⭐⭐ Results proven across 8 independently generated balance sheets
Everything was developed against one dataset (seed 42), which risks thresholds being quietly tuned to one lucky sample. So the whole pipeline was re-run under 8 unrelated seeds before building anything further. **It found a real problem:** expected loss ranged 1.45%–1.83% of the loan book against a 2.0% limit, leaving one seed with 8% headroom — a different dataset would have shown a spurious baseline breach. The limit moved to 2.5% *on that evidence*, and 3 seeds are now permanently in the test suite.

Two things make this worth raising unprompted. First, "my thresholds are calibrated on evidence, not vibes" is a validation mindset rather than a modelling one. Second, it surfaced the fact that **CAR, LCR and ΔEVE were bit-identical across all 8 seeds** — they derive from config constants, so a seed swap only genuinely re-tests market and credit risk. Knowing which parts of your own system a test actually exercises is a sharper answer than any single metric.

### ⭐⭐ The bug the robustness tests found immediately
`with sqlite3.connect(...)` commits the transaction but does **not** close the connection — a well-known Python gotcha. The leaked handle was invisible while the generator script exited straight afterwards, and surfaced the instant a test tried to delete a temp database. Worth telling as a story: the tests earned their keep on their first run, and the class of bug (works in the happy path, breaks under reuse) is exactly what integration tests exist to catch.

### ⭐⭐⭐ VaR backtesting — measuring the assumption instead of asserting it
Parametric VaR assumes daily P&L is normally distributed. It isn't; real markets have fat tails, so VaR understates crisis losses. Rather than footnote that, the engine counts how often the realised loss actually exceeded the 1-day VaR: **6 exceptions in 499 days, 1.20% against 1.00% expected.** Close, because the simulated prices really are near-normal — which is itself the point. On real market data that number would run high, and you'd be able to say exactly how high. This is the Basel traffic-light backtest in miniature, and it's the difference between quoting a VaR and understanding one.

### ⭐⭐⭐ PD calibration, and the trap that destroys it
Defaults are 3.5% of the book. Every ML instinct says "imbalanced data — use `class_weight='balanced'`." **That would be wrong here**, and knowing why is the answer worth having. Reweighting inflates predicted probabilities far above the true default rate. It might even raise AUC. But PD is multiplied by exposure to produce a dollar loss figure, so an inflated PD produces an inflated dollar number — the model would be well-ranked and numerically false. The result: mean predicted PD 3.457% against an observed 3.460%, a calibration ratio of **0.999**. Discrimination and calibration are different properties, and only one of them survives reweighting.

### ⭐⭐⭐ The test that asserts the model isn't too good
`test_auc_is_honest` requires AUC ≤ 0.90. That looks backwards until you remember the labels were generated from these same features. If the latent factor ever stopped masking the generating process, the model would start recovering its own generator — and nothing would break. The pipeline would run, a number would appear, and it would be a lie. **Silent failures need explicit tests**, and pointing at a test that fails when results get *too good* is a memorable thing to be able to do.

### ⭐⭐⭐ Reverse stress testing, already working
The liquidity module doesn't only report "LCR is 121%." It solves for the shock that breaks it: **the bank survives a 15.28% deposit run and fails past that.** Same idea in capital: **$51.3m of losses absorbable before an 8% breach.** A ratio tells you where you stand; this tells you how far you can be pushed — and it converts a percentage into the dollar figure a board can act on.

### ⭐⭐ Diversification benefit, for free
Portfolio VaR is $1.79m; summing each asset class's standalone VaR gives $2.79m. The **35.7% gap is the diversification benefit** — and it costs nothing to compute, because aggregating daily P&L *before* estimating volatility captures correlation implicitly. No covariance matrix required. Summing standalone VaRs would implicitly assume every asset class crashes together, and "why don't you just add them up?" is a classic interview probe.

### ⭐⭐ Honest model evaluation
The synthetic `defaulted` label is generated from the loan features, so a naive build trains a model to recover its own generator and reports a suspicious ~0.99 AUC. Adding a latent unobserved factor breaks that circularity. **Volunteer this before you're asked** — noticing the flaw in your own synthetic data is a stronger signal than any metric you could report.

### ⭐⭐ Golden-value tests
Each risk formula is tested against hand-computed numbers. Also mention what it did for you: computing the expected values by hand *is* how you learned the finance, so the test suite is the evidence you understand the math rather than having copied a formula.

### ⭐⭐ Real SQL
Joins, aggregations, `CASE`-based risk-weight assignment, window functions over `price_history`. The distinction to draw: `SELECT *` followed by pandas isn't SQL work — the queries here do real computation before Python sees the data.

### ⭐⭐ Supervisor agent
What makes it genuinely multi-agent rather than a hardcoded pipeline: the LLM *selects* which tools to invoke. Be ready for the sharp version of the question — "why did this need LangGraph instead of five function calls?" The answer is tool selection plus state accumulation across a shock-and-rerun cycle, not just fan-out.

### ⭐ Model chosen on evidence
llama3.2:3b was on the machine already but is unreliable at tool calling; qwen2.5:7b-instruct was pulled and compared. Small point, but "I benchmarked rather than guessed" is always worth saying.

### ⭐ Schema design judgment
The original plan had return history stuffed into a single column. Splitting it into `price_history` fixed the normalization *and* unlocked window functions. Small, real, and the kind of thing that shows you design schemas rather than accept them.

### ⭐ Runs on first clone
One command, auto-generates the database, fixed seed so the README numbers reproduce. A reviewer spends about 90 seconds on a repo — most portfolio projects don't run in that window.

---

## Decisions Log

| Date | Decision | Why |
|---|---|---|
| 2026-08-15 | Math stays textbook-simple across all five risks | Depth in the finance reads identically to a reviewer in 90 seconds; the ambition goes into orchestration and rigor instead |
| 2026-08-15 | Supervisor agent over static DAG | A pure fan-out DAG isn't defensible as "multi-agent"; tool selection is |
| 2026-08-15 | Ollama primary, Gemini fallback | Local-first keeps it free and offline; Gemini covers reliability |
| 2026-08-15 | Pull `qwen2.5:7b-instruct` | Existing llama3.2 is 3B and unreliable at tool calling, which the supervisor depends on entirely |
| 2026-08-15 | Python 3.11/3.12, not system 3.14 | Avoids dependency-pin breakage under time pressure |
| 2026-08-15 | `price_history` split into its own table | Original design put a list in a column; the split also enables window functions |
| 2026-08-15 | Added `deposits` to `liquidity` | LCR needs stressed deposit outflows; the original schema had no deposits |
| 2026-08-15 | `bank.db` gitignored, auto-generated | No binaries in the repo, but still one-command clone-and-run |
| 2026-08-15 | Streamlit and CI cut | Not selected; CLI plus README output is enough for a portfolio repo |
| 2026-08-15 | **Day 1** — Python 3.12.13 via `uv`, not 3.11 | Neither 3.11 nor 3.12 was installed; only 3.13/3.14. `uv` provisioned 3.12 in seconds without touching the system install |
| 2026-08-15 | `risk_weights` is a joined reference table, not an exposure column | Regulatory weights change. Storing them once makes a Basel revision a one-row update instead of a table-wide rewrite — and it produces a genuine JOIN for the SQL layer |
| 2026-08-15 | Exposures and durations derived from the generated books | Restating them as constants would let the balance sheet drift out of sync with the loan and trading books. Derivation makes consistency structural rather than maintained by hand |
| 2026-08-15 | Default rate cut 6% → 3.5% | 6% is a through-the-cycle *cumulative* rate; treating it as annual implied the bank lost 2.7% of its book every year. A real error, caught by the baseline summary |
| 2026-08-15 | Expected-loss limit re-based from Tier 1 to the loan book | **Conceptual fix, not a calibration tweak.** EL is a P&L quantity covered by provisions and pricing; capital exists to absorb *unexpected* loss. Comparing EL to Tier 1 confused the two |
| 2026-08-15 | VaR limit tightened 10% → 4% of Tier 1 | At 10% the baseline (2.0%) could not be breached by any plausible shock. A limit nothing can breach is decoration, not a risk limit |
| 2026-08-15 | Trading book sized down 300m → 120m | 300m against 90m of Tier 1 is a hedge fund, not a small commercial bank; VaR would have dwarfed capital |
| 2026-08-15 | Deposit duration modelled as behavioural (1.8y), not contractual (~0y) | Depositors do not actually withdraw on demand. Contractual duration would overstate rate sensitivity enormously — and the `duration_basis` column records which is which |
| 2026-08-15 | **Day 2** — SQL layer built now, not as a later phase | The original plan wrote pandas loaders first and replaced them with SQL in Phase 3. Since the Day 1 schema was designed for real queries, that would have meant writing throwaway code. Phase 3 is absorbed into Phase 2 |
| 2026-08-15 | 5-fold cross-validation instead of a single hold-out split | Gives out-of-sample PDs for all 5,000 loans rather than a held-out quarter — more data behind the metrics and materially less noise in the AUC |
| 2026-08-15 | **`class_weight='balanced'` deliberately rejected** | The reflex for 3.5% positives is to reweight. It would inflate predicted PDs far above the true default rate and destroy calibration — and PD feeds a dollar figure. Better a calibrated model on imbalanced data than a balanced model that lies about the level |
| 2026-08-15 | `core/` package for config and DB access | Both the data layer and the risk engine need them; putting config inside `risk_engine` would have meant `data` importing from `risk_engine`, which is backwards |
| 2026-08-15 | Results cast to native `float`, never `np.float64` | numpy scalars pass silently through arithmetic and then fail at `json.dumps` — which would surface inside the report agent, far from the cause. A serialisation test now guards the boundary |
| 2026-08-15 | Three bonus metrics added unprompted | VaR backtesting, diversification benefit, and max-survivable-runoff were each a handful of lines on top of data already loaded, and each turns a bare number into something with a story attached |
| 2026-08-15 | **8-seed sweep run before writing any more code** | Plan is to regenerate the data with a new seed at the end. Discovering on Day 9 that thresholds were tuned to seed 42 would be the worst possible timing, so the sweep was run immediately instead |
| 2026-08-15 | EL limit widened 2.0% → 2.5% of the loan book, **on evidence** | The sweep put baseline EL between 1.45% and 1.83%. At a 2.0% limit, seed 7 had only 8% headroom — a different dataset would have shown a spurious baseline breach. At 2.5% the limit still bites (a ~40% default rise breaches it) but is not an artefact of the development seed |
| 2026-08-15 | Documented that a seed swap re-tests only 2 of 5 risk types | CAR, LCR and ΔEVE were **bit-identical across all 8 seeds** — they derive from config constants, not random draws. Genuinely re-testing those three needs config variation, which is a different exercise. Asserted explicitly so the limitation is recorded rather than assumed away |
| 2026-08-15 | Fixed a latent SQLite connection leak in `write_database` | `with sqlite3.connect(...)` manages the transaction but does **not** close the connection. Invisible while the script exited immediately after; it surfaced the moment tests tried to delete a temp database. Found by the robustness tests on their first run |

---

## Open Items

- [ ] `ollama pull qwen2.5:7b-instruct`
- [ ] First git commit — repo initialised, 8 files staged and verified, awaiting go-ahead
- [ ] Gemini API key — not needed until the LLM layer (~Day 6)
- [ ] Decide whether reverse stress testing makes the cut (checkpoint: Day 8)

---

## Baseline Snapshot (seed 42)

Reproduced exactly by `python data/generate_data.py`. Every metric passes with
deliberate headroom, so stress scenarios have somewhere to go.

Computed by the risk engine off SQL queries (Day 2 figures supersede Day 1's
crude estimates).

| Metric | Baseline | Threshold | Status |
|---|---|---|---|
| CAR | 14.45% | 8.00% (10.50% w/ buffer) | PASS |
| Tier 1 ratio | 11.31% | 6.00% | PASS |
| LCR | 121.27% | 100% | PASS |
| VaR (99%, 10d) | $1.79m — 2.0% of T1 | 4% of T1 | PASS |
| Duration gap | 0.802 yrs | — | — |
| ΔEVE @ +100bps | −$12.11m — 13.5% of T1 | 15% of T1 | PASS |
| Expected loss | $15.92m — 1.59% of book | 2% of book | PASS |

Balance sheet: assets $1,510m, liabilities $1,385m, book equity $125m,
regulatory capital $115m, RWA $796m. Realised default rate 3.46%.

**Model diagnostics:** AUC 0.7534 · Gini 0.5069 · KS 0.3915 · Brier 0.0323 ·
calibration ratio 0.9990 (5-fold out-of-sample, 173 defaults in 5,000 loans).

**Risk detail:** diversification benefit 35.7% · VaR backtest 6 exceptions in
499 days (1.20% vs 1.00% expected) · loss absorption $51.3m before an 8% CAR
breach · LCR survives a 15.28% deposit run · ΔEVE breaches its limit at +300bps.
