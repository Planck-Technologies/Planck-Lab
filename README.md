# Planck Lab

Experimental benchmarks for Planck Technologies — real, end-to-end tests of the
**Quark gate-cancellation compiler** and the three **Finance Digital Twin**
verticals (Risk Scenario, Collateral & Liquidity, Execution/RFQ), run live
through the **Python SDK (`planck_sdk`)** against a local Planck QSaaS
instance, using a brand-new account created through the real sign-up API.

No results in these notebooks are cherry-picked, pre-scripted, or faked —
every number, table and chart comes from a real HTTP call or a real local
timed computation. Where the "quantum" side doesn't help (or isn't even
implemented server-side yet), that is reported exactly as measured.

## Contents

- [`notebooks/quark_compiler_tests.ipynb`](notebooks/quark_compiler_tests.ipynb) —
  Quark optimizer on/off across algorithms, dataset sizes, and forced ansatz
  depth. Includes 2D charts, a 3D multi-dimensional view, and a full-execution
  (`run()`) comparison.
- [`notebooks/financial_use_cases.ipynb`](notebooks/financial_use_cases.ipynb) —
  Three realistic fintech use cases (portfolio VaR/CVaR, treasury collateral
  allocation, multi-venue RFQ execution) comparing a naive/legacy-style
  classical baseline, Planck's classical solver, and Planck's quantum-inspired
  route, plus a parametrizable cost-per-execution breakeven analysis. All
  inputs come from the sandbox feed layer (`planck_lab/feeds.py`) — see
  "Sandbox data feeds" below.
- [`notebooks/client_data_poc.ipynb`](notebooks/client_data_poc.ipynb) —
  **P1 Client Decision Studio PoC** via `planck_sdk` + `planck_lab.client_studio`:
  real CSV ingestion (`RawTableUpload`), column mapping & readiness validation,
  client-supplied baseline comparison (never a fabricated baseline), hypothetical
  what-if runs (labeled simulations, no QPU), structured recommendations and
  client-branded commercial PDF reports. Uses sandbox feeds exported to CSV only
  as reproducible format-test inputs (explicitly labeled in the notebook).
- [`notebooks/assistant_tests.ipynb`](notebooks/assistant_tests.ipynb) —
  Reproduces the Planck Assistant chat fix's 5 required checks (visible
  response, grounded parameter retrieval, memory across a simulated reopen,
  isolation between two synthetic accounts, and behaviour when Ollama doesn't
  respond) against a locally running instance, using two brand-new throwaway
  accounts and one synthetic circuit execution.
- [`planck_lab/`](planck_lab/) — shared Python helpers: the sandbox feed layer
  (`feeds.py`), realistic synthetic dataset generators (`datasets.py`), naive
  baseline implementations, and SDK client config.
- [`results/`](results/) — raw CSVs and PNG charts saved by the notebooks, plus
  `results/feeds/<scenario>/` with the exact feed each run consumed and its
  `provenance.json` (input hash ↔ output hash audit).

## Sandbox data feeds

**SANDBOX DATA — synthetic, no client data.** Every finance benchmark ingests
through `planck_lab/feeds.py`, which imitates the *format* of real fintech
feeds so a PoC is demonstrable with zero client data:

- **Contract (adapter pattern)** — `FeedSource` protocol:
  `market_returns(universe, window_days)` / `treasury_positions()` /
  `rfq_quotes(instrument, side, size)`. `SandboxFeed` is the only
  implementation; a future `ClientFeed` will be another adapter over the same
  contract — twins and notebooks don't change when a real feed arrives.
- **Market feed** — long-format OHLCV with fictitious tickers and synthetic
  (check-digit-valid) ISINs; regime-switching returns (calm/stress/crisis
  Markov chain), Student-t fat tails, GARCH-lite vol clustering, and
  correlation breakdown in stress (equity↔equity rises, gov-bond↔equity turns
  negative).
- **Treasury feed** — triparty/collateral-agent style report: accounts
  (`cash | HQLA_L1 | HQLA_L2 | repo | mmf | corp_bond`) with ECB-style
  haircuts (L1 0-2%, L2 5-15%, corp 15-25%), funding costs, minimum buffers;
  obligations (`settlement | margin_call | intraday`) with T+1/T+2 cut-offs
  and intraday deadlines.
- **RFQ feed** — FIX Quote-style messages from fictional venues with realistic
  profiles (market makers: wide spread/low fee; ECNs: raw spread/high fee),
  log-normal latencies, quote TTLs, and per-venue depth tiers with
  square-root market impact (`cost = spread/2 + fee + k·(size/depth)^0.5`) —
  so the naive "best headline price" router is measurably sub-optimal
  (KPI target: ≥ 1 bp routing headroom at full venue set).
- **Determinism** — same seed ⇒ same feed ⇒ same hash. Scenario seeds are
  documented in the notebook (`100/200/300 + n` per scale).

### Go-live checklist (before accepting any REAL feed)

1. Validate the incoming feed against the schema:
   `planck_lab.feeds.validate_feed(kind, payload)` — it rejects missing
   fields, out-of-range haircuts, quotes without TTL, crossed markets, etc.,
   with field-level errors.
2. Run the full pipeline in sandbox with **anonymized** data first; confirm
   results are sane and no PII appears in any output.
3. Sign the data disclaimer (no client data leaves the client environment;
   outputs remain labeled until the feed is approved).
4. Only then implement `ClientFeed` as a new `FeedSource` adapter — no changes
   to twins, notebooks, or baselines.

### Sandbox security stance

- No real data anywhere: tickers/ISINs/venues are fictitious, no PII, and
  there is **no importer for external files** in this phase (`ClientFeed` is
  a documented interface only).
- `.env` holds only `PLANCK_API_KEY` (gitignored). Sandbox feeds are committed
  as **generators** (code), not as data; run outputs land in `results/`.

## QPU emulation and EUR reporting

The finance notebooks include a separate **QPU EMULATION** section powered by
`planck_lab/qpu_emulation.py` and `qpu_reports.py`. It samples a classical
result's decision fingerprint with documented synthetic depolarizing and readout
noise. Every result carries `qpuExecuted: false`, `isSynthetic: true`,
`hardwareProvider: null` and the visible QPU EMULATION label. It is not an IBM or
other provider execution, not a quantum-inspired annealer, and not evidence of
quantum advantage. CSV and PNG outputs are `qpu_emulation_finance.*` and
`scaling_qpu_emulation.*`. All synthetic monetary inputs, benchmark KPIs and
commercial reports are denominated directly in EUR (no FX conversion).

## Reproducing

1. Run the main Planck QSaaS repo locally (`pnpm dev`) with Quark's
   dependency installed (`pip install networkx`).
2. Sign up a test account against `http://localhost:3000/api/auth/signup`
   and grab the auto-generated API key (see the main repo's `AGENTS.md`).
3. Copy `.env.example` to `.env` and fill in `PLANCK_API_KEY`.
4. `pip install -r requirements.txt`
5. Open the notebooks and run all cells (or `jupyter nbconvert --execute`).

## Honesty notes

- Datasets are synthetic — no real client/market data was available in this
  environment — but every parameter (volatilities, correlations, spreads,
  fees, balances, latencies) is calibrated to realistic, publicly-known
  ranges for each asset class, and the same generator/seed is used for every
  solver being compared.
- The Risk Scenario Twin has **no quantum-inspired backend implemented**
  server-side (by the main platform's own design) — this is reported as
  `capability_unavailable`, not hidden or worked around.
- The API key committed nowhere: it lives only in a local, gitignored `.env`.
- `notebooks/assistant_tests.ipynb` uses two brand-new, synthetic throwaway
  accounts created for that run only (`lab-assistant-*@planck-lab.test`),
  with their chat memory cleared at the end of the notebook. No real user
  data, credentials, or chat history appears anywhere in it.

## Client data ingestion & PoC helper (`planck_lab.client_studio`)

`planck_lab/client_studio.py` wraps `planck_sdk.PlanckUser` P1 methods for local
CSV / `.xlsx` client exports (`csv_file_upload`, `xlsx_file_upload`, baseline
builders and `run_client_poc_flow`). If ingestion returns `readyToRun: false`,
the flow stops before running solvers or producing a report — never imputing
missing values or substituting synthetic fallback data. Interactive column
mapping, What-if Studio and branding export are also available in the QSaaS
web app at `/qsaas/decision-studio` (Client Studio).


## P2 Shadow Mode helper (`planck_lab.shadow_mode`)

`run_shadow_evaluation` orchestrates the versioned production Decision API through
`planck_sdk.PlanckUser.production`: create a Shadow Stream, submit real client
operational inputs with external IDs and actual decisions, wait for durable jobs,
verify evidence labels, and collect the period evaluation. It never creates input
records, executes client operations, or treats estimated impact as realized savings.
The unit tests use controlled mocks and are not client operational performance
results. See `internal_qsaas-planck/docs/P2_PRODUCTION_API.md` for API details and
`P2_DEPLOYMENT.md` for deployment requirements and production blockers.
