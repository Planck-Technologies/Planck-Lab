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
  route, plus a parametrizable cost-per-execution breakeven analysis.
- [`notebooks/assistant_tests.ipynb`](notebooks/assistant_tests.ipynb) —
  Reproduces the Planck Assistant chat fix's 5 required checks (visible
  response, grounded parameter retrieval, memory across a simulated reopen,
  isolation between two synthetic accounts, and behaviour when Ollama doesn't
  respond) against a locally running instance, using two brand-new throwaway
  accounts and one synthetic circuit execution.
- [`planck_lab/`](planck_lab/) — shared Python helpers: realistic synthetic
  dataset generators, naive baseline implementations, and SDK client config.
- [`results/`](results/) — raw CSVs and PNG charts saved by the notebooks.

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
