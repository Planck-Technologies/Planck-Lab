# METHODOLOGY — Planck-Lab finance benchmarks

Everything you need to reproduce, audit, or challenge any number produced by
`notebooks/financial_use_cases.ipynb` (and, where noted, `scaling_advantage.ipynb`).

## 1. Data provenance (all sandbox inputs are synthetic and seeded)

No client or market data is used anywhere. Every input comes from the seeded
generators in `planck_lab/feeds.py` (`SandboxFeed`). Same seed → same feed →
same hash; every scenario's exact input is stored under `results/feeds/<scenario>/`
with a `provenance.json` (input hash ↔ output hash audit).

| Scenario | Seed rule | Feed kind |
|---|---|---|
| Risk S/M/L | `100 + n_positions` | market OHLCV |
| Collateral S/M/L | `200 + n_accounts` | treasury report |
| RFQ S/M/L | `300 + n_venues` | RFQ quotes |
| Server-side runs | `seed=42` passed explicitly | — |

### Market feed (Risk Scenario)
- Universe: synthetic tickers/ISINs (`build_universe`), mixed asset classes.
- Returns: 3-state regime-switching Markov chain (calm/stress/crisis) with the
  transition matrix `_REGIME_TRANSITION`; per-regime vol multipliers
  0.8×/1.6×/2.8× and drift multipliers 1.0×/0.1×/−8.0×.
- Volatility clustering: GARCH-lite variance recursion
  `σ²_t = ω + α·z²_{t-1} + β·σ²_{t-1}` with α = 0.12, β = 0.85, ω = 1−α−β
  (stationary multiplier 1).
- Cross-asset correlation: per-regime block correlation matrices
  (`_REGIME_PAIR_CORR`) — correlations break down in the crisis regime.

### Treasury feed (Collateral & Liquidity)
- Account types: cash / HQLA L1–L2 / repo / MMF / corp bond.
- ECB-style haircut ranges (bps): cash 0, L1 0–200, L2 500–1500, repo 100–800,
  MMF 50–300, corp bond 1500–2500; funding costs 5–90 bps by type; minimum
  buffers 2–20%. Exact ranges: `_COLLATERAL_SPECS` in `feeds.py`.

### RFQ feed (Execution/RFQ)
- FIX-style quotes from fictional venues (tier-1/tier-2 MMs, ECNs) with
  log-normal latencies and TTLs.
- Depth tiers per venue with square-root market impact:
  effective cost = spread/2 + fee + k·(size/depth)^0.5.

## 2. Solvers being compared

- **Naive baseline** — plain-Python legacy-stack stand-ins
  (`planck_lab/baselines.py`): un-vectorized historical VaR, sequential
  first-eligible-account collateral allocation, best-headline-price routing.
- **Planck classical** — the platform's real deterministic solvers, called live
  over HTTP via `planck_sdk`: historical-simulation VaR (with bootstrap 95% CI
  and tail component decomposition), exact min-cost-flow allocation,
  exact net-price water-filling.
- **Quantum-inspired (research appendix only)** — classical simulated
  annealing over an Ising/QUBO encoding. No QPU, no quantum hardware, no
  quantum advantage claimed or implied. It is reported in a separate appendix
  precisely because it is a research track, not a product claim.

## 3. Assumption-based figures (the only non-measured numbers)

Section 4 of `financial_use_cases.ipynb` ("Economic view") is the **only**
place where numbers come from assumptions rather than measurements:

| Parameter | Value | Justification |
|---|---|---|
| `cost_per_execution_eur` | swept €0–€50 (101 points) | hypothetical per-call price of using Planck vs an already-paid in-house tool; the sweep shows the breakeven instead of picking a point |
| `cloud_compute_cost_per_second_eur` | €0.50/s | converts Risk-twin time saved to euros; order-of-magnitude of a billed cloud GPU/CPU second, sensitivity visible on the chart |

Everything else is either a real HTTP call to the platform (*measured*) or a
seeded local computation over the synthetic feeds (*synthetic, labeled*).

## 4. Synthetic QPU emulation — policy

The QPU sections in `financial_use_cases.ipynb` and `scaling_advantage.ipynb`
use `planck_lab/qpu_emulation.py`: a deterministic, hardware-shaped measurement
emulator, never an actual IBM/QPU execution. The classical result defines a
64-bit decision fingerprint (SHA-256); the emulator samples 4096 or 2048 shots
with seed 42 or the documented scenario seed, depolarizing probability 0.01 and
readout-error probability 0.02. Reported KPIs are target-state count/frequency,
shots, seed, noise parameters and measured emulator wall time. The target
state is not optimized by the emulator, and no speedup or financial advantage
is inferred. Every figure and CSV carries `executionMethod: qpu-emulation`,
`qpuExecuted: false`, `isSynthetic: true`, `hardwareProvider: null` and a visible
**QPU EMULATION — synthetic, no physical QPU or provider** label.

All synthetic monetary inputs, KPI outputs and economic reports are denominated
in EUR. Values are generated directly in EUR; no fictitious USD/EUR FX conversion
is applied.

## 5. Determinism & environment

- Feeds: bit-for-bit reproducible from the seeds above (`numpy.random.Generator`).
- Server runs: deterministic given the same snapshot hash + seed (`seed=42`).
- **Runtimes are not deterministic** (measured wall-clock on shared
  infrastructure) — quality/cost numbers are.
- Notebooks call the production deployment `https://www.plancktechnologies.xyz`
  unless `PLANCK_BASE_URL` is overridden; auth via `PLANCK_API_KEY` (env or
  local gitignored `.env` — never committed).

## 6. P1 Client Data PoC flow (separate from sandbox benchmarks)

Sections 1–5 describe **synthetic sandbox benchmarks**. P1 client-data PoCs
(`notebooks/client_data_poc.ipynb`, `planck_lab/client_studio.py` and the QSaaS
web `/qsaas/decision-studio` page) are a separate evaluation mode:

- Input data is uploaded by the user (CSV or `.xlsx`) and mapped to module
  schemas; missing values and unknown constraint IDs block readiness. Unmapped
  schema defaults (`bufferReserve`, `haircut`) are disclosed in `provenance.defaultsApplied`.
- Base runs use only classical solvers on CPU (`isSynthetic: false` for uploaded
  files, `uncalibrated`). No QPU execution is performed or claimed.
- Client baseline comparisons evaluate ONLY the fintech's supplied baseline
  (strategy rule, allocation list, observed figure or risk-model VaR) or explicitly
  return `available: false`. Generic naive baselines are not presented as the client.
- What-if results are hypothetical counterfactual simulations, always labeled
  and kept separate from measured base-run results. VaR comparisons are non-directional
  and never monetized as savings. Annualized impacts require `annualFrequency`.
