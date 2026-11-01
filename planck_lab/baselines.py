"""
"Classic / unoptimized" baselines representing what an unsophisticated
fintech stack might do today, run locally and timed for real (no fabricated
numbers). These are compared against Planck's own classical and
quantum-inspired routes (returned by the live API in the notebooks).

- Risk Scenario: the SAME historical-simulation algorithm Planck's engine
  uses, but executed as plain interpreted Python nested loops (no numpy
  vectorization) — a fair stand-in for a legacy Excel/VBA-era risk engine
  running the identical math on a slower, un-compiled stack.
- Collateral & Liquidity: a naive sequential greedy allocator (process
  obligations in listed order, dump into the single cheapest eligible
  account with remaining capacity, no global reallocation) — a realistic
  stand-in for a manual/spreadsheet treasury allocation process, compared
  against Planck's provably-optimal min-cost-flow solver.
- Execution/RFQ: Planck's own API already reports the naive
  "100% to best headline price" benchmark (`benchmarkNetCost`) alongside
  its optimized net-price allocation — no separate baseline needed, so we
  just reuse that honestly-computed field in the notebook.
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple


def naive_historical_var_cvar(snapshot: dict, scenario: dict) -> Tuple[dict, float]:
    """Pure-Python (no numpy) historical VaR/CVaR — same math as Planck's
    TS engine, run as an unvectorized interpreted loop. Returns (result, elapsed_ms).
    """
    t0 = time.perf_counter()

    positions = snapshot["positions"]
    returns = snapshot["returns"]
    symbols = [p["symbol"] for p in positions]
    values = [p["quantity"] * p["price"] for p in positions]
    v0 = sum(values)
    weights = [v / v0 for v in values]

    shocks = scenario.get("shocks") or {}
    horizon_days = scenario["horizonDays"]
    confidence = scenario["confidenceLevel"]
    horizon_scale = horizon_days ** 0.5

    n_obs = len(returns[symbols[0]])
    losses: List[float] = []
    for t in range(n_obs):
        portfolio_return = 0.0
        for i, sym in enumerate(symbols):
            r = returns[sym][t] + shocks.get(sym, 0.0)
            portfolio_return += weights[i] * r
        losses.append(-v0 * portfolio_return * horizon_scale)

    losses_sorted = sorted(losses)

    def quantile(data_sorted: List[float], q: float) -> float:
        if not data_sorted:
            return 0.0
        pos = q * (len(data_sorted) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(data_sorted) - 1)
        frac = pos - lo
        return data_sorted[lo] * (1 - frac) + data_sorted[hi] * frac

    var_estimate = quantile(losses_sorted, confidence)
    tail = [l for l in losses_sorted if l >= var_estimate]
    cvar_estimate = sum(tail) / len(tail) if tail else var_estimate

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "portfolioValue": v0,
        "var": var_estimate,
        "cvar": cvar_estimate,
        "lossSamples": len(losses),
        "confidenceLevel": confidence,
        "horizonDays": horizon_days,
    }, elapsed_ms


def naive_sequential_collateral_allocation(snapshot: dict, scenario: dict) -> Tuple[dict, float]:
    """Greedy, order-dependent allocation with NO global reallocation — a realistic
    manual/spreadsheet treasury process. Returns (result, elapsed_ms)."""
    t0 = time.perf_counter()

    stress = scenario.get("stressMultiplier", 1.0)
    accounts = {a["id"]: dict(a) for a in snapshot["accounts"]}
    remaining_capacity = {
        aid: max(0.0, a["balance"] * (1 - a["bufferReserve"]) * (1 - a["haircut"]))
        for aid, a in accounts.items()
    }
    for aid in remaining_capacity:
        remaining_capacity[aid] = min(remaining_capacity[aid], accounts[aid]["transferLimit"])

    allocations = []
    total_cost = 0.0
    total_funded = 0.0
    total_demand = 0.0
    per_obligation_funded: Dict[str, float] = {}

    for obl in snapshot["obligations"]:
        demand = obl["amountDue"] * stress
        total_demand += demand
        funded = 0.0
        # naive: sort eligible accounts by cost, but commit greedily per-obligation,
        # never revisiting a decision once made for an earlier obligation
        eligible = sorted(
            (accounts[aid] for aid in obl["eligibleAccountIds"] if aid in accounts),
            key=lambda a: a["costBps"],
        )
        for acc in eligible:
            if funded >= demand - 1e-9:
                break
            avail = remaining_capacity[acc["id"]]
            if avail <= 1e-9:
                continue
            take = min(avail, demand - funded)
            allocations.append({"accountId": acc["id"], "obligationId": obl["id"], "amount": take})
            remaining_capacity[acc["id"]] -= take
            total_cost += take * acc["costBps"] / 10000.0
            funded += take
        per_obligation_funded[obl["id"]] = funded
        total_funded += funded

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "allocations": allocations,
        "totalCost": total_cost,
        "totalCostBps": (total_cost * 10000.0 / total_funded) if total_funded > 0 else 0.0,
        "totalFunded": total_funded,
        "totalDemand": total_demand,
        "shortfall": max(0.0, total_demand - total_funded),
    }, elapsed_ms
