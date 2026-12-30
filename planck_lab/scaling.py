"""
Scaling & stress benchmarks for the three Planck finance twins.

    SANDBOX DATA — synthetic, no client data.
    The "quantum-inspired" solver here is CLASSICAL simulated annealing
    (a Metropolis sampler over an Ising/QUBO Hamiltonian) running on this
    machine — NOT a quantum computer, NOT a QPU, and NOT evidence of
    quantum advantage. Every quantum-inspired number is labeled as such.

Three solver tiers per twin (all local, deterministic, honestly timed):
1. ``naive``             — legacy-stack stand-ins (pure-Python loops /
                           order-dependent greedy / headline-price routing).
2. ``optimized``         — the same math as Planck's classical engines,
                           mirrored locally (numpy-vectorized historical VaR,
                           successive-shortest-path min-cost flow, exact
                           net-price water-filling).
3. ``quantum-inspired``  — simulated annealing over a discrete encoding of an
                           Ising Hamiltonian (see ISING_ENCODINGS). For the
                           Risk twin there is NO quantum-inspired route (the
                           server reports it unavailable) — the third tier is
                           the server's seeded Monte Carlo instead, and the
                           missing QI route is reported, not faked.

Hamiltonian encodings (what a real QAOA would target — here only the
classical Gibbs sampler exp(-H/T) is run):
- Collateral: binary chunk assignment x_{c,a} ∈ {0,1};
  H = Σ cost_a·size_c·x_{c,a} + P·Σ_a max(0, Σ_c size_c·x_{c,a} − cap_a)
  + Λ·Σ_c (1 − Σ_a x_{c,a})
- RFQ: lot assignment y_{l,v}; H = Σ netPrice_v·lot·y_{l,v} + P·overflow_v
Both are diagonal Ising/QUBO forms with quadratic penalty terms.
"""
from __future__ import annotations

import heapq
import math
import time
import tracemalloc
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .baselines import (
    naive_historical_var_cvar,
    naive_sequential_collateral_allocation,
)
from .feeds import local_rfq_classical, rfq_snapshot_from_quotes

QI_LABEL = "quantum-inspired (classical simulated annealing)"
QI_DISCLAIMER = (
    "Quantum-inspired results are produced by CLASSICAL simulated annealing "
    "over an Ising/QUBO Hamiltonian on this machine — no QPU, no quantum "
    "hardware, no quantum advantage claimed."
)

ISING_ENCODINGS = {
    "collateral-liquidity": (
        "H(x) = Σ_{c,a} cost_a·size_c·x_{c,a}"
        " + P·Σ_a max(0, Σ_c size_c·x_{c,a} − cap_a)"
        " + Λ·Σ_c (1 − Σ_a x_{c,a}),  x ∈ {0,1}"
    ),
    "execution-rfq": (
        "H(y) = Σ_{l,v} netPrice_v·lot·y_{l,v}"
        " + P·Σ_v max(0, Σ_l lot·y_{l,v} − depth_v),  y ∈ {0,1}"
    ),
}


# ─── timing / memory harness ─────────────────────────────────────────────────

def measure(fn: Callable, *args, **kwargs) -> Tuple[object, float, int]:
    """Run fn, return (result, wall_ms, peak_tracemalloc_bytes)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed_ms, peak


def _mulberry32(seed: int) -> Callable[[], float]:
    a = seed & 0xFFFFFFFF

    def rng() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return rng


# ═══ RISK SCENARIO ═══════════════════════════════════════════════════════════

def optimized_historical_var_cvar(snapshot: dict, scenario: dict) -> dict:
    """numpy-vectorized historical VaR/CVaR — identical math to the naive
    pure-Python baseline (and to Planck's TS engine), executed as compiled
    vector ops. This is the 'optimized classical stack' tier."""
    positions = snapshot["positions"]
    symbols = [p["symbol"] for p in positions]
    values = np.array([p["quantity"] * p["price"] for p in positions], dtype=float)
    v0 = float(values.sum())
    weights = values / v0
    matrix = np.array([snapshot["returns"][s] for s in symbols], dtype=float)
    shocks = scenario.get("shocks") or {}
    shock_vec = np.array([shocks.get(s, 0.0) for s in symbols])
    horizon_scale = math.sqrt(scenario["horizonDays"])
    portfolio_returns = (matrix + shock_vec[:, None]).T @ weights
    losses = -v0 * portfolio_returns * horizon_scale
    losses.sort()
    q = scenario["confidenceLevel"]
    pos = q * (len(losses) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(losses) - 1)
    frac = pos - lo
    var = float(losses[lo] * (1 - frac) + losses[hi] * frac)
    tail = losses[losses >= var]
    cvar = float(tail.mean()) if len(tail) else var
    return {
        "portfolioValue": v0,
        "var": var,
        "cvar": cvar,
        "lossSamples": len(losses),
        "confidenceLevel": q,
        "horizonDays": scenario["horizonDays"],
    }


def _gaussian_sampler(seed: int) -> Callable[[], float]:
    """Box-Muller gaussian over mulberry32 — mirrors lib/finance/random.ts."""
    rng = _mulberry32(seed)
    spare: List[float] = []

    def gauss() -> float:
        if spare:
            return spare.pop()
        u1 = max(rng(), 1e-12)
        u2 = rng()
        r = math.sqrt(-2.0 * math.log(u1))
        spare.append(r * math.sin(2 * math.pi * u2))
        return r * math.cos(2 * math.pi * u2)

    return gauss


def monte_carlo_var_cvar(snapshot: dict, scenario: dict, seed: int) -> dict:
    """Seeded Monte Carlo with antithetic pairs + Cholesky correlation —
    mirrors the server's monte-carlo path (lib/finance/modules/risk-scenario.ts).
    This is the Risk twin's third tier: the QI route is genuinely unavailable
    server-side, so the advanced CLASSICAL solver is benchmarked instead."""
    positions = snapshot["positions"]
    symbols = [p["symbol"] for p in positions]
    values = np.array([p["quantity"] * p["price"] for p in positions], dtype=float)
    v0 = float(values.sum())
    weights = values / v0
    matrix = np.array([snapshot["returns"][s] for s in symbols], dtype=float)
    shocks = scenario.get("shocks") or {}
    shock_vec = np.array([shocks.get(s, 0.0) for s in symbols])
    matrix = matrix + shock_vec[:, None]

    means = matrix.mean(axis=1)
    stds = matrix.std(axis=1, ddof=1)
    corr = np.corrcoef(matrix)
    cov = corr * np.outer(stds, stds)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(symbols)))

    horizon_days = scenario["horizonDays"]
    horizon_scale = math.sqrt(horizon_days)
    n_scen = scenario.get("numScenarios", 2000)
    gauss = _gaussian_sampler(seed)

    losses: List[float] = []
    half = math.ceil(n_scen / 2)
    for _ in range(half):
        z = np.array([gauss() for _ in symbols])
        for sign in (1.0, -1.0):
            correlated = L @ (sign * z)
            sim_returns = means * horizon_days + correlated * horizon_scale
            losses.append(float(-v0 * (weights @ sim_returns)))
            if len(losses) >= n_scen:
                break
        if len(losses) >= n_scen:
            break

    losses = np.array(sorted(losses))
    q = scenario["confidenceLevel"]
    pos = q * (len(losses) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(losses) - 1)
    frac = pos - lo
    var = float(losses[lo] * (1 - frac) + losses[hi] * frac)
    tail = losses[losses >= var]
    cvar = float(tail.mean()) if len(tail) else var
    return {
        "portfolioValue": v0,
        "var": var,
        "cvar": cvar,
        "lossSamples": len(losses),
        "confidenceLevel": q,
        "horizonDays": horizon_days,
        "solver": "monte-carlo-antithetic-cholesky (classical — QI route unavailable)",
    }


# ═══ COLLATERAL & LIQUIDITY ══════════════════════════════════════════════════

def _usable_capacity(a: dict) -> float:
    return max(0.0, a["balance"] * (1 - a["bufferReserve"]) * (1 - a["haircut"]))


class _MinCostFlow:
    """Successive-shortest-path min-cost flow with Johnson potentials +
    Dijkstra — same algorithm as the server's Bellman-Ford SSP mirror,
    asymptotically faster, identical optimum."""

    def __init__(self, n: int):
        self.graph: List[List[list]] = [[] for _ in range(n)]

    def add_edge(self, frm: int, to: int, cap: float, cost: float) -> None:
        self.graph[frm].append([to, cap, cost, 0.0, len(self.graph[to])])
        self.graph[to].append([frm, 0.0, -cost, 0.0, len(self.graph[frm]) - 1])

    def solve(self, source: int, sink: int) -> Tuple[float, float]:
        n = len(self.graph)
        potential = [0.0] * n
        total_flow = 0.0
        total_cost = 0.0
        while True:
            dist = [math.inf] * n
            dist[source] = 0.0
            prev = [None] * n
            pq = [(0.0, source)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u] + 1e-12:
                    continue
                for ei, e in enumerate(self.graph[u]):
                    if e[1] - e[3] <= 1e-9:
                        continue
                    nd = d + e[2] + potential[u] - potential[e[0]]
                    if nd < dist[e[0]] - 1e-9:
                        dist[e[0]] = nd
                        prev[e[0]] = (u, ei)
                        heapq.heappush(pq, (nd, e[0]))
            if dist[sink] is math.inf or prev[sink] is None:
                break
            for v in range(n):
                if dist[v] < math.inf:
                    potential[v] += dist[v]
            bottleneck = math.inf
            v = sink
            while v != source:
                u, ei = prev[v]
                e = self.graph[u][ei]
                bottleneck = min(bottleneck, e[1] - e[3])
                v = u
            v = sink
            while v != source:
                u, ei = prev[v]
                e = self.graph[u][ei]
                e[3] += bottleneck
                self.graph[v][e[4]][3] -= bottleneck
                total_cost += bottleneck * e[2]
                v = u
            total_flow += bottleneck
        return total_flow, total_cost


def exact_mincost_collateral(snapshot: dict, scenario: dict) -> dict:
    """Exact min-cost-flow allocation — mirrors solveExact() in the server's
    collateral module (same graph, same optimum)."""
    stress = scenario.get("stressMultiplier", 1.0)
    accounts = snapshot["accounts"]
    obligations = snapshot["obligations"]
    nA, nO = len(accounts), len(obligations)
    source, sink = 0, 1 + nA + nO
    mcf = _MinCostFlow(sink + 1)
    capacities = [min(_usable_capacity(a), a["transferLimit"]) for a in accounts]
    demands = [o["amountDue"] * stress for o in obligations]

    for i in range(nA):
        mcf.add_edge(source, 1 + i, capacities[i], 0.0)
    for j in range(nO):
        mcf.add_edge(1 + nA + j, sink, demands[j], 0.0)
    for i, a in enumerate(accounts):
        for j, o in enumerate(obligations):
            if a["id"] in o["eligibleAccountIds"] and a["currency"] == o["currency"]:
                mcf.add_edge(1 + i, 1 + nA + j, capacities[i], a["costBps"])

    flow, cost = mcf.solve(source, sink)

    allocations = []
    per_obligation_funded = {o["id"]: 0.0 for o in obligations}
    for i, a in enumerate(accounts):
        for e in mcf.graph[1 + i]:
            if 1 + nA <= e[0] < sink and e[3] > 1e-9:
                o = obligations[e[0] - 1 - nA]
                allocations.append({"accountId": a["id"], "obligationId": o["id"], "amount": e[3]})
                per_obligation_funded[o["id"]] += e[3]

    total_demand = sum(demands)
    return {
        "allocations": allocations,
        "totalCost": cost / 10000.0,
        "totalCostBps": cost / flow if flow > 0 else 0.0,
        "totalFunded": flow,
        "totalDemand": total_demand,
        "shortfall": max(0.0, total_demand - flow),
        "perObligationFunded": per_obligation_funded,
    }


def annealing_collateral(snapshot: dict, scenario: dict, seed: int,
                         chunks_per_obligation: int = 10,
                         iterations: int = 3000) -> dict:
    """QUANTUM-INSPIRED (classical simulated annealing) — mirrors the server's
    solveAnnealing(): chunked Ising encoding, Metropolis moves, greedy repair.
    Uses incremental energy bookkeeping so large scales stay tractable; the
    acceptance rule and encoding are identical to the server's."""
    rng = _mulberry32(seed)
    stress = scenario.get("stressMultiplier", 1.0)
    accounts = snapshot["accounts"]
    obligations = snapshot["obligations"]
    capacities = {a["id"]: min(_usable_capacity(a), a["transferLimit"]) for a in accounts}
    cost_of = {a["id"]: a["costBps"] for a in accounts}

    chunks = []
    for o in obligations:
        total = o["amountDue"] * stress
        eligible = [
            a["id"] for a in accounts
            if a["id"] in o["eligibleAccountIds"] and a["currency"] == o["currency"]
        ]
        for _ in range(chunks_per_obligation):
            chunks.append({"obligationId": o["id"], "size": total / chunks_per_obligation, "eligible": eligible})

    assignment = [c["eligible"][0] if c["eligible"] else None for c in chunks]
    penalty = 50.0

    usage = {aid: 0.0 for aid in capacities}
    for i, acc in enumerate(assignment):
        if acc:
            usage[acc] += chunks[i]["size"]

    def chunk_cost(i: int, acc: Optional[str]) -> float:
        if acc is None:
            return 1e6
        return chunks[i]["size"] * cost_of[acc]

    def overflow_cost() -> float:
        return sum(max(0.0, u - capacities[aid]) * penalty for aid, u in usage.items())

    base_cost = sum(chunk_cost(i, a) for i, a in enumerate(assignment))
    current_energy = base_cost + overflow_cost()

    T0 = 100.0
    for it in range(iterations):
        T = T0 * (1 - it / iterations)
        i = int(rng() * len(chunks))
        options = chunks[i]["eligible"]
        if not options:
            continue
        old = assignment[i]
        new = options[int(rng() * len(options))]
        if new == old:
            continue
        # delta of chunk cost
        delta = chunk_cost(i, new) - chunk_cost(i, old)
        # delta of overflow cost for the two affected accounts
        before = (max(0.0, usage.get(old, 0.0) - capacities.get(old, 0.0)) if old else 0.0) + \
                 max(0.0, usage.get(new, 0.0) - capacities.get(new, 0.0))
        size = chunks[i]["size"]
        after = (max(0.0, usage.get(old, 0.0) - size - capacities.get(old, 0.0)) if old else 0.0) + \
                max(0.0, usage.get(new, 0.0) + size - capacities.get(new, 0.0))
        delta += (after - before) * penalty
        if delta <= 0 or rng() < math.exp(-delta / max(T, 1e-6)):
            assignment[i] = new
            if old:
                usage[old] -= size
            usage[new] = usage.get(new, 0.0) + size
            current_energy += delta

    # greedy repair: move overflow chunks to the cheapest account with headroom
    for i, acc in enumerate(assignment):
        if not acc:
            continue
        if usage.get(acc, 0.0) > capacities.get(acc, 0.0):
            size = chunks[i]["size"]
            alt = None
            for cand in sorted(chunks[i]["eligible"], key=lambda c: cost_of.get(c, math.inf)):
                if cand != acc and usage.get(cand, 0.0) + size <= capacities.get(cand, 0.0):
                    alt = cand
                    break
            if alt:
                usage[acc] -= size
                usage[alt] = usage.get(alt, 0.0) + size
                assignment[i] = alt

    allocations_map: Dict[Tuple[str, str], float] = {}
    per_obligation_funded = {o["id"]: 0.0 for o in obligations}
    for i, acc in enumerate(assignment):
        if not acc:
            continue
        key = (acc, chunks[i]["obligationId"])
        allocations_map[key] = allocations_map.get(key, 0.0) + chunks[i]["size"]
        per_obligation_funded[chunks[i]["obligationId"]] += chunks[i]["size"]

    allocations = [
        {"accountId": k[0], "obligationId": k[1], "amount": v}
        for k, v in allocations_map.items()
    ]
    total_funded = sum(a["amount"] for a in allocations)
    total_demand = sum(o["amountDue"] * stress for o in obligations)
    total_cost = sum(a["amount"] * cost_of.get(a["accountId"], 0.0) for a in allocations) / 10000.0
    hard_violations = [
        f"Account {aid} allocation {u:.2f} exceeds usable capacity {capacities[aid]:.2f} after repair"
        for aid, u in usage.items() if u > capacities.get(aid, 0.0) + 1e-6
    ]
    return {
        "allocations": allocations,
        "totalCost": total_cost,
        "totalCostBps": (total_cost * 10000.0 / total_funded) if total_funded > 0 else 0.0,
        "totalFunded": total_funded,
        "totalDemand": total_demand,
        "shortfall": max(0.0, total_demand - total_funded),
        "hardViolations": hard_violations,
        "perObligationFunded": per_obligation_funded,
        "solver": QI_LABEL,
    }


# ═══ EXECUTION / RFQ ═════════════════════════════════════════════════════════

MAX_ANNEALING_LOTS = 2000  # mirrors the server's cap (execution-rfq.ts)


def _net_unit(side: str, price: float, fee_bps: float) -> float:
    return price * (1 + fee_bps / 10000) if side == "buy" else price * (1 - fee_bps / 10000)


def annealing_rfq(snapshot: dict, decision_time: str, lot_size: float,
                  seed: int, iterations: int = 3000) -> dict:
    """QUANTUM-INSPIRED (classical simulated annealing) — mirrors the server's
    runExperimental() for execution-rfq: lot-discretized Ising encoding,
    Metropolis moves, capacity repair. Same lot cap as the server."""
    import datetime as dt

    t = dt.datetime.fromisoformat(decision_time.replace("Z", ""))
    alive = [
        q for q in snapshot["quotes"]
        if dt.datetime.fromisoformat(q["timestamp"].replace("Z", "")) <= t
        <= dt.datetime.fromisoformat(q["timestamp"].replace("Z", "")) + dt.timedelta(milliseconds=q["ttlMs"])
    ]
    if not alive:
        raise ValueError(f"No quotes alive at decisionTime={decision_time}")
    side = snapshot["side"]
    order = snapshot["orderSize"]
    rng = _mulberry32(seed)

    num_lots = min(max(1, round(order / lot_size)), MAX_ANNEALING_LOTS)
    lot = order / num_lots
    capacity = {q["venue"]: q["size"] for q in alive}
    unit_cost = {q["venue"]: _net_unit(side, q["price"], q["feeBps"]) for q in alive}
    venues = [q["venue"] for q in alive]
    sign = 1.0 if side == "buy" else -1.0
    max_unit_price = max(unit_cost.values())
    # Minimization objective: +cost (buy) / -proceeds (sell), plus a strictly
    # positive overflow penalty on BOTH sides scaled to quote prices so that
    # overflowing a venue's capacity is never profitable.
    overflow_penalty = max_unit_price * 100.0
    unassigned_penalty = lot * max_unit_price * 1e3

    assignment = [venues[0]] * num_lots

    def energy_of(assign: List[str]) -> float:
        u: Dict[str, float] = {}
        cost = 0.0
        for v in assign:
            if v is None:
                cost += unassigned_penalty
                continue
            cost += lot * unit_cost[v] * sign
            u[v] = u.get(v, 0.0) + lot
        for v, amt in u.items():
            cost += max(0.0, amt - capacity.get(v, 0.0)) * overflow_penalty
        return cost

    current_energy = energy_of(assignment)
    T0 = max(1e-6, lot * max_unit_price * 5e-4)
    for it in range(iterations):
        T = T0 * (1 - it / iterations)
        i = int(rng() * num_lots)
        cand = venues[int(rng() * len(venues))]
        old = assignment[i]
        if cand == old:
            continue
        nxt = assignment.copy()
        nxt[i] = cand
        nxt_energy = energy_of(nxt)
        delta = nxt_energy - current_energy
        if delta <= 0 or rng() < math.exp(-delta / max(T, 1e-6)):
            assignment = nxt
            current_energy = nxt_energy

    used: Dict[str, float] = {}
    for v in assignment:
        if v is not None:
            used[v] = used.get(v, 0.0) + lot

    # Repair: cap over-capacity venues and re-route overflow to venues with
    # remaining capacity (best net price first) instead of dropping lots.
    alloc_by_venue = {v: min(amt, capacity.get(v, 0.0)) for v, amt in used.items()}
    overflow = sum(max(0.0, amt - capacity.get(v, 0.0)) for v, amt in used.items())
    preference = sorted(
        alive,
        key=lambda q: _net_unit(side, q["price"], q["feeBps"]),
        reverse=(side == "sell"),
    )
    for q in preference:
        if overflow <= 1e-9:
            break
        v = q["venue"]
        cur = alloc_by_venue.get(v, 0.0)
        room = max(0.0, capacity.get(v, 0.0) - cur)
        if room <= 1e-9:
            continue
        move = min(overflow, room)
        alloc_by_venue[v] = cur + move
        overflow -= move

    net_cost = 0.0
    filled = 0.0
    allocations = []
    for q in preference:
        v = q["venue"]
        amt = alloc_by_venue.get(v, 0.0)
        if amt <= 1e-9:
            continue
        net_cost += amt * unit_cost[v]
        filled += amt
        allocations.append({"venue": v, "size": amt})

    return {
        "netCost": net_cost,
        "filled": filled,
        "fillRate": filled / order,
        "allocations": allocations,
        "solver": QI_LABEL,
    }


# ═══ SCALING HARNESS ═════════════════════════════════════════════════════════

RISK_SCALES = [
    {"label": "XS", "n_assets": 6,  "window_days": 250},
    {"label": "S",  "n_assets": 12, "window_days": 400},
    {"label": "M",  "n_assets": 24, "window_days": 750},
    {"label": "L",  "n_assets": 50, "window_days": 1250},
    # universe pools exhaust >60 tickers — XL scales the window instead
    {"label": "XL", "n_assets": 60, "window_days": 2833},
]

COLLATERAL_SCALES = [
    {"label": "XS", "n_accounts": 6,  "n_obligations": 5},
    {"label": "S",  "n_accounts": 12, "n_obligations": 10},
    {"label": "M",  "n_accounts": 24, "n_obligations": 20},
    {"label": "L",  "n_accounts": 48, "n_obligations": 40},
    {"label": "XL", "n_accounts": 96, "n_obligations": 80},
]

RFQ_SCALES = [
    {"label": "XS", "n_venues": 4,  "order_size": 5_000_000},
    {"label": "S",  "n_venues": 6,  "order_size": 12_000_000},
    {"label": "M",  "n_venues": 8,  "order_size": 25_000_000},
    {"label": "L",  "n_venues": 10, "order_size": 50_000_000},
    {"label": "XL", "n_venues": 12, "order_size": 90_000_000},
]


def run_risk_scaling(build_inputs: Callable[[int, int, int], Tuple[dict, dict]],
                     seed: int) -> List[dict]:
    """build_inputs(n_assets, window_days, seed) -> (snapshot, scenario)."""
    rows = []
    for sc in RISK_SCALES:
        snapshot, scenario = build_inputs(sc["n_assets"], sc["window_days"], seed)
        # warm up numpy code paths once per scale so first-call allocator/JIT
        # overhead doesn't get attributed to the solver at tiny scales
        optimized_historical_var_cvar(snapshot, scenario)
        (naive_res, naive_ms) = naive_historical_var_cvar(snapshot, scenario)
        opt_res, opt_ms, opt_mem = measure(optimized_historical_var_cvar, snapshot, scenario)
        mc_res, mc_ms, mc_mem = measure(monte_carlo_var_cvar, snapshot, scenario, seed)
        n_ops = sc["n_assets"] * sc["window_days"]
        rows.append({
            "twin": "risk-scenario", "scale": sc["label"], "problem_size": n_ops,
            "naive_ms": naive_ms, "optimized_ms": opt_ms, "qi_ms": mc_ms,
            "naive_mem_bytes": None, "optimized_mem_bytes": opt_mem, "qi_mem_bytes": mc_mem,
            "optimized_speedup": naive_ms / max(opt_ms, 1e-9),
            "naive_quality": naive_res["var"], "optimized_quality": opt_res["var"],
            "qi_quality": mc_res["var"],
            "qi_label": mc_res["solver"],
            "quality_note": "VaR (EUR loss) — all three compute the same quantity",
        })
    return rows


def run_collateral_scaling(build_snapshot: Callable[[int, int, int], dict],
                           scenario: dict, seed: int,
                           annealing_iterations: int = 3000) -> List[dict]:
    """build_snapshot(n_accounts, n_obligations, seed) -> collateral snapshot."""
    rows = []
    for sc in COLLATERAL_SCALES:
        snapshot = build_snapshot(sc["n_accounts"], sc["n_obligations"], seed)
        naive_res, naive_ms = naive_sequential_collateral_allocation(snapshot, scenario)
        opt_res, opt_ms, opt_mem = measure(exact_mincost_collateral, snapshot, scenario)
        # iteration budget scales with problem size (standard annealing practice:
        # ~30 sweeps per decision-variable chunk, floored at the server default)
        qi_iters = max(annealing_iterations, 30 * sc["n_obligations"] * 10)
        qi_res, qi_ms, qi_mem = measure(
            annealing_collateral, snapshot, scenario, seed, 10, qi_iters)
        n_edges = sc["n_accounts"] * sc["n_obligations"]
        gap = ((qi_res["totalCost"] - opt_res["totalCost"]) / opt_res["totalCost"] * 100
               if opt_res["totalCost"] > 0 else None)
        rows.append({
            "twin": "collateral-liquidity", "scale": sc["label"], "problem_size": n_edges,
            "naive_ms": naive_ms, "optimized_ms": opt_ms, "qi_ms": qi_ms,
            "naive_mem_bytes": None, "optimized_mem_bytes": opt_mem, "qi_mem_bytes": qi_mem,
            "optimized_speedup": naive_ms / max(opt_ms, 1e-9),
            "naive_quality": naive_res["totalCost"], "optimized_quality": opt_res["totalCost"],
            "qi_quality": qi_res["totalCost"],
            "qi_gap_pct": gap,
            "qi_iterations": qi_iters,
            "naive_shortfall": naive_res["shortfall"],
            "optimized_shortfall": opt_res["shortfall"],
            "qi_shortfall": qi_res["shortfall"],
            # annealing can leave capacity violations the repair pass couldn't
            # fix — surfaced, never hidden (the server reports the same warning)
            "qi_hard_violations": len(qi_res.get("hardViolations", [])),
            "qi_label": QI_LABEL,
            "quality_note": "totalCost (EUR funding cost) — lower is better; exact is provably optimal",
        })
    return rows


def run_rfq_scaling(build_quotes: Callable[[int, float, int], List[dict]],
                    seed: int, annealing_iterations: int = 3000,
                    lot_fraction: float = 0.02) -> List[dict]:
    """build_quotes(n_venues, order_size, seed) -> raw RFQ quote list."""
    rows = []
    for sc in RFQ_SCALES:
        quotes = build_quotes(sc["n_venues"], sc["order_size"], seed)
        snapshot, decision_time = rfq_snapshot_from_quotes(quotes, "buy", sc["order_size"])
        opt_out, opt_ms, opt_mem = measure(local_rfq_classical, snapshot, decision_time)
        lot_size = max(1.0, sc["order_size"] * lot_fraction)
        qi_out, qi_ms, qi_mem = measure(
            annealing_rfq, snapshot, decision_time, lot_size, seed, annealing_iterations)
        n_lines = len(snapshot["quotes"])
        bench = opt_out["benchmarkNetCost"]
        gap = ((qi_out["netCost"] - opt_out["netCost"]) / opt_out["netCost"] * 100
               if opt_out["netCost"] else None)
        rows.append({
            "twin": "execution-rfq", "scale": sc["label"], "problem_size": n_lines,
            "naive_ms": None, "optimized_ms": opt_ms, "qi_ms": qi_ms,
            "naive_mem_bytes": None, "optimized_mem_bytes": opt_mem, "qi_mem_bytes": qi_mem,
            "optimized_speedup": None,
            "naive_quality": bench, "optimized_quality": opt_out["netCost"],
            "qi_quality": qi_out["netCost"],
            "qi_gap_pct": gap,
            "headroom_bps": opt_out["shortfallBps"],
            "optimized_fill": opt_out["filled"], "qi_fill": qi_out["filled"],
            "qi_label": QI_LABEL,
            "quality_note": "netCost (EUR) — naive = headline-price benchmark from the same run",
        })
    return rows


# ═══ STRESS TESTING (regime pressure on every twin) ══════════════════════════

def run_risk_stress(snapshot: dict, base_scenario: dict, seed: int,
                    shock_grid: Tuple[float, ...] = (0.0, -0.01, -0.03, -0.05)) -> List[dict]:
    """Uniform additive return shocks (calm → crisis) applied to every position;
    reports VaR/CVaR uplift per solver tier. Honest limitation: a uniform shock
    is a blunt instrument — the feed's regime-switching already models tail
    correlation; this isolates the solver's response to an explicit overlay."""
    rows = []
    for shock in shock_grid:
        scenario = dict(base_scenario)
        scenario["shocks"] = {p["symbol"]: shock for p in snapshot["positions"]} if shock else None
        opt = optimized_historical_var_cvar(snapshot, scenario)
        mc = monte_carlo_var_cvar(snapshot, scenario, seed)
        rows.append({
            "shock_pct": shock * 100,
            "optimized_var": opt["var"], "optimized_cvar": opt["cvar"],
            "mc_var": mc["var"], "mc_cvar": mc["cvar"],
        })
    return rows


def run_collateral_stress(snapshot: dict, seed: int,
                          stress_grid: Tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0),
                          annealing_iterations: int = 3000) -> List[dict]:
    """stressMultiplier sweep — obligations grow vs fixed capacity; tracks
    shortfall and funding cost for naive / exact / quantum-inspired."""
    rows = []
    for mult in stress_grid:
        scenario = {"stressMultiplier": mult}
        naive_res, _ = naive_sequential_collateral_allocation(snapshot, scenario)
        exact = exact_mincost_collateral(snapshot, scenario)
        qi = annealing_collateral(snapshot, scenario, seed, 10, annealing_iterations)
        rows.append({
            "stressMultiplier": mult,
            "naive_shortfall": naive_res["shortfall"], "exact_shortfall": exact["shortfall"],
            "qi_shortfall": qi["shortfall"],
            "naive_cost": naive_res["totalCost"], "exact_cost": exact["totalCost"],
            "qi_cost": qi["totalCost"],
            "qi_cost_gap_pct": ((qi["totalCost"] - exact["totalCost"]) / exact["totalCost"] * 100
                                if exact["totalCost"] > 0 else None),
        })
    return rows


def run_rfq_stress(quotes: List[dict], order_size: float, seed: int,
                   decision_offsets_ms: Tuple[int, ...] = (50, 200, 400, 800, 1500),
                   annealing_iterations: int = 3000) -> List[dict]:
    """Deadline pressure: the decision point is pushed later and later, so
    short-TTL quotes die. Tracks alive depth, fill rate and cost vs the exact
    greedy for both exact and quantum-inspired solvers."""
    import datetime as dt

    snapshot, _ = rfq_snapshot_from_quotes(quotes, "buy", order_size)
    first_ts = min(dt.datetime.fromisoformat(q["timestamp"].replace("Z", "")) for q in snapshot["quotes"])
    rows = []
    for offset in decision_offsets_ms:
        decision_time = (first_ts + dt.timedelta(milliseconds=offset)).isoformat() + "Z"
        try:
            exact = local_rfq_classical(snapshot, decision_time)
        except ValueError:
            rows.append({"decision_offset_ms": offset, "n_alive": 0})
            continue
        qi = annealing_rfq(snapshot, decision_time, max(1.0, order_size * 0.02), seed, annealing_iterations)
        rows.append({
            "decision_offset_ms": offset,
            "n_alive": exact["n_alive"],
            "exact_fill": exact["filled"], "qi_fill": qi["filled"],
            "exact_cost": exact["netCost"], "qi_cost": qi["netCost"],
            "headroom_bps": exact["shortfallBps"],
            "qi_cost_gap_pct": ((qi["netCost"] - exact["netCost"]) / exact["netCost"] * 100
                                if exact["netCost"] else None),
        })
    return rows


def seed_reproducibility(solver: Callable[[int], float], seeds: Tuple[int, ...] = (1, 7, 42, 99, 1234)) -> dict:
    """Run a seeded solver across seeds; report mean/std/cv of the quality
    metric — the reproducibility KPI consultancy decks ask for."""
    values = np.array([solver(s) for s in seeds], dtype=float)
    return {
        "seeds": list(seeds),
        "values": values.tolist(),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "cv_pct": float(values.std(ddof=1) / abs(values.mean()) * 100) if len(values) > 1 and values.mean() != 0 else 0.0,
    }
