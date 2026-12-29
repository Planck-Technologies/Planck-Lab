"""Tests for planck_lab.scaling — the naive / optimized / quantum-inspired
benchmark tiers. Small deterministic fixtures only (fast); the full scaling
ladder lives in notebooks/scaling_advantage.ipynb."""
import math

import pytest

from planck_lab.feeds import (
    SandboxFeed, build_universe, risk_snapshot_from_market,
    collateral_snapshot_from_treasury, rfq_snapshot_from_quotes,
)
from planck_lab.baselines import (
    naive_historical_var_cvar, naive_sequential_collateral_allocation,
)
from planck_lab import scaling
from planck_lab.scaling import (
    QI_DISCLAIMER, QI_LABEL, ISING_ENCODINGS,
    optimized_historical_var_cvar, monte_carlo_var_cvar,
    exact_mincost_collateral, annealing_collateral,
    annealing_rfq, seed_reproducibility,
)

SEED = 4242


def _risk_snapshot(n_assets=8, window=120, seed=SEED):
    feed = SandboxFeed(seed=seed)
    df = feed.market_returns(build_universe(n_assets, seed=seed), window)
    return risk_snapshot_from_market(df, seed=seed)


def _coll_snapshot(na=8, no=6, seed=SEED):
    return collateral_snapshot_from_treasury(
        SandboxFeed(seed=seed).treasury_positions(na, no))


def _rfq(nv=6, size=10_000_000, seed=SEED):
    quotes = SandboxFeed(seed=seed).rfq_quotes("EURUSD", "buy", size, n_venues=nv)
    return rfq_snapshot_from_quotes(quotes, "buy", size)


# ─── risk tiers ─────────────────────────────────────────────────────────────

def test_optimized_risk_matches_naive_math_exactly():
    snap = _risk_snapshot()
    scenario = {"horizonDays": 10, "confidenceLevel": 0.99}
    naive, _ = naive_historical_var_cvar(snap, scenario)
    opt = optimized_historical_var_cvar(snap, scenario)
    assert opt["var"] == pytest.approx(naive["var"], rel=1e-9)
    assert opt["cvar"] == pytest.approx(naive["cvar"], rel=1e-9)


def test_monte_carlo_is_seeded_and_close_to_historical():
    snap = _risk_snapshot()
    scenario = {"horizonDays": 10, "confidenceLevel": 0.99, "numScenarios": 2000}
    a = monte_carlo_var_cvar(snap, scenario, 7)
    b = monte_carlo_var_cvar(snap, scenario, 7)
    assert a == b  # same seed -> identical result
    hist = optimized_historical_var_cvar(snap, scenario)
    # MC vs historical agree within a generous sampling band
    assert abs(a["var"] - hist["var"]) / abs(hist["var"]) < 0.5


def test_risk_qi_route_is_reported_unavailable_not_faked():
    # the Risk twin's third tier is seeded Monte Carlo (classical); the solver
    # label must say so explicitly instead of pretending a QI route exists
    snap = _risk_snapshot()
    res = monte_carlo_var_cvar(snap, {"horizonDays": 5, "confidenceLevel": 0.95}, 1)
    assert "QI route unavailable" in res["solver"]


# ─── collateral tiers ───────────────────────────────────────────────────────

def test_exact_mincost_is_never_worse_than_naive_when_feasible():
    snap = _coll_snapshot()
    scenario = {"stressMultiplier": 1.0}
    naive, _ = naive_sequential_collateral_allocation(snap, scenario)
    exact = exact_mincost_collateral(snap, scenario)
    # exact funds at least as much...
    assert exact["totalFunded"] >= naive["totalFunded"] - 1e-6
    # ...and never pays more per funded unit (naive can look cheaper ONLY by
    # leaving a bigger shortfall — compare at equal funded amount)
    if exact["totalFunded"] <= naive["totalFunded"] + 1e-6:
        assert exact["totalCost"] <= naive["totalCost"] + 1e-6


def test_exact_mincost_scales_and_is_deterministic():
    snap = _coll_snapshot(24, 20)
    scenario = {"stressMultiplier": 1.25}
    a = exact_mincost_collateral(snap, scenario)
    b = exact_mincost_collateral(snap, scenario)
    assert a["totalCost"] == b["totalCost"]
    assert a["totalFunded"] == b["totalFunded"]


def test_annealing_collateral_tracks_exact_within_tolerance():
    snap = _coll_snapshot(12, 10)
    scenario = {"stressMultiplier": 1.0}
    exact = exact_mincost_collateral(snap, scenario)
    qi = annealing_collateral(snapshot=snap, scenario=scenario, seed=7,
                              chunks_per_obligation=10, iterations=4000)
    assert qi["solver"] == QI_LABEL
    # generous band: annealing is a heuristic — we pin that it stays sane,
    # not that it matches the provable optimum
    assert qi["totalCost"] <= exact["totalCost"] * 1.35
    assert qi["totalFunded"] >= exact["totalFunded"] * 0.85


def test_annealing_collateral_is_seeded():
    snap = _coll_snapshot()
    scenario = {"stressMultiplier": 1.0}
    a = annealing_collateral(snap, scenario, 42, 10, 500)
    b = annealing_collateral(snap, scenario, 42, 10, 500)
    assert a["totalCost"] == b["totalCost"]


# ─── rfq tiers ──────────────────────────────────────────────────────────────

def test_annealing_rfq_tracks_exact_greedy():
    snap, decision = _rfq()
    qi = annealing_rfq(snap, decision, lot_size=200_000, seed=7, iterations=4000)
    from planck_lab.feeds import local_rfq_classical
    exact = local_rfq_classical(snap, decision)
    assert qi["solver"] == QI_LABEL
    assert qi["netCost"] <= exact["netCost"] * 1.01
    assert qi["filled"] >= exact["filled"] * 0.95


def _buy_sell_rfq_books():
    ts = "2026-09-19T12:00:00Z"
    sell = {
        "asOf": ts, "side": "sell", "orderSize": 10_000,
        "quotes": [
            {"venue": "Q_TINY_RICH", "price": 10.30, "size": 500, "feeBps": 5, "timestamp": ts, "ttlMs": 60_000},
            {"venue": "Q_HIGH_FEE_HEADLINE", "price": 10.20, "size": 4_000, "feeBps": 200, "timestamp": ts, "ttlMs": 60_000},
            {"venue": "Q_BEST_NET", "price": 10.12, "size": 6_000, "feeBps": 10, "timestamp": ts, "ttlMs": 60_000},
            {"venue": "Q_SECOND_NET", "price": 10.15, "size": 6_000, "feeBps": 80, "timestamp": ts, "ttlMs": 60_000},
        ],
    }
    buy = {
        "asOf": ts, "side": "buy", "orderSize": 10_000,
        "quotes": [
            {"venue": "B_TINY_CHEAP", "price": 9.50, "size": 500, "feeBps": 5, "timestamp": ts, "ttlMs": 60_000},
            {"venue": "B_HIGH_FEE", "price": 9.80, "size": 5_000, "feeBps": 300, "timestamp": ts, "ttlMs": 60_000},
            {"venue": "B_BEST_NET", "price": 10.00, "size": 8_000, "feeBps": 10, "timestamp": ts, "ttlMs": 60_000},
            {"venue": "B_SECOND_NET", "price": 10.05, "size": 6_000, "feeBps": 15, "timestamp": ts, "ttlMs": 60_000},
        ],
    }
    return buy, sell, "2026-09-19T12:00:30Z"


def test_local_rfq_sell_maximizes_proceeds_and_buy_minimizes_cost():
    from planck_lab.feeds import local_rfq_classical
    buy, sell, decision = _buy_sell_rfq_books()

    ex_sell = local_rfq_classical(sell, decision)
    assert ex_sell["netCost"] == pytest.approx(101047.505, rel=1e-9)
    assert ex_sell["benchmarkNetCost"] == pytest.approx(100509.825, rel=1e-9)
    assert ex_sell["shortfallBps"] > 0
    assert ex_sell["filled"] == pytest.approx(10_000)

    ex_buy = local_rfq_classical(buy, decision)
    assert ex_buy["netCost"] == pytest.approx(99929.9875, rel=1e-9)
    assert ex_buy["netCost"] < ex_buy["benchmarkNetCost"]
    assert ex_buy["shortfallBps"] > 0


@pytest.mark.parametrize("seed", [1, 7, 42, 99])
def test_annealing_rfq_sell_maximizes_proceeds_and_respects_capacity(seed):
    from planck_lab.feeds import local_rfq_classical
    _, sell, decision = _buy_sell_rfq_books()
    exact = local_rfq_classical(sell, decision)
    # First quote in `sell` has the best net sell price and only 500 capacity:
    # annealing starts 100% assigned to it and must reallocate off the overflow
    # rather than reward overflow or invert the sell objective.
    qi = annealing_rfq(sell, decision, lot_size=100, seed=seed, iterations=6000)

    assert qi["fillRate"] == pytest.approx(1.0, abs=1e-6)
    assert qi["netCost"] == pytest.approx(exact["netCost"], rel=1e-3)
    assert qi["netCost"] > exact["benchmarkNetCost"]
    caps = {q["venue"]: q["size"] for q in sell["quotes"]}
    assert sum(a["size"] for a in qi["allocations"]) == pytest.approx(qi["filled"], rel=1e-6)
    for a in qi["allocations"]:
        assert a["size"] <= caps[a["venue"]] + 1e-6


@pytest.mark.parametrize("seed", [1, 7, 42, 99])
def test_annealing_rfq_buy_minimizes_cost_and_respects_capacity(seed):
    from planck_lab.feeds import local_rfq_classical
    buy, _, decision = _buy_sell_rfq_books()
    exact = local_rfq_classical(buy, decision)
    qi = annealing_rfq(buy, decision, lot_size=100, seed=seed, iterations=6000)

    assert qi["fillRate"] == pytest.approx(1.0, abs=1e-6)
    assert qi["netCost"] <= exact["netCost"] * 1.001
    assert qi["netCost"] < exact["benchmarkNetCost"]
    caps = {q["venue"]: q["size"] for q in buy["quotes"]}
    assert sum(a["size"] for a in qi["allocations"]) == pytest.approx(qi["filled"], rel=1e-6)
    for a in qi["allocations"]:
        assert a["size"] <= caps[a["venue"]] + 1e-6


def test_rfq_stress_deadlines_reduce_alive_book():
    quotes = SandboxFeed(seed=SEED).rfq_quotes("EURUSD", "buy", 10_000_000, n_venues=6)
    rows = scaling.run_rfq_stress(quotes, 10_000_000, SEED,
                                  decision_offsets_ms=(50, 200, 1500),
                                  annealing_iterations=300)
    alive_counts = [r["n_alive"] for r in rows]
    # deadlines reshape the book across offsets: early decisions miss late
    # arrivals, late decisions miss expired short-TTL quotes — never constant
    assert len(set(alive_counts)) > 1
    assert alive_counts[-1] < len(quotes)  # by +1500ms some quotes are dead


# ─── honesty labels & reproducibility ───────────────────────────────────────

def test_quantum_inspired_labeling_is_explicit():
    assert "no quantum advantage claimed" in QI_DISCLAIMER
    assert "simulated annealing" in QI_LABEL
    assert set(ISING_ENCODINGS) == {"collateral-liquidity", "execution-rfq"}


def test_seed_reproducibility_reports_variance():
    out = seed_reproducibility(lambda s: math.sin(s) * 100, seeds=(1, 2, 3))
    assert out["mean"] == pytest.approx(sum(out["values"]) / 3)
    assert out["cv_pct"] >= 0


def test_scaling_rows_carry_quality_and_time():
    snap_rows = scaling.run_risk_scaling(
        lambda n, w, seed: (
            _risk_snapshot(min(n, 8), min(w, 120), seed),
            {"horizonDays": 10, "confidenceLevel": 0.99, "numScenarios": 500},
        ), SEED)
    assert len(snap_rows) == len(scaling.RISK_SCALES)
    for row in snap_rows:
        assert row["qi_label"]
        assert row["optimized_ms"] >= 0
