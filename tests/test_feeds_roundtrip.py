"""Roundtrip tests: SandboxFeed -> snapshot -> classical twin run -> result.

Two layers:
1. Offline (always runs): the local classical replicas/baselines mirror the
   server's deterministic math, so feed -> snapshot -> result is exercised
   end-to-end without a server. Sensitivity is asserted: change the feed and
   the result MUST change (no hard-coded constants downstream).
2. Live (skipped unless a local Planck QSaaS instance answers on
   PLANCK_BASE_URL): the same roundtrip through the real HTTP API via
   planck_sdk's run_twin(compute_mode="classical").
"""
import os
import socket
from urllib.parse import urlparse

import pytest

from planck_lab.baselines import (
    naive_historical_var_cvar,
    naive_sequential_collateral_allocation,
)
from planck_lab.feeds import (
    SandboxFeed,
    build_universe,
    collateral_snapshot_from_treasury,
    local_rfq_classical,
    risk_snapshot_from_market,
    rfq_snapshot_from_quotes,
)

SEED = 20261122
ORDER = 25_000_000


# ─── offline roundtrips (local classical math, no server) ───────────────────


def _risk_result(seed):
    feed = SandboxFeed(seed=seed)
    df = feed.market_returns(build_universe(12, seed=seed), 250)
    snap = risk_snapshot_from_market(df, seed=seed)
    result, _ = naive_historical_var_cvar(snap, {"horizonDays": 10, "confidenceLevel": 0.99})
    return result


def test_risk_roundtrip_produces_real_result():
    result = _risk_result(SEED)
    assert result["portfolioValue"] > 0
    assert result["var"] > 0
    assert result["cvar"] >= result["var"]


def test_risk_result_changes_with_feed():
    a, b = _risk_result(SEED), _risk_result(SEED + 1)
    assert a["var"] != b["var"]  # sensitivity: the twin reacts to the input feed


def _collateral_result(seed):
    feed = SandboxFeed(seed=seed)
    snap = collateral_snapshot_from_treasury(feed.treasury_positions(10, 10))
    result, _ = naive_sequential_collateral_allocation(snap, {"stressMultiplier": 1.0})
    return result


def test_collateral_roundtrip_produces_real_result():
    result = _collateral_result(SEED)
    assert result["totalDemand"] > 0
    assert result["totalFunded"] > 0
    assert result["totalCost"] >= 0


def test_collateral_result_changes_with_feed():
    a, b = _collateral_result(SEED), _collateral_result(SEED + 1)
    assert (a["totalCost"], a["totalFunded"]) != (b["totalCost"], b["totalFunded"])


def _rfq_result(seed, side="buy", n_venues=12):
    feed = SandboxFeed(seed=seed)
    quotes = feed.rfq_quotes("EURUSD", side, ORDER, n_venues=n_venues)
    snap, decision_time = rfq_snapshot_from_quotes(quotes, side, ORDER)
    return local_rfq_classical(snap, decision_time)


def test_rfq_roundtrip_produces_real_result():
    result = _rfq_result(SEED)
    assert result["filled"] == pytest.approx(ORDER, rel=1e-6)
    assert result["netCost"] > 0


def test_rfq_result_changes_with_feed():
    a, b = _rfq_result(SEED), _rfq_result(SEED + 1)
    assert a["netCost"] != b["netCost"]


def test_rfq_market_impact_gives_measurable_headroom():
    """KPI target (2026-11-22 table): with market impact in the feed, the naive
    'best headline price' router must be beatable by >= 1 bp at full venue set."""
    for side in ("buy", "sell"):
        result = _rfq_result(SEED, side=side, n_venues=12)
        assert result["shortfallBps"] >= 1.0, (
            f"{side}: headroom {result['shortfallBps']:.2f} bps below the 1 bp KPI target")


def test_rfq_headroom_comes_from_feed_not_constants():
    """The headroom must shrink when the impact/fee structure changes — i.e. it
    is computed from the feed, not baked into the benchmark."""
    with_impact = _rfq_result(SEED, n_venues=12)["shortfallBps"]
    few_venues = _rfq_result(SEED, n_venues=4)["shortfallBps"]
    assert with_impact > few_venues


# ─── live roundtrip through the real API (skipped when server is down) ──────


def _server_up() -> bool:
    url = urlparse(os.environ.get("PLANCK_BASE_URL", "http://localhost:3000"))
    try:
        with socket.create_connection((url.hostname, url.port or 80), timeout=1.5):
            return True
    except OSError:
        return False


requires_server = pytest.mark.skipif(
    not _server_up() or not os.environ.get("PLANCK_API_KEY"),
    reason="no local Planck QSaaS instance / PLANCK_API_KEY — live run_twin skipped",
)


@requires_server
def test_live_run_twin_classical_roundtrip():
    from planck_lab.client_config import call_with_retry, get_client

    client = get_client()
    results = {}
    for seed in (SEED, SEED + 1):
        feed = SandboxFeed(seed=seed)
        quotes = feed.rfq_quotes("EURUSD", "buy", ORDER, n_venues=12)
        snap, decision_time = rfq_snapshot_from_quotes(quotes, "buy", ORDER)
        run = call_with_retry(
            client.run_twin, module_id="execution-rfq", snapshot=snap,
            scenario={"decisionTime": decision_time, "lotSize": ORDER / 50},
            compute_mode="classical", seed=42,
        )
        assert run.get("status") == "completed"
        results[seed] = run["result"]["netCost"]
    assert results[SEED] != results[SEED + 1]  # server result reacts to the feed
