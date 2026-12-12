"""Structural tests for the redesigned sandbox RFQ generator (2026-12).

Pins the three ingredients the routing twin is benchmarked on — inter-venue
mid dispersion, per-venue participation caps (fragmentation), and deadlines /
partial liveness — so a future refactor cannot silently recreate the old
"all venues on one mid with bottomless depth" feed where the naive benchmark
was already optimal.
"""
import datetime as dt

from planck_lab.feeds import (
    _MID_DISPERSION_BPS,
    SandboxFeed,
    generate_rfq_feed,
    rfq_snapshot_from_quotes,
)

SEED = 20261122
ORDER = 25_000_000


def _quotes(n_venues=12, seed=SEED):
    return generate_rfq_feed("EURUSD", "buy", ORDER, n_venues=n_venues, seed=seed)


def test_intervenue_mid_dispersion_is_present():
    """Venues must NOT all sit on the same mid: tier-1 asks span several bps."""
    quotes = _quotes()
    tier1 = [q for q in quotes if q["tier"] == 1]
    assert len(tier1) == 12
    asks = [q["ask"] for q in tier1]
    spread_bps = (max(asks) - min(asks)) / min(asks) * 10000
    # ~2x the half-spread alone would be <= 2.4 bps; dispersion pushes this up.
    assert spread_bps > 2.5, f"tier-1 ask dispersion only {spread_bps:.2f} bps"


def test_pervenue_participation_cap_forces_fragmentation():
    """No venue quotes enough to absorb the order alone; the fill needs many."""
    quotes = _quotes()
    depth_by_venue = {}
    for q in quotes:
        depth_by_venue[q["venue"]] = depth_by_venue.get(q["venue"], 0.0) + q["size_available"]
    for venue, depth in depth_by_venue.items():
        assert depth < ORDER, f"{venue} could absorb the whole order ({depth:,.0f})"
        assert depth <= 0.48 * ORDER * 1.0001, f"{venue} exceeds its participation cap"
    # filling the order requires the top several venues, not 1-2
    top = sorted(depth_by_venue.values(), reverse=True)
    cum, n_needed = 0.0, 0
    while cum < ORDER and n_needed < len(top):
        cum += top[n_needed]
        n_needed += 1
    assert n_needed >= 3, f"order fillable by only {n_needed} venues — no fragmentation"


def test_deadlines_make_some_quotes_not_actionable():
    """Late arrivals / short TTLs must make part of the book non-actionable at
    the decision point (first_ts+200ms). Whether any given quote dies is
    seed-dependent, so the mechanism is checked across a handful of seeds."""
    any_partial = False
    for seed in (SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4):
        quotes = _quotes(seed=seed)
        _, decision_time = rfq_snapshot_from_quotes(quotes, "buy", ORDER)
        t = dt.datetime.fromisoformat(decision_time.replace("Z", ""))
        alive = [
            q for q in quotes
            if dt.datetime.fromisoformat(q["timestamp"].replace("Z", "")) <= t
            <= dt.datetime.fromisoformat(q["timestamp"].replace("Z", "")) + dt.timedelta(milliseconds=q["ttl_ms"])
        ]
        assert len(alive) > 0, f"seed={seed}: no actionable quotes at all"
        if len(alive) < len(quotes):
            any_partial = True
    assert any_partial, "no seed produced a partially-live book — deadlines are dead code"


def test_headroom_is_measured_not_baked_in():
    """Sanity: the KPI seed keeps >=1bp headroom, and it SHRINKS when the feed
    loses venues (headroom is computed from the feed, not a constant)."""
    from planck_lab.feeds import local_rfq_classical

    def shortfall(n_venues):
        q = _quotes(n_venues=n_venues)
        snap, decision_time = rfq_snapshot_from_quotes(q, "buy", ORDER)
        return local_rfq_classical(snap, decision_time)["shortfallBps"]

    assert shortfall(12) >= 1.0
    assert shortfall(12) > shortfall(4)
