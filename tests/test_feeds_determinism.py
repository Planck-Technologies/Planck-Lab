"""Determinism tests: same seed -> identical feed (identical hash);
different seed -> different feed. This is what makes every notebook result
reproducible and auditable via results/feeds/<scenario>/provenance.json."""
from planck_lab.feeds import SandboxFeed, build_universe, feed_hash

SEED_A = 20261122
SEED_B = 424242


def _market(seed):
    return SandboxFeed(seed=seed).market_returns(build_universe(12, seed=seed), 120)


def _treasury(seed):
    return SandboxFeed(seed=seed).treasury_positions(8, 8)


def _rfq(seed):
    return SandboxFeed(seed=seed).rfq_quotes("EURUSD", "buy", 10_000_000, n_venues=8)


def test_same_seed_same_market_feed():
    assert feed_hash(_market(SEED_A)) == feed_hash(_market(SEED_A))


def test_same_seed_same_treasury_feed():
    assert feed_hash(_treasury(SEED_A)) == feed_hash(_treasury(SEED_A))


def test_same_seed_same_rfq_feed():
    assert feed_hash(_rfq(SEED_A)) == feed_hash(_rfq(SEED_A))


def test_different_seed_different_market_feed():
    assert feed_hash(_market(SEED_A)) != feed_hash(_market(SEED_B))


def test_different_seed_different_treasury_feed():
    assert feed_hash(_treasury(SEED_A)) != feed_hash(_treasury(SEED_B))


def test_different_seed_different_rfq_feed():
    assert feed_hash(_rfq(SEED_A)) != feed_hash(_rfq(SEED_B))


def test_universe_building_is_deterministic():
    a = build_universe(20, seed=SEED_A)
    b = build_universe(20, seed=SEED_A)
    assert a == b
    c = build_universe(20, seed=SEED_B)
    assert a != c
